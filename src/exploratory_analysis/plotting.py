"""Shared plotting implementation for every subsector and signal.

Series extraction (``extract``) and drawing (``plot_signal``) are separate so
document coverage text can be produced without drawing.

Rules enforced here (each is also asserted):

* Only the analysis period: quarterly rows with research_period == "analysis"
  (signal availability date in 2015-01-01..2021-12-31); monthly rows whose
  month_end is in the analysis period. Nothing from 2022-2026 is read into a
  figure or a count.
* Native frequency: quarterly signals come from quarterly_signals.csv and are
  placed at their AVAILABILITY DATE (never before it); monthly signals come
  from monthly_signals.csv at month_end. Monthly copies of quarterly signals
  are never plotted.
* No filling: a quarterly line joins two points only when they are
  consecutive fiscal periods (by fiscal identifier), both valid, and in
  increasing availability order; otherwise the line breaks. Monthly lines
  break at missing months. Every valid point carries a marker, so isolated
  observations remain visible.
* No winsorization: the first panel always shows the full range. A second,
  labelled central-range panel is added when a few extreme values dominate;
  points beyond it are drawn as edge markers, not removed.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

from exploratory_analysis import config  # noqa: E402

FLAG_SEP = "|"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data() -> dict[str, pd.DataFrame]:
    q = pd.read_csv(config.INPUTS["quarterly"], parse_dates=["fiscal_period_end", "available_date"],
                    low_memory=False)
    m = pd.read_csv(config.INPUTS["monthly"], parse_dates=["month_end", "expectations_as_of_date",
                                                          "realized_revenue_growth_yoy_ibes__available_date"],
                    low_memory=False)
    schema = pd.read_csv(config.INPUTS["schema"]).set_index("signal_name")
    companies = pd.read_csv(config.INPUTS["companies"], parse_dates=["first_price_date"]).set_index("ric")
    return {"quarterly": q, "monthly": m, "schema": schema, "companies": companies}


def native_frequency(schema: pd.DataFrame, signal: str) -> str:
    f = schema.loc[signal, "native_calculation_frequency"]
    return "quarterly" if str(f).startswith("quarterly") else "monthly"


@dataclass
class CompanySeries:
    ric: str
    name: str
    color: str
    frame: pd.DataFrame          # columns: x, y (raw units), valid, flags, [qi]
    n_valid: int = 0
    first: pd.Timestamp | None = None
    last: pd.Timestamp | None = None
    flag_counts: dict = field(default_factory=dict)


@dataclass
class SignalSeries:
    subsector: str
    signal: str
    frequency: str
    companies: list[CompanySeries]

    @property
    def n_valid(self) -> int:
        return sum(c.n_valid for c in self.companies)


def _monthly_flags(col: pd.Series, signal: str) -> pd.Series:
    pre = f"{signal}:"
    return col.fillna("").map(lambda s: FLAG_SEP.join(c[len(pre):] for c in s.split(FLAG_SEP) if c.startswith(pre)))


def extract(data: dict, subsector: str, signal: str) -> SignalSeries:
    sub = config.SUBSECTORS[subsector]
    freq = native_frequency(data["schema"], signal)
    out = []
    for slot, ric in enumerate(sub["companies"]):
        name = data["companies"].loc[ric, "company"]
        if freq == "quarterly":
            q = data["quarterly"]
            f = q[(q["signal"] == signal) & (q["ric"] == ric) & (q["research_period"] == config.ANALYSIS_PERIOD)]
            f = f[f["available_date"].notna()]
            frame = pd.DataFrame({
                "x": f["available_date"], "y": f["value"], "flags": f["signal_flags"].fillna(""),
                "qi": f["fiscal_year"] * 4 + f["fiscal_quarter"] - 1, "fiscal_period_end": f["fiscal_period_end"]})
            frame = frame.sort_values(["qi"], kind="mergesort").reset_index(drop=True)
            # Point-in-time: the plotted date IS the availability date, never earlier than the period end.
            assert (frame["x"] >= frame["fiscal_period_end"]).all(), (signal, ric)
        else:
            m = data["monthly"]
            f = m[(m["ric"] == ric) & (m["research_period"] == config.ANALYSIS_PERIOD)].sort_values("month_end")
            frame = pd.DataFrame({"x": f["month_end"], "y": f[signal], "flags": _monthly_flags(f["signal_flags"], signal)})
            src = data["schema"].loc[signal, "source_dataset"]
            if "expectations" in str(src):
                ok = f["expectations_as_of_date"].isna() | (f["expectations_as_of_date"] <= f["month_end"])
                assert ok.all(), (signal, ric, "expectations snapshot after month end")
                assert not (f[signal].notna() & f["expectations_as_of_date"].isna()).any(), (signal, ric)
            if signal == "revenue_growth_expectation_gap":
                av = f["realized_revenue_growth_yoy_ibes__available_date"]
                assert (av.isna() | (av <= f["expectations_as_of_date"])).all(), (signal, ric)
            frame = frame.reset_index(drop=True)
        assert frame["x"].between(config.ANALYSIS_START, config.ANALYSIS_END).all(), (signal, ric, "outside analysis")
        frame["valid"] = frame["y"].notna()
        cs = CompanySeries(ric=ric, name=name, color=config.PALETTE[slot], frame=frame)
        v = frame[frame["valid"]]
        cs.n_valid = int(len(v))
        if cs.n_valid:
            cs.first, cs.last = v["x"].min(), v["x"].max()
        counts: dict[str, int] = {}
        for fl in v["flags"]:
            for code in (fl.split(FLAG_SEP) if fl else []):
                counts[code] = counts.get(code, 0) + 1
        cs.flag_counts = counts
        out.append(cs)
    return SignalSeries(subsector=subsector, signal=signal, frequency=freq, companies=out)


# --------------------------------------------------------------------------- #
# Line construction (no connection across gaps)
# --------------------------------------------------------------------------- #
def line_xy(frame: pd.DataFrame, frequency: str) -> tuple[np.ndarray, np.ndarray]:
    """x/y arrays with NaN separators wherever two points must not be joined."""
    xs, ys = [], []
    prev = None
    for _, r in frame.iterrows():
        if not r["valid"]:
            if xs and not pd.isna(xs[-1]):
                xs.append(pd.NaT)          # a missing/invalid observation always breaks the line
                ys.append(np.nan)
            prev = None
            continue
        if prev is not None:
            if frequency == "quarterly":
                joined = (r["qi"] - prev["qi"] == 1) and (r["x"] > prev["x"])
            else:
                joined = (r["x"] - prev["x"]).days <= 31
            if not joined:
                xs.append(pd.NaT)
                ys.append(np.nan)
        xs.append(r["x"])
        ys.append(r["y"])
        prev = r
    return pd.to_datetime(pd.Series(xs, dtype="object")).to_numpy(dtype="datetime64[ns]"), np.array(ys, dtype=float)


def n_segments(y: np.ndarray) -> int:
    finite = ~np.isnan(y)
    return int(np.sum(finite[1:] & ~finite[:-1]) + (1 if len(finite) and finite[0] else 0))


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def _style(ax) -> None:
    ax.set_facecolor(config.SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
        ax.spines[s].set_linewidth(0.8)
    ax.grid(True, axis="y", color=config.GRID, linewidth=0.8, linestyle="-")
    ax.grid(True, axis="x", color=config.GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=config.TEXT_SECONDARY, labelsize=9, length=3)
    ax.set_xlim(config.ANALYSIS_START - pd.Timedelta(days=45), config.ANALYSIS_END + pd.Timedelta(days=45))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _formatter(unit: dict, span: float):
    dec = 0 if span >= 20 else (1 if span >= 2 else 2)
    suf = unit["suffix"]

    def f(v, _):
        s = f"{v:,.{dec}f}"
        if suf.strip() == "pp" and v > 0:
            s = "+" + s
        return s + suf
    return FuncFormatter(f)


def _draw(ax, series: SignalSeries, unit: dict, zero_line: bool, ylim=None) -> int:
    beyond = 0
    for cs in series.companies:
        if not cs.n_valid:
            continue
        x, y = line_xy(cs.frame, series.frequency)
        y = y * unit["scale"]
        ax.plot(x, y, color=cs.color, linewidth=1.8, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        v = cs.frame[cs.frame["valid"]]
        vy = v["y"].to_numpy(dtype=float) * unit["scale"]
        ms = 4.2 if series.frequency == "quarterly" else 2.6
        if ylim is None:
            ax.plot(v["x"], vy, linestyle="none", marker="o", markersize=ms, color=cs.color,
                    markeredgecolor=config.SURFACE, markeredgewidth=0.6, zorder=4)
        else:
            lo, hi = ylim
            inside = (vy >= lo) & (vy <= hi)
            ax.plot(v["x"][inside], vy[inside], linestyle="none", marker="o", markersize=ms, color=cs.color,
                    markeredgecolor=config.SURFACE, markeredgewidth=0.6, zorder=4)
            for mask, edge, mk in ((vy > hi, hi, "^"), (vy < lo, lo, "v")):
                if mask.any():
                    ax.plot(v["x"][mask], np.full(mask.sum(), edge), linestyle="none", marker=mk, markersize=6,
                            color=cs.color, markeredgecolor=config.TEXT_PRIMARY, markeredgewidth=0.5, zorder=5,
                            clip_on=False)
                    beyond += int(mask.sum())
    if zero_line:
        ax.axhline(0, color=config.TEXT_SECONDARY, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2)
    if ylim is not None:
        ax.set_ylim(*ylim)
    return beyond


def plot_signal(series: SignalSeries, schema: pd.DataFrame, path: Path) -> dict:
    title_sub = config.SUBSECTORS[series.subsector]["title"]
    display, family, unit_key, zero_line = config.SIGNALS[series.signal]
    unit = config.UNITS[unit_key]
    vals = np.concatenate([cs.frame.loc[cs.frame["valid"], "y"].to_numpy(dtype=float) * unit["scale"]
                           for cs in series.companies]) if series.n_valid else np.array([])
    zoom = None
    if len(vals) >= 10:
        p5, p95 = np.quantile(vals, [0.05, 0.95])
        full = vals.max() - vals.min()
        if p95 > p5 and full > config.ZOOM_TRIGGER * (p95 - p5):
            lo, hi = np.quantile(vals, config.ZOOM_QUANTILES)
            pad = 0.12 * (hi - lo)
            lo, hi = lo - pad, hi + pad
            if zero_line:
                lo, hi = min(lo, -0.05 * (hi - lo)), max(hi, 0.05 * (hi - lo))
            zoom = (lo, hi)

    n_rows = len(series.companies)
    table_h = 0.32 + 0.2 * n_rows
    heights = [3.9] + ([2.4] if zoom else []) + [table_h]
    top_in = 1.35 + (0.2 if zoom else 0.0)     # title, subtitle, legend row
    bot_in = 0.55                              # two-line footnote
    GAP = 0.9                                  # inches between panels
    H = sum(heights) + top_in + bot_in + GAP * (len(heights) - 1)
    fig = plt.figure(figsize=(config.FIGSIZE[0], H), dpi=config.DPI, facecolor=config.SURFACE)
    gs = fig.add_gridspec(len(heights), 1, height_ratios=heights, hspace=GAP / (sum(heights) / len(heights)),
                          top=1 - top_in / H, bottom=bot_in / H, left=0.085, right=0.975)
    ax = fig.add_subplot(gs[0])
    _style(ax)
    _draw(ax, series, unit, zero_line)
    span = (vals.max() - vals.min()) if len(vals) else 1.0
    ax.yaxis.set_major_formatter(_formatter(unit, span))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    xlabel = ("Information availability date (native fiscal-quarter observations)" if series.frequency == "quarterly"
              else "Month end (monthly observation date)")
    ax.set_ylabel(f"{unit['label']}", color=config.TEXT_SECONDARY, fontsize=9.5)
    if not series.n_valid:
        ax.text(0.5, 0.5, "No valid analysis-period observations", transform=ax.transAxes, ha="center",
                va="center", color=config.TEXT_SECONDARY, fontsize=11)
    beyond = 0
    if zoom:
        ax.set_title("Full range (all observations)", loc="left", fontsize=9, color=config.TEXT_SECONDARY, pad=6)
        az = fig.add_subplot(gs[1], sharex=ax)
        _style(az)
        beyond = _draw(az, series, unit, zero_line, ylim=zoom)
        az.yaxis.set_major_formatter(_formatter(unit, zoom[1] - zoom[0]))
        az.yaxis.set_major_locator(MaxNLocator(nbins=6))
        az.set_ylabel(unit["label"], color=config.TEXT_SECONDARY, fontsize=9.5)
        az.set_title(f"Central range ({config.ZOOM_QUANTILES[0]:.1%}-{config.ZOOM_QUANTILES[1]:.1%} quantiles); "
                     f"{beyond} observation(s) beyond this view shown as edge triangles (not removed)",
                     loc="left", fontsize=9, color=config.TEXT_SECONDARY, pad=12)
        az.set_xlabel(xlabel, color=config.TEXT_SECONDARY, fontsize=9.5)
    else:
        ax.set_xlabel(xlabel, color=config.TEXT_SECONDARY, fontsize=9.5)

    # Title block (positions in inches from the top edge)
    fig.text(0.085, 1 - 0.2 / H, f"{title_sub}: {display}", fontsize=14, fontweight="bold",
             color=config.TEXT_PRIMARY, va="top")
    fig.text(0.085, 1 - 0.55 / H,
             f"Signal: {series.signal}  ·  native {series.frequency}  ·  {family}  ·  units: {unit['label']}\n"
             f"Analysis period only: information available 2015-01-01 to 2021-12-31",
             fontsize=9, color=config.TEXT_SECONDARY, va="top", linespacing=1.4)
    handles = [Line2D([0], [0], color=c.color, linewidth=2, marker="o", markersize=5,
                      markeredgecolor=config.SURFACE, label=c.name) for c in series.companies if c.n_valid]
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08, 1 - 1.0 / H),
                   ncol=len(handles), frameon=False, fontsize=9, handlelength=2.2, borderaxespad=0,
                   labelcolor=config.TEXT_PRIMARY)

    # Coverage table
    at = fig.add_subplot(gs[-1])
    at.axis("off")
    cols = [0.0, 0.035, 0.27, 0.36, 0.49, 0.62]
    heads = ["", "Company", "Valid obs", "First", "Last", "Flagged observations (data-quality codes)"]
    y0 = 1.0
    row_h = 1.0 / (n_rows + 1.3)
    for cx, h in zip(cols, heads):
        at.text(cx, y0, h, transform=at.transAxes, fontsize=8.5, fontweight="bold", color=config.TEXT_PRIMARY, va="top")
    fmt = "%Y-%m-%d" if series.frequency == "quarterly" else "%Y-%m"
    for i, cs in enumerate(series.companies):
        yy = y0 - (i + 1.15) * row_h
        at.add_line(Line2D([0.004, 0.026], [yy - 0.35 * row_h] * 2, transform=at.transAxes, color=cs.color,
                           linewidth=2.2, marker="o", markersize=4, markevery=[1]))
        flags = ", ".join(f"{k} ({v})" for k, v in sorted(cs.flag_counts.items(), key=lambda kv: -kv[1]))
        n_flagged = int((cs.frame["valid"] & (cs.frame["flags"] != "")).sum())
        cells = [cs.name, str(cs.n_valid) if cs.n_valid else "0 (no valid analysis-period data)",
                 cs.first.strftime(fmt) if cs.first is not None else "-",
                 cs.last.strftime(fmt) if cs.last is not None else "-",
                 (f"{n_flagged}: " + textwrap.shorten(flags, 70, placeholder=" ...")) if n_flagged else "none"]
        for cx, txt in zip(cols[1:], cells):
            at.text(cx, yy, txt, transform=at.transAxes, fontsize=8.5, color=config.TEXT_PRIMARY, va="top")
    gap_note = ("lines join consecutive fiscal periods only" if series.frequency == "quarterly"
                else "lines break at missing months")
    fig.text(0.085, 0.12 / H,
             "Source: company-level signals derived from licensed LSEG/Refinitiv data (not for redistribution).\n"
             f"No winsorization or interpolation; {gap_note}; markers = individual observations.",
             fontsize=7.5, color=config.TEXT_SECONDARY, va="bottom", linespacing=1.4)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=config.DPI, facecolor=config.SURFACE, metadata={"Software": None})
    plt.close(fig)
    tmp.replace(path)

    plotted = {cs.ric: int(np.isfinite(line_xy(cs.frame, series.frequency)[1]).sum()) if cs.n_valid else 0
               for cs in series.companies}
    return {"zoom_panel": bool(zoom), "beyond_zoom": beyond, "plotted_points": plotted,
            "legend_companies": [h.get_label() for h in handles]}
