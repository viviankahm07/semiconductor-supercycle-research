"""Cross-subsector exploratory graphs (analysis period only).

Reuses the company-level plotting infrastructure (axis style, unit formatters,
gap-aware line construction, central-range rule) from ``plotting``; only the
cross-subsector layout is new.

One figure per economic relationship. Each row is one signal transformation:

    left  = the two underlying subsector inputs (same units, same axis)
    right = the engineered cross-subsector spread

The demand-inventory efficiency gap has no raw spread (growth in % and DIO change
in days are different units), so its first row shows the two raw inputs in
separate aligned panels and only the standardized row has a spread.

Rules (each asserted or validated by the runner):

* Only observation dates 2015-01-01..2021-12-31 (research_period == "analysis"),
  and a value is plotted only if every input it uses was available within the
  analysis period and no later than its observation date. Testing-period rows
  are never read into a figure, a count or an axis limit.
* Values are plotted exactly as engineered: no standardization, interpolation,
  winsorization, smoothing or imputation here.
* Points sit at the calendar quarter-end observation date (the common timeline
  used by the signal engineering). Lines join consecutive quarter ends only;
  a missing quarter breaks the line. Every valid point has a marker.
* The full range is always shown; a labelled central-range panel is added below
  any panel whose extremes would otherwise flatten the rest.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from exploratory_analysis import config as base  # noqa: E402
from exploratory_analysis import cross_subsector_config as cfg  # noqa: E402
from exploratory_analysis import plotting  # noqa: E402


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data() -> dict[str, pd.DataFrame]:
    sig = pd.read_csv(cfg.INPUTS["signals"], parse_dates=["obs_date", "available_date", "first_available_date",
                                                          "second_available_date"], low_memory=False)
    inp = pd.read_csv(cfg.INPUTS["inputs"], parse_dates=["obs_date", "available_date", "z_available_date",
                                                         "z_history_start"], low_memory=False)
    reg = pd.read_csv(cfg.INPUTS["registry"])
    return {"signals": analysis_only(sig, "available_date"), "inputs": inp_analysis(inp), "registry": reg}


def analysis_only(df: pd.DataFrame, avail_col: str) -> pd.DataFrame:
    """Rows of the analysis period. A value whose inputs became available outside
    the analysis period (or after its observation date) is blanked, not plotted."""
    out = df[(df["research_period"] == cfg.ANALYSIS_PERIOD)
             & df["obs_date"].between(cfg.ANALYSIS_START, cfg.ANALYSIS_END)].copy()
    if "value" in out:
        av = out[avail_col]
        bad = out["value"].notna() & ~(av.between(cfg.ANALYSIS_START, cfg.ANALYSIS_END) & (av <= out["obs_date"]))
        out["excluded_availability"] = bad
        out.loc[bad, "value"] = np.nan
    return out


def inp_analysis(inp: pd.DataFrame) -> pd.DataFrame:
    out = analysis_only(inp, "available_date")
    av = out["z_available_date"]
    bad = out["z"].notna() & ~(av.between(cfg.ANALYSIS_START, cfg.ANALYSIS_END) & (av <= out["obs_date"]))
    out["z_excluded_availability"] = bad
    out.loc[bad, "z"] = np.nan
    # The z history window may begin before 2015 only through initialization data, which is permitted.
    return out


def timeline() -> pd.DatetimeIndex:
    return pd.date_range(cfg.ANALYSIS_START, cfg.ANALYSIS_END, freq="QE")


def _frame(obs: pd.Series, val: pd.Series) -> pd.DataFrame:
    f = pd.DataFrame({"x": pd.to_datetime(obs).to_numpy(), "y": val.to_numpy(dtype=float)})
    f = f.set_index("x").reindex(timeline()).rename_axis("x").reset_index()
    f["valid"] = f["y"].notna()
    f["qi"] = f["x"].dt.year * 4 + f["x"].dt.quarter
    return f


@dataclass
class Line:
    label: str
    color: str
    frame: pd.DataFrame
    key: str                      # signal name, or "<subsector>.<metric>:<form>"
    dashed: bool = False

    @property
    def valid(self) -> pd.DataFrame:
        return self.frame[self.frame["valid"]]

    @property
    def n_valid(self) -> int:
        return int(self.frame["valid"].sum())

    @property
    def first(self):
        return self.valid["x"].min() if self.n_valid else None

    @property
    def last(self):
        return self.valid["x"].max() if self.n_valid else None

    def missing(self) -> list[pd.Timestamp]:
        """Analysis-period quarter ends with no value (leading quarters included)."""
        return list(self.frame.loc[~self.frame["valid"], "x"])


def leg(term: str) -> tuple[str, str]:
    sub, metric = term.split(".")
    return sub, metric


def leg_label(term: str) -> str:
    sub, metric = leg(term)
    if metric == "dio":
        return f"{cfg.SUBSECTOR_LABELS[sub]} ΔDIO (YoY)"
    return f"{cfg.SUBSECTOR_LABELS[sub]} {cfg.METRIC_LABELS[metric]}"


def input_line(data: dict, term: str, kind: str) -> Line:
    """kind: g (YoY growth or ΔDIO), a (acceleration), z (standardized g)."""
    sub, metric = leg(term)
    inp = data["inputs"]
    form = "a" if kind == "a" else "g"
    r = inp[(inp["subsector"] == sub) & (inp["metric"] == metric) & (inp["form"] == form)].sort_values("obs_date")
    col = "z" if kind == "z" else "value"
    return Line(label=leg_label(term), color=cfg.SUBSECTOR_COLORS[sub], frame=_frame(r["obs_date"], r[col]),
                key=f"{term}:{kind}")


def signal_line(data: dict, signal: str) -> Line:
    s = data["signals"]
    r = s[s["signal"] == signal].sort_values("obs_date")
    return Line(label="Spread (first term − second term)", color=cfg.SPREAD_COLOR,
                frame=_frame(r["obs_date"], r["value"]), key=signal)


# --------------------------------------------------------------------------- #
# Figure specification
# --------------------------------------------------------------------------- #
@dataclass
class Panel:
    title: str
    unit: str
    lines: list[Line]
    zoom: tuple[float, float] | None = None


@dataclass
class Row:
    label: str
    left: Panel
    right: Panel
    transformation: str | None = None     # None for the inputs-only row


@dataclass
class RelationshipFigure:
    relationship: str
    title: str
    family: str
    first_term: str
    second_term: str
    formula: str
    signals: dict[str, str]               # transformation -> signal name
    rows: list[Row] = field(default_factory=list)


def relationship_figure(data: dict, relationship: str) -> RelationshipFigure:
    reg = data["registry"]
    r = reg[reg["relationship"] == relationship]
    if r.empty:
        raise KeyError(f"relationship {relationship} not in registry")
    h = r.iloc[0]
    fig = RelationshipFigure(relationship=relationship, title=h["title"], family=h["family"],
                             first_term=h["first_term"], second_term=h["second_term"],
                             formula=h["relationship_formula"],
                             signals=dict(zip(r["transformation"], r["signal_name"])))
    a, b = fig.first_term, fig.second_term
    diff_units = leg(b)[1] == "dio" or leg(a)[1] == "dio"
    if diff_units:
        fig.rows.append(Row(
            label="Underlying inputs (different units, separate panels; no raw spread is defined)",
            left=Panel(f"{leg_label(a)}: YoY growth", "pct", [input_line(data, a, "g")]),
            right=Panel(f"{leg_label(b)}: DIO_t − DIO_t−4", "days", [input_line(data, b, "g")])))
    for t in cfg.TRANSFORMS:
        if t not in fig.signals:
            continue
        kind = {"raw": "g", "acceleration": "a", "standardized": "z"}[t]
        in_title = {"g": "Inputs: YoY growth", "a": "Inputs: YoY growth acceleration (a = g_t − g_t−1)",
                    "z": "Inputs: standardized YoY growth (z vs preceding 12 calendar quarters, min 8 obs)"}[kind]
        in_unit = {"g": "pct", "a": "pp", "z": "z"}[kind]
        if diff_units and kind == "z":
            in_title = "Inputs: standardized demand growth and standardized ΔDIO (z)"
        fig.rows.append(Row(
            label=cfg.TRANSFORM_LABELS[t], transformation=t,
            left=Panel(in_title, in_unit, [input_line(data, a, kind), input_line(data, b, kind)]),
            right=Panel(f"{cfg.TRANSFORM_LABELS[t]}: {fig.signals[t]}", cfg.SPREAD_UNIT[t],
                        [signal_line(data, fig.signals[t])])))
    for row in fig.rows:
        for p in (row.left, row.right):
            p.zoom = central_range(p)
    return fig


def panel_values(p: Panel) -> np.ndarray:
    u = cfg.UNITS[p.unit]
    vs = [ln.valid["y"].to_numpy(dtype=float) * u["scale"] for ln in p.lines if ln.n_valid]
    return np.concatenate(vs) if vs else np.array([])


def central_range(p: Panel) -> tuple[float, float] | None:
    """Same rule as the company-level figures (config.ZOOM_TRIGGER / ZOOM_QUANTILES),
    computed from analysis-period values only."""
    vals = panel_values(p)
    if len(vals) < 10:
        return None
    p5, p95 = np.quantile(vals, [0.05, 0.95])
    if not (p95 > p5 and (vals.max() - vals.min()) > base.ZOOM_TRIGGER * (p95 - p5)):
        return None
    lo, hi = np.quantile(vals, base.ZOOM_QUANTILES)
    pad = 0.12 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    return min(lo, -0.05 * (hi - lo)), max(hi, 0.05 * (hi - lo))


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def _draw_panel(ax, p: Panel, ylim=None) -> tuple[int, dict]:
    u = cfg.UNITS[p.unit]
    beyond, plotted = 0, {}
    for ln in p.lines:
        if not ln.n_valid:
            plotted[ln.key] = 0
            continue
        x, y = plotting.line_xy(ln.frame, "quarterly")
        plotted[ln.key] = int(np.isfinite(y).sum())
        ys = y * u["scale"]
        ax.plot(x, ys, color=ln.color, linewidth=2.0, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        v = ln.valid
        vy = v["y"].to_numpy(dtype=float) * u["scale"]
        vx = v["x"].to_numpy()
        inside = np.ones(len(vy), bool) if ylim is None else (vy >= ylim[0]) & (vy <= ylim[1])
        ax.plot(vx[inside], vy[inside], linestyle="none", marker="o", markersize=4.6, color=ln.color,
                markeredgecolor=base.SURFACE, markeredgewidth=0.7, zorder=4)
        if ylim is not None:
            for mask, edge, mk in ((vy > ylim[1], ylim[1], "^"), (vy < ylim[0], ylim[0], "v")):
                if mask.any():
                    ax.plot(vx[mask], np.full(mask.sum(), edge), linestyle="none", marker=mk, markersize=6.5,
                            color=ln.color, markeredgecolor=base.TEXT_PRIMARY, markeredgewidth=0.5, zorder=5,
                            clip_on=False)
                    beyond += int(mask.sum())
    ax.axhline(0, color=base.TEXT_SECONDARY, linewidth=1.1, linestyle=(0, (6, 4)), zorder=2)
    if ylim is not None:
        ax.set_ylim(*ylim)
    vals = panel_values(p)
    span = (ylim[1] - ylim[0]) if ylim else ((vals.max() - vals.min()) if len(vals) else 1.0)
    ax.yaxis.set_major_formatter(plotting._formatter(u, span))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_ylabel(u["label"], color=base.TEXT_SECONDARY, fontsize=9)
    if not len(vals):
        ax.text(0.5, 0.5, "No valid analysis-period observations", transform=ax.transAxes, ha="center",
                va="center", color=base.TEXT_SECONDARY, fontsize=10)
    return beyond, plotted


def fmt_missing(dates: list[pd.Timestamp]) -> str:
    """Quarter ends as compact runs, e.g. '2015Q1-2017Q1, 2018Q1'."""
    if not dates:
        return "none"
    q = sorted(d.year * 4 + d.quarter - 1 for d in dates)
    runs, start, prev = [], q[0], q[0]
    for v in q[1:] + [None]:
        if v is not None and v == prev + 1:
            prev = v
            continue
        lab = lambda k: f"{k // 4}Q{k % 4 + 1}"  # noqa: E731
        runs.append(lab(start) if start == prev else f"{lab(start)}–{lab(prev)}")
        if v is not None:
            start = prev = v
    return ", ".join(runs)


def draw(fig_spec: RelationshipFigure, path: Path) -> dict:
    MAIN, ZOOM, GAP, ZGAP = 2.75, 1.85, 0.95, 0.75
    heights, slots = [], []                      # slots: (row index, "main"|"zoom")
    for i, row in enumerate(fig_spec.rows):
        heights.append(MAIN)
        slots.append((i, "main"))
        if row.left.zoom or row.right.zoom:
            heights.append(ZOOM)
            slots.append((i, "zoom"))
    sig_rows = [t for t in cfg.TRANSFORMS if t in fig_spec.signals]
    table_h = 0.30 + 0.22 * (len(sig_rows) + 1)
    top_in, bot_in = 1.55 + 0.17 * (len(textwrap.wrap(f'Formula: {fig_spec.formula}', 165))), 0.6
    gaps = sum(ZGAP if kind == "zoom" else GAP for _, kind in slots[1:]) + GAP
    H = sum(heights) + table_h + top_in + bot_in + gaps
    W = 14.0
    fig = plt.figure(figsize=(W, H), dpi=base.DPI, facecolor=base.SURFACE)

    y_top = 1 - top_in / H
    manifest = {"panels": [], "beyond_zoom": 0, "zoom_panels": 0}
    axes_main = []
    cursor = y_top
    for (i, kind), h in zip(slots, heights):
        if kind == "zoom":
            cursor -= ZGAP / H
        elif axes_main:
            cursor -= GAP / H
        bottom = cursor - h / H
        row = fig_spec.rows[i]
        for col, p in enumerate((row.left, row.right)):
            left = 0.065 + col * 0.495
            ax = fig.add_axes((left, bottom, 0.415, h / H))
            plotting._style(ax)
            if kind == "main":
                beyond, plotted = _draw_panel(ax, p)
                ax.set_title(p.title + (" — full range" if p.zoom else ""), loc="left", fontsize=9.5,
                             color=base.TEXT_PRIMARY, pad=6)
                manifest["panels"].append({"row": row.label, "panel": p.title, "unit": p.unit,
                                           "plotted": plotted, "valid": {ln.key: ln.n_valid for ln in p.lines},
                                           "zoom": bool(p.zoom)})
                axes_main.append(ax)
            elif p.zoom:
                beyond, _ = _draw_panel(ax, p, ylim=p.zoom)
                manifest["beyond_zoom"] += beyond
                manifest["zoom_panels"] += 1
                ax.set_title(f"Central range ({base.ZOOM_QUANTILES[0]:.1%}–{base.ZOOM_QUANTILES[1]:.1%} quantiles): "
                             f"{beyond} observation(s) beyond this view drawn as edge triangles, not removed",
                             loc="left", fontsize=8.5, color=base.TEXT_SECONDARY, pad=6)
            else:
                ax.axis("off")
                ax.text(0.02, 0.5, "Full range is readable; no central-range panel needed.",
                        transform=ax.transAxes, fontsize=8.5, color=base.TEXT_SECONDARY, va="center")
        cursor = bottom
    for ax in axes_main[-2:]:
        ax.set_xlabel("Calendar quarter-end observation date (inputs as known on that date)",
                      color=base.TEXT_SECONDARY, fontsize=9)

    # Title block
    fs = fig_spec
    sec = cfg.FAMILIES[fs.family][1]
    fig.text(0.065, 1 - 0.22 / H, f"{fs.title}  ·  Section {sec} {cfg.FAMILIES[fs.family][2]}", fontsize=14.5,
             fontweight="bold", color=base.TEXT_PRIMARY, va="top")
    fig.text(0.065, 1 - 0.6 / H,
             f"First term: {leg_label(fs.first_term)}   ·   Second term: {leg_label(fs.second_term)}\n"
             + "\n".join(textwrap.wrap(f"Formula: {fs.formula}", 165)) + "\n"
             "Analysis period only: observation dates 2015-03-31 to 2021-12-31, information available "
             "2015-01-01 to 2021-12-31  ·  spreads in percentage points (pp) or z-score units (σ)",
             fontsize=9, color=base.TEXT_SECONDARY, va="top", linespacing=1.45)
    seen, handles = set(), []
    for row in fs.rows:
        for p in (row.left, row.right):
            for ln in p.lines:
                lab = ln.label if ln.key not in fs.signals.values() else "Cross-subsector spread"
                if lab in seen:
                    continue
                seen.add(lab)
                handles.append(Line2D([0], [0], color=ln.color, linewidth=2.2, marker="o", markersize=5,
                                      markeredgecolor=base.SURFACE, label=lab))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 1 - (top_in - 0.42) / H), ncol=len(handles),
               frameon=False, fontsize=9.5, handlelength=2.2, borderaxespad=0, labelcolor=base.TEXT_PRIMARY)

    # Coverage table (spreads)
    at = fig.add_axes((0.065, bot_in / H, 0.9, table_h / H))
    at.axis("off")
    cols = [0.0, 0.34, 0.42, 0.51, 0.60]
    heads = ["Signal (analysis period)", "Valid obs", "First", "Last", "Quarter ends without a value"]
    row_h = 1.0 / (len(sig_rows) + 1.2)
    for cx, hd in zip(cols, heads):
        at.text(cx, 1.0, hd, transform=at.transAxes, fontsize=8.5, fontweight="bold", color=base.TEXT_PRIMARY,
                va="top")
    for k, t in enumerate(sig_rows):
        ln = next(l for row in fs.rows for l in row.right.lines if l.key == fs.signals[t])
        yy = 1.0 - (k + 1.1) * row_h
        cells = [fs.signals[t], str(ln.n_valid), ln.first.strftime("%Y-%m-%d") if ln.n_valid else "-",
                 ln.last.strftime("%Y-%m-%d") if ln.n_valid else "-",
                 textwrap.shorten(fmt_missing(ln.missing()), 95, placeholder=" …")]
        for cx, txt in zip(cols, cells):
            at.text(cx, yy, txt, transform=at.transAxes, fontsize=8.5, color=base.TEXT_PRIMARY, va="top")
    fig.text(0.065, 0.14 / H,
             "Source: cross-subsector signals derived from licensed LSEG/Refinitiv data (not for redistribution). "
             "Inputs: Section 2 matched-constituent aggregates\n"
             "(sum over a matched set; at least 2 valid and 2/3 of eligible constituents).\n"
             "Values as engineered: no winsorization, interpolation, smoothing or imputation; lines join consecutive "
             "quarter ends only; markers = individual observations; dashed line = zero.",
             fontsize=7.5, color=base.TEXT_SECONDARY, va="bottom", linespacing=1.45)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=base.DPI, facecolor=base.SURFACE, metadata={"Software": None})
    plt.close(fig)
    tmp.replace(path)
    return manifest
