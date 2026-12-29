"""Static research figures (PNG) from analysis-period results only.

Every figure is drawn from data/temporal outputs, which contain only 2015-2021
observations; each figure asserts that no plotted date is outside the analysis
period. Figures go to project-notes/temporal-analysis/figures/ (git-ignored: derived
from licensed data). House style follows the exploratory-analysis figures; no dual axes.
"""
from __future__ import annotations

import logging
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch  # noqa: E402

from temporal_modelling import config as cfg  # noqa: E402

log = logging.getLogger("temporal")
EW, MCW, MATCHED = "equal_weighted", "market_cap_weighted", "matched_equal_weighted"
METHOD_STYLE = {EW: (cfg.PALETTE[0], "-", "EW (primary)"), MCW: (cfg.PALETTE[1], "--", "MCW"),
                MATCHED: (cfg.PALETTE[2], ":", "EW matched")}
NEG, POS, MID = cfg.PALETTE[1], cfg.PALETTE[0], "#f2f2f2"
DIVERGING = LinearSegmentedColormap.from_list("rho", [NEG, MID, POS])
SUBSECTOR_LABEL = {"end_market_demand": "End-market\ndemand", "chip_design": "Chip\ndesign", "memory": "Memory",
                   "foundries": "Foundries", "packaging_testing": "Packaging\n& testing", "equipment": "Equipment",
                   "manufacturing_combined": "Manufacturing\n(combined)"}


def _style(ax, dates: bool = True) -> None:
    ax.set_facecolor(cfg.SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
        ax.spines[s].set_linewidth(0.8)
    ax.grid(True, axis="y", color=cfg.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=cfg.TEXT_SECONDARY, labelsize=9, length=3)
    if dates:
        ax.set_xlim(cfg.ANALYSIS_START - pd.Timedelta(days=45), cfg.ANALYSIS_END + pd.Timedelta(days=45))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _title(fig, title: str, subtitle: str = "") -> float:
    """Title + subtitle at fixed inch offsets from the top; returns the top of the plotting area."""
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.28 / h, title, ha="left", va="center", fontsize=12, color=cfg.TEXT_PRIMARY,
             fontweight="semibold")
    if subtitle:
        fig.text(0.01, 1 - 0.55 / h, subtitle, ha="left", va="center", fontsize=9, color=cfg.TEXT_SECONDARY)
    return 1 - (0.8 if subtitle else 0.55) / h


def _finish(fig, title: str, subtitle: str = "") -> None:
    top = _title(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0, 1, top))


def _assert_analysis(*series) -> None:
    for s in series:
        s = pd.to_datetime(pd.Series(s)).dropna()
        if len(s) and (s.min() < cfg.ANALYSIS_START or s.max() > cfg.ANALYSIS_END):
            raise AssertionError("figure would plot dates outside the 2015-2021 analysis period")


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=cfg.SURFACE, metadata={"Software": None})
    plt.close(fig)
    return str(path)


def label(rel: dict, role: str) -> str:
    s = rel[role]
    sub = (s.get("subsector") or "").replace(" -> ", "→")
    return f"{sub.replace('_', ' ')}: {rel[f'{role}_signal']}"


def _series(series: pd.DataFrame, rid: str, role: str, method: str) -> pd.DataFrame:
    s = series[(series["relationship_id"] == rid) & (series["role"] == role) & (series["method"] == method)]
    return s[s["is_new"].astype(bool)].sort_values("date")


def _line(ax, df: pd.DataFrame, color: str, ls: str, freq_months: int, lab: str, lw: float = 1.8) -> None:
    """Join consecutive calendar observations only; breaks at gaps (nothing filled)."""
    if df.empty:
        return
    d = pd.to_datetime(df["date"]).reset_index(drop=True)
    v = df["value"].to_numpy(float)
    gap = d.diff().dt.days.fillna(0) > freq_months * 31 + 5
    seg = gap.cumsum().to_numpy()
    first = True
    for g in np.unique(seg):
        m = seg == g
        ax.plot(d[m], v[m], color=color, linestyle=ls, linewidth=lw, label=lab if first else None, zorder=3)
        first = False
    ax.plot(d, v, linestyle="none", marker="o", markersize=3.6, color=color, markeredgecolor=cfg.SURFACE,
            markeredgewidth=0.5, zorder=4)


def _freq_months(rel: dict, role: str) -> int:
    s, t, _ = cfg.ALIGNMENT[rel["frequency_alignment"]]
    return cfg.FREQ_UNIT_MONTHS[s if role == "source" else t]


# --------------------------------------------------------------------------- #
# Per-relationship figures
# --------------------------------------------------------------------------- #
def timeseries(rel: dict, series: pd.DataFrame, interp: dict, path: Path) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    for ax, role in zip(axes, ("source", "target")):
        for m in (EW, MCW):
            s = _series(series, rel["id"], role, m)
            _assert_analysis(s["date"])
            col, ls, lab = METHOD_STYLE[m]
            if rel[role]["level"] == "cross_subsector" and m == MCW:
                continue                          # cross-subsector series is identical under both methods
            _line(ax, s, col, ls, _freq_months(rel, role), lab, 1.8 if m == EW else 1.2)
        ax.axhline(0, color=cfg.TEXT_SECONDARY, linewidth=0.9, linestyle=(0, (5, 4)), zorder=2)
        _style(ax)
        txt = interp.get(role, "")
        ax.set_title(f"{'Source' if role == 'source' else 'Target'} — {label(rel, role)}"
                     + (f"\n{textwrap.shorten(txt, 130)}" if txt else ""), loc="left", fontsize=9,
                     color=cfg.TEXT_PRIMARY)
        units = str(rel[role].get("analysis_units", rel[role].get("original_units", ""))).split(" (")[0]
        ax.set_ylabel(units, fontsize=8, color=cfg.TEXT_SECONDARY)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    _finish(fig, f"{rel['id']}: source and target, 2015–2021",
           "Points at observation (reference) dates; distinct observations only; separate panels because units differ")
    return _save(fig, path)


def lagged(rel: dict, aligned: pd.DataFrame, path: Path) -> str:
    k = rel["economic_prior_lag"]
    p = aligned[(aligned["relationship_id"] == rel["id"]) & (aligned["method"] == EW)
                & (aligned["direction"] == "forward") & (aligned["lag"] == k)].sort_values("target_ref_date")
    _assert_analysis(p["source_ref_date"], p["target_ref_date"])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    if len(p) >= 3:
        zs = (p["source_value"] - p["source_value"].mean()) / p["source_value"].std(ddof=1)
        zt = (p["target_value"] - p["target_value"].mean()) / p["target_value"].std(ddof=1)
        t = pd.to_datetime(p["target_ref_date"]).to_numpy()
        fm = _freq_months(rel, "target")
        _line(ax, pd.DataFrame({"date": t, "value": zs.to_numpy()}), cfg.SOURCE_COLOR, "-", fm,
              f"source X(t), shifted forward {k} {rel['lag_units']} (plotted at t+{k})")
        _line(ax, pd.DataFrame({"date": t, "value": zt.to_numpy()}), cfg.TARGET_COLOR, "-", fm, "target Y(t+k)")
    ax.axhline(0, color=cfg.TEXT_SECONDARY, linewidth=0.9, linestyle=(0, (5, 4)))
    _style(ax)
    ax.set_ylabel("display z-score (within the plotted pairs)", fontsize=8, color=cfg.TEXT_SECONDARY)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _finish(fig, f"{rel['id']}: source shifted by the predetermined lag ({k} {rel['lag_units']})",
           f"Only the {len(p)} matched EW pairs; both lines rescaled to mean 0 / sd 1 for display; x = target date")
    return _save(fig, path)


def lead_lag_chart(rel: dict, ll: pd.DataFrame, path: Path, methods=(EW,)) -> str:
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    d = ll[ll["relationship_id"] == rel["id"]]
    k0 = rel["economic_prior_lag"]
    offs = {EW: 0.0, MCW: 0.12, MATCHED: 0.24}
    for m in methods:
        g = d[(d["method"] == m)].sort_values("lag")
        col, ls, lab = METHOD_STYLE[m]
        el = g[g["eligible"].astype(bool)]
        x = el["lag"].to_numpy(float) + offs[m]
        lo = el["pearson"] - el["boot_pearson_lo"]
        hi = el["boot_pearson_hi"] - el["pearson"]
        ax.errorbar(x, el["pearson"].to_numpy(float),
                    yerr=np.vstack([lo.clip(lower=0).to_numpy(float), hi.clip(lower=0).to_numpy(float)]),
                    fmt="none", ecolor=col,
                    alpha=0.45, elinewidth=1.4, capsize=2)
        fw = el[el["direction"] == "forward"]
        ax.plot(fw["lag"] + offs[m], fw["pearson"], color=col, linestyle=ls, linewidth=1.4, zorder=3)
        ax.scatter(el["lag"] + offs[m], el["pearson"], s=34, color=col, zorder=4, label=f"Pearson, {lab}",
                   edgecolor=cfg.SURFACE, linewidth=0.6)
        if m == EW:
            ax.scatter(el["lag"] + offs[m], el["spearman"], s=30, facecolor="none", edgecolor=col, zorder=4,
                       label="Spearman, EW")
            for _, r in g.iterrows():
                ax.annotate(f"n={int(r['n_pairs'])}", (r["lag"], -1.08), ha="center", fontsize=7,
                            color=cfg.TEXT_SECONDARY)
            pr = el[(el["lag"] == k0) & (el["direction"] == "forward")]
            if not pr.empty:
                ax.scatter(pr["lag"], pr["pearson"], s=150, facecolor="none", edgecolor=cfg.TEXT_PRIMARY,
                           linewidth=1.6, zorder=5, label=f"predetermined lag ({k0})")
            fwd = el[el["direction"] == "forward"]
            if not fwd.empty:
                b = fwd.loc[fwd["pearson"].abs().idxmax()]
                ax.scatter([b["lag"]], [b["pearson"]], marker="D", s=26, color=cfg.TEXT_PRIMARY, zorder=6,
                           label=f"strongest observed lag ({int(b['lag'])}, exploratory)")
            for _, r in g[~g["eligible"].astype(bool)].iterrows():
                ax.annotate("n<min", (r["lag"], 0), ha="center", fontsize=7, color=cfg.TEXT_SECONDARY)
    ax.axhline(0, color=cfg.TEXT_SECONDARY, linewidth=0.9)
    if (d["direction"] == "reverse").any():
        ax.axvspan(d["lag"].min() - 0.5, -0.5, color="#f7f7f7", zorder=0)
        ax.text(d["lag"].min() - 0.4, 0.95, "reverse: target leads", fontsize=7.5, color=cfg.TEXT_SECONDARY)
    ax.set_ylim(-1.15, 1.05)
    lags = sorted(d["lag"].unique())
    ax.set_xticks(lags)
    _style(ax, dates=False)
    ax.set_xlabel(f"lag k ({rel['lag_units']}); Corr(X(t), Y(t+k))", fontsize=9, color=cfg.TEXT_SECONDARY)
    ax.set_ylabel("correlation", fontsize=9, color=cfg.TEXT_SECONDARY)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _finish(fig, f"{rel['id']}: lead-lag profile", "Bars: 95% moving-block bootstrap intervals; non-predetermined "
           "lags are exploratory")
    return _save(fig, path)


def rolling_chart(rel: dict, rolling: pd.DataFrame, path: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.0))
    d = rolling[rolling["relationship_id"] == rel["id"]] if not rolling.empty else rolling
    if not d.empty:
        _assert_analysis(d["window_end"])
    for m in (EW, MCW):
        g = d[d["method"] == m].sort_values("window_end") if not d.empty else d
        if g.empty:
            continue
        col, ls, lab = METHOD_STYLE[m]
        ax.plot(g["window_end"], g["pearson"], color=col, linestyle=ls, linewidth=1.8, marker="o", markersize=3.4,
                label=f"Pearson, {lab}")
        if m == EW:
            ax.plot(g["window_end"], g["spearman"], color=col, linestyle=":", linewidth=1.2, label="Spearman, EW")
    ax.axhline(0, color=cfg.TEXT_SECONDARY, linewidth=0.9)
    ax.set_ylim(-1.05, 1.05)
    _style(ax)
    freq = cfg.EFFECTIVE_FREQ[rel["frequency_alignment"]]
    spec = cfg.ROLLING[freq]
    unit = "quarters" if freq == "Q" else "months"
    ax.set_ylabel("rolling correlation", fontsize=9, color=cfg.TEXT_SECONDARY)
    if d.empty:
        ax.text(0.5, 0.5, "no window reaches the minimum number of pairs", transform=ax.transAxes, ha="center",
                color=cfg.TEXT_SECONDARY)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _finish(fig, f"{rel['id']}: rolling correlation at lag {rel['economic_prior_lag']}",
           f"{spec['window']}-{unit[:-1]} calendar windows, ≥{spec['min_pairs']} pairs; x = window end; pairs enter "
           "only once the target is known")
    return _save(fig, path)


def aggregation_chart(rel: dict, ll: pd.DataFrame, agg: pd.DataFrame, path: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    k0 = rel["economic_prior_lag"]
    labels = ["Pearson (full)", "Spearman (full)", "Pearson (common dates)"]
    for i, m in enumerate((EW, MCW, MATCHED)):
        r = ll[(ll["relationship_id"] == rel["id"]) & (ll["method"] == m) & (ll["direction"] == "forward")
               & (ll["lag"] == k0)]
        a = agg[(agg["relationship_id"] == rel["id"]) & (agg["method"] == m)]
        vals = [r["pearson"].iloc[0] if len(r) else np.nan, r["spearman"].iloc[0] if len(r) else np.nan,
                a["pearson_common"].iloc[0] if len(a) and "pearson_common" in a else np.nan]
        col, _, lab = METHOD_STYLE[m]
        ax.scatter(vals, np.arange(3) + (i - 1) * 0.18, color=col, s=40, label=lab, zorder=3)
    ax.set_yticks(range(3))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=cfg.TEXT_SECONDARY, linewidth=0.9)
    ax.set_xlim(-1.05, 1.05)
    _style(ax, dates=False)
    ax.grid(True, axis="x", color=cfg.GRID)
    ax.set_xlabel(f"correlation at the predetermined lag ({k0})", fontsize=9, color=cfg.TEXT_SECONDARY)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax = axes[1]
    for m in (EW, MCW, MATCHED):
        g = ll[(ll["relationship_id"] == rel["id"]) & (ll["method"] == m) & (ll["direction"] == "forward")
               & ll["eligible"].astype(bool)].sort_values("lag")
        col, ls, lab = METHOD_STYLE[m]
        ax.plot(g["lag"], g["pearson"], color=col, linestyle=ls, marker="o", markersize=4, linewidth=1.6, label=lab)
    ax.axhline(0, color=cfg.TEXT_SECONDARY, linewidth=0.9)
    ax.set_ylim(-1.05, 1.05)
    _style(ax, dates=False)
    ax.set_xticks(sorted(set(rel["candidate_lags"]) | set(rel.get("extended_capacity_lags") or [])))
    ax.set_xlabel(f"lag ({rel['lag_units']})", fontsize=9, color=cfg.TEXT_SECONDARY)
    ax.set_title("Pearson across the lag grid", loc="left", fontsize=9)
    _finish(fig, f"{rel['id']}: equal-weighted vs market-cap-weighted",
           "EW matched = equal weights over the MCW contributors (isolates the weighting effect; equals EW when "
           "every contributor has a market cap)")
    return _save(fig, path)


def mechanical_chart(rel: dict, mech: pd.DataFrame, path: Path) -> str | None:
    r = mech[(mech["relationship_id"] == rel["id"]) & (mech["method"] == EW)
             & (mech["lag"] == rel["economic_prior_lag"])]
    if r.empty or "pearson_imbalance" not in r or pd.isna(r["pearson_imbalance"].iloc[0]):
        return None
    r = r.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    names = ["imbalance S = A − B", f"A: {r['first_component']}", f"B: {r['second_component']}", "target own lag Y(t)"]
    vals = [r["pearson_imbalance"], r["pearson_first"], r["pearson_second"], r["pearson_target_own_lag"]]
    cols = [cfg.PALETTE[0], cfg.PALETTE[2], cfg.PALETTE[3], "#9e9e9e"]
    ax.barh(range(4), vals, color=cols, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=8, color=cfg.TEXT_PRIMARY)
    ax.set_yticks(range(4))
    ax.set_yticklabels([textwrap.shorten(n, 38) for n in names], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color=cfg.TEXT_SECONDARY, linewidth=0.9)
    ax.set_xlim(-1.1, 1.1)
    _style(ax, dates=False)
    ax.set_title(f"Pearson with Y(t+{rel['economic_prior_lag']}) (n={int(r['n_common'])}, common sample)",
                 loc="left", fontsize=9)
    ax = axes[1]
    ms = ["M0", "M1", "M2", "M3", "M4"]
    lab = ["M0 own lag", "M1 +A", "M2 +B", "M3 +A+B*", "M4 +S"]
    v = [r.get(f"{m}_adj_r2", np.nan) for m in ms]
    ax.bar(range(5), v, color=["#9e9e9e", cfg.PALETTE[2], cfg.PALETTE[3], "#cfcfcf", cfg.PALETTE[0]], width=0.6)
    for i, x in enumerate(v):
        if np.isfinite(x):
            ax.text(i, x + (0.02 if x >= 0 else -0.02), f"{x:.2f}", ha="center", va="bottom" if x >= 0 else "top",
                    fontsize=8)
    fin = [x for x in v if np.isfinite(x)]
    if fin:
        lo_, hi_ = min(0, min(fin)), max(0, max(fin))
        pad = 0.18 * (hi_ - lo_ or 1)
        ax.set_ylim(lo_ - pad, hi_ + pad)
    ax.set_xticks(range(5))
    ax.set_xticklabels(lab, fontsize=8)
    ax.axhline(0, color=cfg.TEXT_SECONDARY, linewidth=0.9)
    _style(ax, dates=False)
    ax.set_title("adjusted R² (* M3 descriptive: exceeds quarterly regressor cap)", loc="left", fontsize=9)
    _finish(fig, f"{rel['id']}: imbalance vs its components ({rel['mechanical_dependence']['level']} mechanical "
                f"dependence)", textwrap.shorten(str(r.get("assessment", "")), 150))
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# Consolidated figures
# --------------------------------------------------------------------------- #
def _rel_order(master: pd.DataFrame) -> pd.DataFrame:
    order = {"within_subsector": 0, "demand_transmission": 1, "supply_capacity_transmission": 2,
             "cross_subsector_imbalance": 3}
    return master.assign(_o=master["category"].map(order)).sort_values(["_o", "relationship_id"])


def heatmap(master: pd.DataFrame, ll: pd.DataFrame, path: Path) -> str:
    m = _rel_order(master)
    cols = [(EW, "pearson", "EW\nPearson"), (EW, "spearman", "EW\nSpearman"), (MCW, "pearson", "MCW\nPearson"),
            (MCW, "spearman", "MCW\nSpearman"), (MATCHED, "pearson", "EW matched\nPearson")]
    mat = np.full((len(m), len(cols)), np.nan)
    for i, (_, r) in enumerate(m.iterrows()):
        for j, (meth, stat, _) in enumerate(cols):
            x = ll[(ll["relationship_id"] == r["relationship_id"]) & (ll["method"] == meth)
                   & (ll["direction"] == "forward") & (ll["lag"] == r["predetermined_lag"]) & ll["eligible"].astype(bool)]
            if len(x):
                mat[i, j] = x[stat].iloc[0]
    fig, ax = plt.subplots(figsize=(8.2, 15))
    ax.imshow(np.where(np.isnan(mat), 0, mat), cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, "n<min" if np.isnan(v) else f"{v:+.2f}", ha="center", va="center", fontsize=7,
                    color=cfg.TEXT_SECONDARY if np.isnan(v) else (cfg.SURFACE if abs(v) > 0.6 else cfg.TEXT_PRIMARY))
    ylab = [f"{r.relationship_id} {'●' if r.priority == 'core' else ' '} {r.source_signal[:26]} → {r.target_signal[:22]}"
            f"  (k={r.predetermined_lag}, exp {'+' if r.expected_direction == 'positive' else ('−' if r.expected_direction == 'negative' else '±')})"
            for r in m.itertuples()]
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels(ylab, fontsize=7)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[2] for c in cols], fontsize=8)
    ax.xaxis.tick_top()
    for b in np.where(m["category"].to_numpy()[1:] != m["category"].to_numpy()[:-1])[0]:
        ax.axhline(b + 0.5, color=cfg.TEXT_PRIMARY, linewidth=1.0)
    for s in ax.spines.values():
        s.set_visible(False)
    _finish(fig, "Correlation at the predetermined lag, 2015–2021",
           "● core; exp = expected sign; blue positive, orange negative; n<min = below registry minimum")
    return _save(fig, path)


def stability_heatmap(master: pd.DataFrame, rolling: pd.DataFrame, path: Path) -> str:
    m = _rel_order(master)
    r = rolling[rolling["method"] == EW].copy() if not rolling.empty else rolling
    ends = pd.date_range(cfg.ANALYSIS_START, cfg.ANALYSIS_END, freq="QE-DEC")
    mat = np.full((len(m), len(ends)), np.nan)
    for i, rid in enumerate(m["relationship_id"]):
        g = r[r["relationship_id"] == rid].set_index("window_end")["pearson"] if not r.empty else pd.Series(dtype=float)
        for j, e in enumerate(ends):
            if e in g.index:
                mat[i, j] = g.loc[e]
    keep = ~np.all(np.isnan(mat), axis=0)
    mat, ends = mat[:, keep], ends[keep]
    fig, ax = plt.subplots(figsize=(11, 15))
    masked = np.ma.masked_invalid(mat)
    cmap = DIVERGING.copy()
    cmap.set_bad("#fbfbfb")
    ax.imshow(masked, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels([f"{x.relationship_id} {'●' if x.priority == 'core' else ' '} {x.rolling_stability or ''}"
                        for x in m.itertuples()], fontsize=7)
    ax.set_xticks(range(len(ends)))
    ax.set_xticklabels([f"{e.year}Q{e.quarter}" for e in ends], fontsize=7, rotation=90)
    for b in np.where(m["category"].to_numpy()[1:] != m["category"].to_numpy()[:-1])[0]:
        ax.axhline(b + 0.5, color=cfg.TEXT_PRIMARY, linewidth=1.0)
    for s in ax.spines.values():
        s.set_visible(False)
    _finish(fig, "Rolling Pearson at the predetermined lag (EW), by window end",
           "Blank = window below the minimum number of pairs; monthly relationships shown at quarter-end windows")
    return _save(fig, path)


def aggregation_summary(master: pd.DataFrame, path: Path) -> str:
    m = _rel_order(master).dropna(subset=["ew_common_pearson", "mcw_common_pearson"])
    fig, ax = plt.subplots(figsize=(8.5, max(4, 0.26 * len(m) + 1.5)))
    y = np.arange(len(m))
    for i, r in enumerate(m.itertuples()):
        ax.plot([r.ew_common_pearson, r.mcw_common_pearson], [i, i], color="#c9c9c9", linewidth=1.6, zorder=2)
    ax.scatter(m["ew_common_pearson"], y, color=METHOD_STYLE[EW][0], s=30, zorder=3, label="EW (primary)")
    ax.scatter(m["mcw_common_pearson"], y, color=METHOD_STYLE[MCW][0], s=30, zorder=3, label="MCW")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.relationship_id} {'●' if r.priority == 'core' else ''}" for r in m.itertuples()], fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color=cfg.TEXT_SECONDARY, linewidth=0.9)
    ax.set_xlim(-1.05, 1.05)
    _style(ax, dates=False)
    ax.grid(True, axis="x", color=cfg.GRID)
    ax.set_xlabel("Pearson at the predetermined lag (common dates)", fontsize=9, color=cfg.TEXT_SECONDARY)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _finish(fig, "Equal-weighted vs market-cap-weighted aggregation", "Same pairs under both methods; ● core")
    return _save(fig, path)


NODE_POS = {"end_market_demand": (0.0, 0.55), "chip_design": (1.25, 0.55), "memory": (2.5, 1.15),
            "foundries": (2.5, -0.05), "packaging_testing": (3.75, 0.55), "equipment": (3.75, -0.75),
            "manufacturing_combined": (2.5, -1.15)}
EDGE_RAD = {("end_market_demand", "memory"): -0.35}   # curve around the chip-design node
CLASS_RANK = {"supported": 0, "contradicted": 1, "inconclusive": 2, "insufficient_data": 3}


def network(master: pd.DataFrame, path: Path) -> str:
    """One arrow per directed subsector pair; the label lists its relationships.

    Panel A shows registered hypotheses (expected sign, predetermined lag); panel B the
    analysis-period description (observed sign and evidence class). Not a causal graph."""
    fig, axes = plt.subplots(1, 2, figsize=(17, 8.6))
    edges = master[master["source_subsector"] != master["target_subsector"]]
    within = master[master["source_subsector"] == master["target_subsector"]]
    groups = list(edges.groupby(["source_subsector", "target_subsector"], sort=True))
    pairs = {k for k, _ in groups}
    sym = {"positive": "+", "negative": "−", "ambiguous": "±"}
    for p_i, ax in enumerate(axes):
        for (a_s, b_s), g in groups:
            a, b = np.array(NODE_POS[a_s]), np.array(NODE_POS[b_s])
            rad = EDGE_RAD.get((a_s, b_s), 0.22 if (b_s, a_s) in pairs else 0.0)
            n_core = int((g["priority"] == "core").sum())
            if p_i == 0:
                signs = set(g["expected_direction"])
                col = POS if signs == {"positive"} else (NEG if signs == {"negative"} else "#7a7a7a")
                lines = [f"{r.relationship_id[3:]}{'*' if r.priority == 'core' else ''} {sym[r.expected_direction]} "
                         f"k={r.predetermined_lag}{r.lag_units[0]}" for r in g.itertuples()]
            else:
                best = min(g["statistical_evidence_class"], key=lambda c: CLASS_RANK.get(c, 9))
                col = {"supported": "#1a1a1a", "contradicted": NEG}.get(best, "#b0b0b0")
                lines = [f"{r.relationship_id[3:]}{'*' if r.priority == 'core' else ''} "
                         f"{(f'{r.prior_lag_pearson:+.2f}') if pd.notna(r.prior_lag_pearson) else 'n<min'} "
                         f"{r.statistical_evidence_class[:5]}" for r in g.itertuples()]
            lw = 1.2 + 0.9 * n_core
            ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                         mutation_scale=16, color=col, linewidth=lw, shrinkA=36, shrinkB=36, zorder=2))
            mid = (a + b) / 2
            d = b - a
            perp = np.array([-d[1], d[0]]) / (np.hypot(*d) or 1)
            pos = mid - perp * rad * np.hypot(*d) * 0.5
            ax.text(pos[0], pos[1], "\n".join(lines), fontsize=6.6, ha="center", va="center", family="monospace",
                    color=cfg.TEXT_PRIMARY, zorder=3,
                    bbox=dict(boxstyle="round,pad=0.25", fc=cfg.SURFACE, ec=col, lw=0.6, alpha=0.95))
        for sub, (x, y) in NODE_POS.items():
            ax.scatter([x], [y], s=2600, color="#f4f4f4", edgecolor="#9e9e9e", linewidth=1.2, zorder=4)
            ax.text(x, y, SUBSECTOR_LABEL[sub], ha="center", va="center", fontsize=8.5, zorder=5,
                    color=cfg.TEXT_PRIMARY)
            w = within[within["source_subsector"] == sub]
            if len(w):
                if p_i == 0:
                    s_ = f"within: {len(w)} ({int((w['priority'] == 'core').sum())} core)"
                else:
                    s_ = f"within: {int((w['statistical_evidence_class'] == 'supported').sum())}/{len(w)} supported"
                ax.text(x, y + 0.27, s_, ha="center", fontsize=7.2, color=cfg.TEXT_SECONDARY, zorder=5)
        ax.set_xlim(-0.45, 4.2)
        ax.set_ylim(-1.5, 1.55)
        ax.axis("off")
    axes[0].set_title("A. Registered hypotheses (fixed before estimation)\ncolour = expected sign; line width = "
                      "number of core relationships; * core; k = predetermined lag", loc="left", fontsize=10)
    axes[1].set_title("B. Analysis-period description, 2015–2021 (EW, predetermined lag)\nlabel = Pearson and "
                      "evidence class; black = at least one supported — NOT a causal graph", loc="left", fontsize=10)
    h0 = [Line2D([], [], color=POS, lw=2, label="all expected +"), Line2D([], [], color=NEG, lw=2, label="all expected −"),
          Line2D([], [], color="#7a7a7a", lw=2, label="mixed / ambiguous")]
    axes[0].legend(handles=h0, frameon=False, fontsize=8, loc="lower left")
    h1 = [Line2D([], [], color="#1a1a1a", lw=2, label="≥1 supported"), Line2D([], [], color=NEG, lw=2, label="≥1 contradicted"),
          Line2D([], [], color="#b0b0b0", lw=2, label="inconclusive / insufficient")]
    axes[1].legend(handles=h1, frameon=False, fontsize=8, loc="lower left")
    _finish(fig, "Temporal supply chain relationship network",
            "Cross-subsector imbalances are drawn from the spread's first-leg subsector to the target subsector")
    return _save(fig, path)


# --------------------------------------------------------------------------- #
def figure_paths(rid: str) -> dict[str, Path]:
    d = cfg.FIG_DIR / rid
    return {k: d / f"{k}.png" for k in ("timeseries", "lagged", "lead_lag", "rolling", "aggregation", "mechanical")}


def draw_all(rels: list[dict], master: pd.DataFrame, res: dict, interp: dict) -> dict[str, dict[str, str]]:
    made: dict[str, dict[str, str]] = {}
    ll, aligned, series = res["lead_lag"], res["aligned"], res["series"]
    for rel in rels:
        rid = rel["id"]
        p = figure_paths(rid)
        made[rid] = {}
        eligible = bool(master.set_index("relationship_id").loc[rid, "prior_lag_eligible"])
        methods = (EW, MCW, MATCHED) if rel["priority"] == "core" else (EW, MCW)
        made[rid]["lead_lag"] = lead_lag_chart(rel, ll, p["lead_lag"], methods=(EW,) if rel["priority"] == "core" else methods)
        if rel["priority"] == "core" and eligible:
            made[rid]["timeseries"] = timeseries(rel, series, interp.get(rid, {}), p["timeseries"])
            made[rid]["lagged"] = lagged(rel, aligned, p["lagged"])
            made[rid]["rolling"] = rolling_chart(rel, res["rolling"], p["rolling"])
            made[rid]["aggregation"] = aggregation_chart(rel, ll, res["agg"], p["aggregation"])
        if "component_comparison" in rel and not res["mechanical"].empty:
            mpath = mechanical_chart(rel, res["mechanical"], p["mechanical"])
            if mpath:
                made[rid]["mechanical"] = mpath
    s = cfg.FIG_DIR / "summary"
    made["summary"] = {
        "heatmap": heatmap(master, ll, s / "predetermined_lag_heatmap.png"),
        "stability": stability_heatmap(master, res["rolling"], s / "stability_heatmap.png"),
        "aggregation": aggregation_summary(master, s / "aggregation_comparison.png"),
        "network": network(master, s / "supply_chain_network.png"),
    }
    log.info("figures: %d", sum(len(v) for v in made.values()))
    return made
