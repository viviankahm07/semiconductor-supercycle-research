"""Static coverage figures (PNG), analysis period only.

All inputs are tables built from analysis-period origins (inputs cut at 2021-12-31);
each figure asserts that no plotted date lies outside 2015-2021. Figures go to
project-notes/forecasting-analysis/figures/ (git-ignored: derived from licensed data).
House style and subsector colours follow the exploratory-analysis figures. Feature
values are never plotted against returns.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from exploratory_analysis import config as ea  # noqa: E402
from exploratory_analysis.cross_subsector_config import SUBSECTOR_COLORS, SUBSECTOR_LABELS  # noqa: E402
from forecasting import config as cfg  # noqa: E402
from forecasting import features as F  # noqa: E402

log = logging.getLogger("forecasting")
TEXT, TEXT2, GRID, SURFACE = ea.TEXT_PRIMARY, ea.TEXT_SECONDARY, ea.GRID, ea.SURFACE
BLUE, ORANGE = ea.PALETTE[0], ea.PALETTE[1]
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef4fc", BLUE])
DIVERGING = LinearSegmentedColormap.from_list("div", [ORANGE, "#f2f2f2", BLUE])
MODEL_LABEL = {"traditional": "Traditional (2)", "model_1": "Model 1 (8)", "model_2": "Model 2 (11)",
               "model_3": "Model 3 (13)", "model_3_s11_extension": "Model 3 + S11 (14)",
               "common_primary": "Common primary", "common_s11_comparison": "Common S11 comparison"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "semibold"})


def _style(ax, dates: bool = False) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=TEXT2, labelsize=8.5, length=3)
    if dates:
        ax.set_xlim(cfg.ANALYSIS_START - pd.Timedelta(days=20), cfg.ANALYSIS_END + pd.Timedelta(days=20))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _finish(fig, title: str, subtitle: str = "") -> None:
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.28 / h, title, ha="left", va="center", fontsize=12, color=TEXT, fontweight="semibold")
    if subtitle:
        fig.text(0.01, 1 - 0.55 / h, subtitle, ha="left", va="center", fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.8 if subtitle else 0.55) / h))


def _assert_analysis(*series) -> None:
    for s in series:
        s = pd.to_datetime(pd.Series(s)).dropna()
        if len(s) and (s.min() < cfg.ANALYSIS_START or s.max() > cfg.ANALYSIS_END):
            raise AssertionError("figure would plot dates outside the 2015-2021 analysis period")


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    log.info("  figure %s", path.name)
    return path.name


# --------------------------------------------------------------------------- #
def model_sample_sizes(m: pd.DataFrame, out: Path) -> str:
    _assert_analysis(m["month_end"])
    models = cfg.ALL_MODELS
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    left = np.zeros(len(models))
    for s in cfg.SUBSECTORS:
        n = np.array([int((m[f"eligible__{x}"] & m["subsector"].eq(s)).sum()) for x in models])
        ax.barh(range(len(models)), n, left=left, color=SUBSECTOR_COLORS[s], edgecolor=SURFACE, linewidth=1.5,
                height=0.62, label=SUBSECTOR_LABELS[s])
        left += n
    for i, x in enumerate(models):
        e = m[m[f"eligible__{x}"]]
        ax.text(left[i] + 4, i, f"{len(e)} rows · {e['month_end'].nunique()} months", va="center",
                fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(models)), [MODEL_LABEL[x] for x in models])
    ax.invert_yaxis()
    ax.set_xlim(0, len(m) * 1.0)
    ax.set_xlabel(f"Complete-case subsector-months (of {len(m)} possible)", color=TEXT2)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.legend(ncol=5, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _finish(fig, "Complete-case sample size by model",
            "Analysis-period origins 2015-2021 · label eligible and every applicable feature observed")
    return _save(fig, out / "model_sample_sizes.png")


def feature_coverage_heatmap(fc: pd.DataFrame, out: Path) -> str:
    feats = cfg.FEATURE_ORDER
    M = np.full((len(feats), len(cfg.SUBSECTORS)), np.nan)
    for i, f in enumerate(feats):
        for j, s in enumerate(cfg.SUBSECTORS):
            r = fc[(fc["feature"] == f) & (fc["subsector"] == s)]
            if len(r) and bool(r["applicable"].iloc[0]):
                M[i, j] = float(r["coverage_pct"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    ax.imshow(np.where(np.isnan(M), np.nan, M), cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    for i in range(len(feats)):
        for j in range(len(cfg.SUBSECTORS)):
            if np.isnan(M[i, j]):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#f5f5f5", edgecolor=SURFACE,
                                           hatch="///", linewidth=0))
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7.5, color=TEXT2)
            else:
                ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=8,
                        color=SURFACE if M[i, j] > 60 else TEXT)
    ax.set_xticks(range(len(cfg.SUBSECTORS)), [SUBSECTOR_LABELS[s] for s in cfg.SUBSECTORS], rotation=20, ha="right")
    ax.set_yticks(range(len(feats)), feats)
    ax.set_xticks(np.arange(-0.5, len(cfg.SUBSECTORS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(feats)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    _style(ax)
    for s in ax.spines.values():
        s.set_visible(False)
    _finish(fig, "Feature coverage by subsector",
            "Share of the 84 analysis months with an observed value · n/a = structurally inapplicable (not missing)")
    return _save(fig, out / "feature_coverage_by_subsector.png")


def missingness_over_time(m: pd.DataFrame, out: Path) -> str:
    _assert_analysis(m["month_end"])
    months = sorted(m["month_end"].unique())
    rows, labels = [], []
    for f in cfg.FEATURE_ORDER:
        for s in cfg.SUBSECTORS:
            g = m[m["subsector"] == s].set_index("month_end").reindex(months)
            st = g[f"{f}__status"]
            if st.eq(F.INAPPLICABLE).all():
                continue
            rows.append(np.select([st.eq(F.OBSERVED), st.eq(F.MISSING)], [1, 0], np.nan))
            labels.append(f"{f} · {SUBSECTOR_LABELS[s]}")
    M = np.vstack(rows)
    fig, ax = plt.subplots(figsize=(9.6, 0.17 * len(rows) + 1.6))
    x = mdates.date2num(pd.to_datetime(months))
    ax.imshow(M, cmap=ListedColormap([ORANGE, "#d6e6f9"]), vmin=0, vmax=1, aspect="auto", interpolation="nearest",
              extent=(x[0] - 15, x[-1] + 15, len(rows) - 0.5, -0.5))
    ax.set_yticks(range(len(rows)), labels, fontsize=6.8)
    ax.xaxis_date()
    _style(ax, dates=True)
    ax.legend(handles=[Patch(color="#d6e6f9", label="observed"), Patch(color=ORANGE, label="applicable but missing")],
              ncol=2, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.03 * 45 / len(rows)))
    _finish(fig, "Feature availability over time (applicable cells only)",
            "Rows = feature x applicable subsector · columns = analysis month-ends 2015-2021 · nothing is filled")
    return _save(fig, out / "missingness_over_time.png")


def class_balance(cb: pd.DataFrame, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True)
    for ax, (sample, title) in zip(axes, [("all_eligible_labels", "All eligible labels"),
                                          ("common_primary", "Common primary sample")]):
        d = cb[(cb["sample"] == sample) & (cb["year"] == "all") & cb["subsector"].isin(cfg.SUBSECTORS)]
        d = d.set_index("subsector").reindex(cfg.SUBSECTORS)
        x = np.arange(len(d))
        ax.bar(x, d["positives"], color=BLUE, edgecolor=SURFACE, linewidth=1.5, width=0.62, label="outperformed (y = 1)")
        ax.bar(x, d["negatives"], bottom=d["positives"], color=ORANGE, edgecolor=SURFACE, linewidth=1.5, width=0.62,
               label="did not outperform (y = 0)")
        for i, r in enumerate(d.itertuples()):
            ax.text(i, r.n + 1, f"{r.outperformance_frequency:.0%}", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x, [SUBSECTOR_LABELS[s].replace(" & ", "\n& ") for s in cfg.SUBSECTORS], fontsize=8)
        ax.set_title(title, loc="left", color=TEXT)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        _style(ax)
    axes[0].set_ylabel("Subsector-months", color=TEXT2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    _finish(fig, "Target class balance by subsector",
            "Label counts only (no features) · % = share of months the subsector outperformed the benchmark")
    return _save(fig, out / "class_balance_by_subsector.png")


def correlation_heatmaps(pear: pd.DataFrame, spear: pd.DataFrame, out: Path) -> list[str]:
    feats = cfg.MODELS["model_3"]
    names = []
    for basis, title, sub in [("design_matrix", "Feature correlations: model-ready design matrix",
                               "Common primary sample · inapplicable cells enter as 0, as the estimator sees them"),
                              ("jointly_applicable", "Feature correlations: jointly applicable rows",
                               "Common primary sample · only rows where both features are observed · blank = never jointly applicable")]:
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.4))
        for ax, (tab, lab) in zip(axes, [(pear, "Pearson"), (spear, "Spearman")]):
            t = tab[(tab["sample"] == "common_primary") & (tab["basis"] == basis)]
            M = np.eye(len(feats))
            for r in t.itertuples():
                i, j = feats.index(r.feature_a), feats.index(r.feature_b)
                M[i, j] = M[j, i] = r.correlation
            im = ax.imshow(M, cmap=DIVERGING, vmin=-1, vmax=1)
            for i in range(len(feats)):
                for j in range(len(feats)):
                    if i != j and np.isfinite(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.3,
                                color=SURFACE if abs(M[i, j]) > 0.6 else TEXT)
            ax.set_xticks(range(len(feats)), feats, rotation=60, ha="right", fontsize=7.5)
            ax.set_yticks(range(len(feats)), feats if ax is axes[0] else [""] * len(feats), fontsize=7.5)
            ax.set_title(lab, loc="left", color=TEXT)
            _style(ax)
            for s in ax.spines.values():
                s.set_visible(False)
        h = fig.get_figheight()
        fig.subplots_adjust(left=0.15, right=0.9, top=1 - 0.95 / h, bottom=0.25, wspace=0.08)
        cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.32, 0.012, 0.5]))
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8, colors=TEXT2)
        fig.text(0.01, 1 - 0.28 / h, title, ha="left", va="center", fontsize=12, color=TEXT, fontweight="semibold")
        fig.text(0.01, 1 - 0.55 / h, sub, ha="left", va="center", fontsize=9, color=TEXT2)
        names.append(_save(fig, out / f"correlation_heatmap_{basis}.png"))
    return names


def eligible_over_time(m: pd.DataFrame, out: Path) -> str:
    _assert_analysis(m["month_end"])
    models = cfg.ALL_MODELS
    fig, axes = plt.subplots(len(models), 1, figsize=(9.0, 1.15 * len(models) + 1.2), sharex=True, sharey=True)
    for ax, x in zip(axes, models):
        n = m.groupby("month_end")[f"eligible__{x}"].sum()
        lab = m.groupby("month_end")["label_eligible"].sum()
        ax.step(lab.index, lab.values, where="mid", color="#bdbdbd", linewidth=1.2)
        ax.step(n.index, n.values, where="mid", color=BLUE, linewidth=2)
        ax.set_ylim(-0.3, 7.2)
        ax.set_yticks([0, 5])
        ax.text(0.005, 0.98, MODEL_LABEL[x], transform=ax.transAxes, fontsize=8.5, color=TEXT, va="top",
                fontweight="semibold")
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        _style(ax, dates=True)
    axes[-1].legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, label="complete-case subsectors"),
                             plt.Line2D([], [], color="#bdbdbd", lw=1.2, label="subsectors with an eligible label")],
                    frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    _finish(fig, "Eligible subsectors per forecast month",
            "Count of the five prediction subsectors usable at each analysis month-end (max 5)")
    return _save(fig, out / "eligible_observations_over_time.png")


def draw_all(res: dict, diag: dict, out: Path) -> list[str]:
    m = res["master"]
    names = [model_sample_sizes(m, out), feature_coverage_heatmap(diag["feature_coverage"], out),
             missingness_over_time(m, out), class_balance(diag["class_balance"], out)]
    names += correlation_heatmaps(diag["pearson"], diag["spearman"], out)
    names.append(eligible_over_time(m, out))
    return names
