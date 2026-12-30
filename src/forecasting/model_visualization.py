"""Figures for model estimation (analysis period) and, separately, for testing results.

Estimation figures are drawn only from analysis-period fits and validation predictions
and go to project-notes/forecasting-analysis/figures/model-estimation/ (git-ignored).
The testing-period functions at the bottom are infrastructure: they are exercised with
synthetic data in the tests and are not called by the estimation stage.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from exploratory_analysis import config as ea  # noqa: E402
from exploratory_analysis.cross_subsector_config import SUBSECTOR_COLORS  # noqa: E402
from forecasting import config as cfg  # noqa: E402
from forecasting import model_config as mc  # noqa: E402
from forecasting import posterior_diagnostics as PD  # noqa: E402
from forecasting.visualization import (BLUE, DIVERGING, GRID, ORANGE, SURFACE, TEXT, TEXT2, _finish, _save,  # noqa: E402
                                       _style)

MODEL_LABEL = {"naive": "Naive 0.5", "beta_bernoulli": "Beta-Bernoulli", "traditional": "Traditional",
               "model_1": "Model 1", "model_2": "Model 2", "model_3": "Model 3",
               "model_3_s11_extension": "Model 3 + S11"}
MODEL_TICK = {"naive": "Naive\n0.5", "beta_bernoulli": "Beta-\nBernoulli", "traditional": "Trad.",
              "model_1": "Model\n1", "model_2": "Model\n2", "model_3": "Model\n3", "model_3_s11_extension": "M3 +\nS11"}
# fixed model colours (house palette order); baselines in neutral greys
MODEL_COLOR = {"naive": "#9e9e9e", "beta_bernoulli": "#5f5f5f", "traditional": ea.PALETTE[0],
               "model_1": ea.PALETTE[1], "model_2": ea.PALETTE[2], "model_3": ea.PALETTE[3],
               "model_3_s11_extension": ea.PALETTE[4]}
CHAIN_COLORS = ea.PALETTE[:4]


def _grid(n: int, ncols: int, w: float, h: float):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows + 0.9), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:n]


def _short(p: str) -> str:
    return p.replace("alpha[", "α · ").replace("beta[", "β · ").rstrip("]")


def _draws(idata) -> tuple[np.ndarray, list[str]]:
    """(chains, draws, params) array in parameter order."""
    a = idata.posterior["alpha"].transpose("chain", "draw", "subsector").to_numpy()
    b = idata.posterior["beta"].transpose("chain", "draw", "feature").to_numpy()
    names = [f"alpha[{s}]" for s in idata.posterior["subsector"].to_numpy()] + \
            [f"beta[{f}]" for f in idata.posterior["feature"].to_numpy()]
    return np.concatenate([a, b], axis=2), names


def trace_plot(fit, out: Path) -> str:
    x, names = _draws(fit.idata)
    fig, axes = _grid(len(names), 3, 3.6, 1.35)
    for k, ax in enumerate(axes):
        for c in range(x.shape[0]):
            ax.plot(x[c, :, k], color=CHAIN_COLORS[c % 4], linewidth=0.35, alpha=0.8)
        ax.set_title(_short(names[k]), loc="left", fontsize=8, color=TEXT)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6)
        _style(ax)
        ax.tick_params(labelsize=7)
    sc = fit.screen
    _finish(fig, f"MCMC traces: {fit.spec.fit_id}",
            f"{x.shape[0]} chains x {x.shape[1]} retained draws (one colour per chain) · max R-hat {sc['max_r_hat']:.3f} · "
            f"min bulk ESS {sc['min_ess_bulk']:.0f} · divergences {sc['n_divergences']}")
    return _save(fig, out / f"trace__{fit.spec.fit_id}.png")


def prior_posterior_plot(fit, priors: mc.Priors, out: Path) -> str:
    x, names = _draws(fit.idata)
    x = x.reshape(-1, x.shape[2])
    fig, axes = _grid(len(names), 3, 3.6, 1.5)
    for k, ax in enumerate(axes):
        is_a = names[k].startswith("alpha")
        mu, sd = (priors.intercept_mean, priors.intercept_sd) if is_a else (priors.coefficient_mean, priors.coefficient_sd)
        g = np.linspace(mu - 3.2 * sd, mu + 3.2 * sd, 200)
        ax.hist(x[:, k], bins="auto", density=True, color=BLUE, alpha=0.75, edgecolor="none")
        ax.plot(g, stats.norm.pdf(g, mu, sd), color=ORANGE, linewidth=1.6)
        ax.axvline(0, color="#9e9e9e", linewidth=0.8)
        ax.set_title(_short(names[k]), loc="left", fontsize=8, color=TEXT)
        ax.set_yticks([])
        _style(ax)
        ax.tick_params(labelsize=7)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.75, label="posterior"),
                            plt.Line2D([], [], color=ORANGE, lw=1.6, label="prior")],
                   frameon=False, fontsize=7, loc="upper left")
    _finish(fig, f"Prior versus posterior: {fit.spec.fit_id}",
            f"{fit.bundle['n_training_rows']} training rows · Normal priors, intercept SD {priors.intercept_sd:g}, "
            f"slope SD {priors.coefficient_sd:g} · a posterior close to its prior means the data add little")
    return _save(fig, out / f"prior_vs_posterior__{fit.spec.fit_id}.png")


def forest_plot(coef: pd.DataFrame, fit_ids: list[str], title: str, subtitle: str, out: Path, name: str) -> str:
    c = coef[coef["fit_id"].isin(fit_ids) & coef["kind"].eq("slope")]
    feats = [f for f in cfg.FEATURE_ORDER if f in set(c["name"])]
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(feats) + 1.9))
    n = len(fit_ids)
    for i, fid in enumerate(fit_ids):
        g = c[c["fit_id"] == fid].set_index("name")
        if g.empty:
            continue
        model = g["model"].iloc[0]
        ys = [feats.index(f) + (i - (n - 1) / 2) * 0.17 for f in g.index]
        ax.hlines(ys, g["ci_low"], g["ci_high"], color=MODEL_COLOR[model], linewidth=1.8)
        ax.plot(g["posterior_mean"], ys, "o", color=MODEL_COLOR[model], markersize=4.5, markeredgecolor=SURFACE,
                markeredgewidth=0.8, label=MODEL_LABEL[model])
    ax.axvline(0, color="#9e9e9e", linewidth=0.9)
    single = set(c.loc[c["single_subsector_feature"], "name"])
    ax.set_yticks(range(len(feats)), [f + (" *" if f in single else "") for f in feats])
    ax.invert_yaxis()
    ax.set_xlabel("Slope on the log-odds scale (posterior mean and 90% credible interval)", color=TEXT2)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.13 * 13 / max(len(feats), 4)))
    _finish(fig, title, subtitle + " · * = applies to one subsector only")
    return _save(fig, out / name)


def correlation_heatmap(fit, out: Path) -> str:
    C = PD.correlation_matrix(fit.bundle, fit.idata)
    k = len(C)
    fig, ax = plt.subplots(figsize=(0.47 * k + 3.2, 0.47 * k + 2.6))
    im = ax.imshow(C.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(k):
        for j in range(k):
            if i != j:
                v = C.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.8,
                        color=SURFACE if abs(v) > 0.6 else TEXT)
    lab = [_short(n) for n in C.index]
    ax.set_xticks(range(k), lab, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(k), lab, fontsize=7)
    _style(ax)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=TEXT2)
    _finish(fig, f"Posterior correlations: {fit.spec.fit_id}",
            "Correlation of parameter draws · strong values mean the data cannot separate the two parameters")
    return _save(fig, out / f"posterior_correlation__{fit.spec.fit_id}.png")


def prior_predictive_plot(fits: list, out: Path) -> str:
    fig, axes = _grid(len(fits), min(len(fits), 4), 3.0, 2.5)
    lo, hi = mc.PRIOR_PREDICTIVE["extreme_low"], mc.PRIOR_PREDICTIVE["extreme_high"]
    for ax, f in zip(axes, fits):
        p = f.prior["p"].ravel()
        ax.hist(p, bins=np.linspace(0, 1, 41), density=True, color=MODEL_COLOR[f.spec.model], edgecolor=SURFACE,
                linewidth=0.3)
        ext = float(((p < lo) | (p > hi)).mean())
        ax.set_title(f"{MODEL_LABEL[f.spec.model]} · {len(f.design.features)} slopes", loc="left", fontsize=8.5, color=TEXT)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel(f"prior-implied probability · {ext:.0%} outside [{lo:g}, {hi:g}]", fontsize=7.5, color=TEXT2)
        _style(ax)
    _finish(fig, "Prior predictive outperformance probabilities",
            f"{fits[0].prior['p'].shape[0]} prior draws x training rows · before seeing any label")
    return _save(fig, out / "prior_predictive_probabilities.png")


_SHORT_SUB = {"all": "All", "chip_design": "Design", "memory": "Memory", "foundries": "Foundry",
              "packaging_testing": "Pkg/test", "equipment": "Equip."}


def ppc_plot(ppc: pd.DataFrame, fit_id: str, out: Path) -> str:
    d = ppc[ppc["fit_id"] == fit_id]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.7), gridspec_kw={"width_ratios": [1.25, 1.2, 1.25]})

    def panel(ax, g, labels, title, colors=None):
        x = np.arange(len(g))
        ax.vlines(x, g["replicated_p05"], g["replicated_p95"], color="#bdbdbd", linewidth=5, zorder=1)
        ax.scatter(x, g["replicated_mean"], marker="_", s=140, color=TEXT2, zorder=2, label="replicated mean, 5-95% band")
        ax.scatter(x, g["observed"], s=34, color=colors or BLUE, edgecolor=SURFACE, linewidth=0.8, zorder=3,
                   label="observed")
        ax.set_xticks(x, labels, fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=9, color=TEXT)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        _style(ax)

    g = d[d["statistic"] == "outperformance_frequency"]
    lab = [_SHORT_SUB.get(s, s) for s in g["group"]]
    panel(axes[0], g, lab, "Outperformance frequency",
          ["#191919" if s == "all" else SUBSECTOR_COLORS[s] for s in g["group"]])
    g = d[d["statistic"].str.startswith("share_of_months_with_")]
    panel(axes[1], g, [s.split("_")[4] for s in g["statistic"]], "Share of months with k outperformers")
    axes[1].set_xlabel("k of 5 subsectors (complete months only)", fontsize=7.5, color=TEXT2)
    g = d[d["statistic"] == "same_outcome_next_month"]
    lab = [_SHORT_SUB.get(s, s) for s in g["group"]]
    panel(axes[2], g, lab, "Same outcome in the next month",
          ["#191919" if s == "all" else SUBSECTOR_COLORS[s] for s in g["group"]])
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.14), ncol=2)
    _finish(fig, f"Posterior predictive checks: {fit_id}",
            "Replicated outcomes are independent Bernoulli draws given fitted probabilities · in-sample, not forecast performance")
    return _save(fig, out / f"posterior_predictive__{fit_id}.png")


def validation_comparison_plot(metrics: pd.DataFrame, out: Path) -> str:
    p = metrics[(metrics["scope"] == "pooled") & (metrics["comparison"] == "validation_pooled_primary")]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))
    naive = {"brier_score": 0.25, "log_loss": float(np.log(2)), "mean_ic": 0.0}
    for ax, (col, title) in zip(axes, [("brier_score", "Brier score (lower is better)"),
                                       ("log_loss", "Log loss (lower is better)"),
                                       ("mean_ic", "Mean monthly Spearman IC (higher is better)")]):
        x = np.arange(len(p))
        ax.bar(x, p[col], color=[MODEL_COLOR[m] for m in p["model"]], width=0.62, edgecolor=SURFACE, linewidth=1.2)
        if col == "brier_score" and "brier_ci_low" in p:
            ok = p["brier_ci_low"].notna().to_numpy()
            ax.vlines(x[ok], p["brier_ci_low"][ok], p["brier_ci_high"][ok], color=TEXT, linewidth=1.1)
        ax.axhline(naive[col], color="#9e9e9e", linewidth=0.9, linestyle="--")
        for xi, v in zip(x, p[col]):
            if np.isfinite(v):
                ax.text(xi, v + (0.004 if v >= 0 else -0.004), f"{v:.3f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=7.5, color=TEXT)
        ax.set_xticks(x, [MODEL_TICK[m] for m in p["model"]], fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=9, color=TEXT)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        _style(ax)
    n, nd = (int(p["common_rows"].iloc[0]), int(p["common_dates"].iloc[0])) if len(p) else (0, 0)
    _finish(fig, "Chronological validation: pooled out-of-fold comparison",
            f"{n} identical subsector-months over {nd} dates · dashed = uninformative 0.5 forecast · "
            "bars on Brier = 90% date-block bootstrap · developmental check, not a test")
    return _save(fig, out / "validation_model_comparison.png")


def validation_by_fold_plot(metrics: pd.DataFrame, out: Path) -> str:
    f = metrics[metrics["scope"] == "fold"]
    folds = list(dict.fromkeys(f["fold"]))
    models = [m for m in MODEL_LABEL if (f["model"] == m).any()]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        g = f[f["model"] == m].set_index("fold").reindex(folds)
        ax.bar(np.arange(len(folds)) + (i - (len(models) - 1) / 2) * w, g["brier_score"], width=w * 0.92,
               color=MODEL_COLOR[m], label=MODEL_LABEL[m], edgecolor=SURFACE, linewidth=0.8)
    ax.axhline(0.25, color="#9e9e9e", linewidth=0.9, linestyle="--")
    n = f.drop_duplicates("fold").set_index("fold")["n"].reindex(folds)
    ax.set_xticks(range(len(folds)), [f"{k}\n({int(v)} rows)" for k, v in n.items()])
    ax.set_ylabel("Brier score", color=TEXT2)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _finish(fig, "Chronological validation: Brier score by fold",
            "Each fold trained only on labels realised before its first forecast date · dashed = 0.5 forecast")
    return _save(fig, out / "validation_brier_by_fold.png")


def draw_estimation(res: dict, priors: mc.Priors, out: Path) -> list[str]:
    fits = res["fits"]
    names = []
    for f in fits.values():
        names += [trace_plot(f, out), prior_posterior_plot(f, priors, out), correlation_heatmap(f, out),
                  ppc_plot(res["ppc"], f.spec.fit_id, out)]
    chain = [mc.fit_id("common_primary", m) for m in mc.ABLATION_CHAIN if mc.fit_id("common_primary", m) in fits]
    if chain:
        n = fits[chain[0]].bundle["n_training_rows"]
        names.append(forest_plot(res["coef"], chain, "Posterior slopes across the primary ablation chain",
                                 f"Common primary sample ({n} rows) · association under the working likelihood, not causal effects",
                                 out, "coefficient_forest__primary_ablation.png"))
        names.append(prior_predictive_plot([fits[c] for c in chain], out))
    s11 = [x for x in (mc.fit_id("common_primary", "model_3"), mc.fit_id("common_s11", "model_3"),
                       mc.fit_id("common_s11", "model_3_s11_extension")) if x in fits]
    if len(s11) >= 2:
        names.append(forest_plot(res["coef"], s11, "Posterior slopes: Model 3 versus the S11 extension",
                                 "Common S11 comparison sample · robustness extension, outside the primary ablation",
                                 out, "coefficient_forest__s11_extension.png"))
    v = res.get("validation")
    if v is not None and len(v["metrics"]):
        names += [validation_comparison_plot(v["metrics"], out), validation_by_fold_plot(v["metrics"], out)]
    return names


# --------------------------------------------------------------------------- #
# Testing-period figures (infrastructure; not called during estimation)
# --------------------------------------------------------------------------- #
def calibration_plot(calibration: pd.DataFrame, out: Path, name: str = "calibration.png") -> str:
    """``calibration``: model, bin_low, bin_high, n, mean_probability, observed_frequency."""
    models = [m for m in MODEL_LABEL if (calibration["model"] == m).any()]
    fig, axes = _grid(len(models), min(len(models), 4), 2.9, 2.9)
    for ax, m in zip(axes, models):
        g = calibration[(calibration["model"] == m) & (calibration["n"] > 0)]
        ax.plot([0, 1], [0, 1], color="#9e9e9e", linewidth=0.9, linestyle="--")
        ax.plot(g["mean_probability"], g["observed_frequency"], "-o", color=MODEL_COLOR[m], markersize=5,
                markeredgecolor=SURFACE)
        for r in g.itertuples():
            ax.text(r.mean_probability, r.observed_frequency + 0.04, str(int(r.n)), ha="center", fontsize=7, color=TEXT2)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(MODEL_LABEL[m], loc="left", fontsize=9, color=TEXT)
        ax.set_xlabel("forecast probability", fontsize=7.5, color=TEXT2)
        ax.grid(True, color=GRID, linewidth=0.6)
        _style(ax)
    axes[0].set_ylabel("observed frequency", fontsize=7.5, color=TEXT2)
    _finish(fig, "Probability calibration", "Observed outperformance frequency by forecast-probability bin · labels = rows in bin")
    return _save(fig, out / name)


def ic_plot(ic: pd.DataFrame, out: Path, name: str = "information_coefficient.png") -> str:
    """``ic``: model, month_end, ic_spearman, valid."""
    models = [m for m in MODEL_LABEL if (ic["model"] == m).any()]
    fig, axes = plt.subplots(len(models), 1, figsize=(9.0, 1.3 * len(models) + 1.2), sharex=True, sharey=True, squeeze=False)
    for ax, m in zip(axes.ravel(), models):
        g = ic[(ic["model"] == m) & ic["valid"]]
        ax.bar(g["month_end"], g["ic_spearman"], width=20, color=MODEL_COLOR[m])
        ax.axhline(0, color="#9e9e9e", linewidth=0.8)
        if len(g):
            ax.axhline(g["ic_spearman"].mean(), color=TEXT, linewidth=0.9, linestyle="--")
        ax.text(0.005, 0.95, f"{MODEL_LABEL[m]} · mean IC {g['ic_spearman'].mean():.2f} over {len(g)} dates",
                transform=ax.transAxes, fontsize=8, va="top", color=TEXT)
        ax.set_ylim(-1.05, 1.3)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6)
        _style(ax)
    _finish(fig, "Monthly cross-sectional information coefficient",
            "Spearman correlation of forecast probability and realised 3-month relative return across subsectors")
    return _save(fig, out / name)


def wealth_plot(monthly: pd.DataFrame, out: Path, name: str = "portfolio_wealth.png") -> str:
    """``monthly``: model, formation_date, portfolio_return, benchmark_return, status."""
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    models = [m for m in MODEL_LABEL if (monthly["model"] == m).any()]
    bench_done = False
    for m in models:
        g = monthly[(monthly["model"] == m) & monthly["status"].eq("ok")].sort_values("formation_date")
        if g.empty:
            continue
        w = np.cumprod(1 + g["portfolio_return"].to_numpy())
        axes[0].plot(g["formation_date"], w, color=MODEL_COLOR[m], linewidth=1.8, label=MODEL_LABEL[m])
        axes[1].plot(g["formation_date"], w / np.maximum.accumulate(np.maximum(w, 1.0)) - 1, color=MODEL_COLOR[m], linewidth=1.4)
        if not bench_done:
            axes[0].plot(g["formation_date"], np.cumprod(1 + g["benchmark_return"].to_numpy()), color=TEXT,
                         linewidth=1.4, linestyle="--", label="Equal-weighted benchmark")
            bench_done = True
    axes[0].set_ylabel("Wealth (start = 1)", color=TEXT2)
    axes[1].set_ylabel("Drawdown", color=TEXT2)
    for ax in axes:
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    _finish(fig, "Long-only top-2 subsector portfolio", "Monthly rebalanced, gross of costs · months without a complete portfolio are omitted")
    return _save(fig, out / name)
