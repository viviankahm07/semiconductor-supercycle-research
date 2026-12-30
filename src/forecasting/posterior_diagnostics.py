"""MCMC convergence screening, posterior coefficient analysis and posterior predictive checks.

Convergence thresholds are screening diagnostics, not guarantees of model quality, and
MCMC effective sample size measures numerical sampling efficiency, never the number of
independent economic observations. Coefficients describe association under a pooled
Bernoulli working likelihood; they are not causal effects, and a coefficient for a
feature that applies to one subsector is identified from that subsector's rows only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting import bayesian_logistic as BL
from forecasting import model_config as mc
from forecasting import predict as PR

FOCUS_FEATURES = ["demand_transmission_gap", "demand_inventory_gap", "demand_capacity_gap",
                  "supplier_equipment_growth"]


def param_names(bundle_or_design) -> list[str]:
    subs = bundle_or_design["subsectors"] if isinstance(bundle_or_design, dict) else bundle_or_design.subsectors
    feats = bundle_or_design["features"] if isinstance(bundle_or_design, dict) else bundle_or_design.features
    return [f"alpha[{s}]" for s in subs] + [f"beta[{f}]" for f in feats]


# --------------------------------------------------------------------------- #
# Convergence
# --------------------------------------------------------------------------- #
def mcmc_diagnostics(fid: str, idata, sampler: dict) -> pd.DataFrame:
    """Per-parameter R-hat, ESS and MCSE plus sampler-level statistics (repeated on each row)."""
    import arviz as az

    s = az.summary(idata, var_names=["alpha", "beta"], kind="all", round_to=None)
    ss = idata.sample_stats
    depth = int(sampler.get("max_treedepth", 10))
    reached = int(ss["reached_max_treedepth"].sum()) if "reached_max_treedepth" in ss else \
        int((ss["tree_depth"] >= depth).sum())
    out = pd.DataFrame({"fit_id": fid, "parameter": s.index, "posterior_mean": s["mean"].to_numpy(),
                        "posterior_sd": s["sd"].to_numpy(), "r_hat": s["r_hat"].to_numpy(),
                        "ess_bulk": s["ess_bulk"].to_numpy(), "ess_tail": s["ess_tail"].to_numpy(),
                        "mcse_mean": s["mcse_mean"].to_numpy(), "mcse_sd": s["mcse_sd"].to_numpy()})
    out["mcse_mean_to_sd"] = out["mcse_mean"] / out["posterior_sd"]
    out["n_chains"] = int(idata.posterior.sizes["chain"])
    out["n_draws_per_chain"] = int(idata.posterior.sizes["draw"])
    out["n_divergences"] = int(ss["diverging"].sum())
    out["mean_acceptance_rate"] = float(ss["acceptance_rate"].mean())
    out["min_chain_acceptance_rate"] = float(ss["acceptance_rate"].mean(dim="draw").min())
    out["target_accept"] = float(sampler["target_accept"])
    out["max_tree_depth_observed"] = int(ss["tree_depth"].max())
    out["n_reached_max_treedepth"] = reached
    c = mc.CONVERGENCE
    out["pass_r_hat"] = out["r_hat"] < c["rhat_max"]
    out["pass_ess"] = (out["ess_bulk"] >= c["ess_bulk_min"]) & (out["ess_tail"] >= c["ess_tail_min"])
    out["pass_mcse"] = out["mcse_mean_to_sd"] <= c["mcse_mean_to_sd_max"]
    return out


def convergence_screen(diag: pd.DataFrame, sampler_warnings: list[str] | None = None) -> dict:
    """Fit-level screening verdict with the reasons for any failure."""
    c = mc.CONVERGENCE
    reasons = []
    if not diag["pass_r_hat"].all():
        reasons.append(f"R-hat >= {c['rhat_max']} for " + ", ".join(diag.loc[~diag["pass_r_hat"], "parameter"]))
    if not diag["pass_ess"].all():
        reasons.append("ESS below floor for " + ", ".join(diag.loc[~diag["pass_ess"], "parameter"]))
    if not diag["pass_mcse"].all():
        reasons.append("MCSE/SD above limit for " + ", ".join(diag.loc[~diag["pass_mcse"], "parameter"]))
    n_div = int(diag["n_divergences"].iloc[0])
    if n_div > c["max_divergences"]:
        reasons.append(f"{n_div} divergent transitions")
    notes = []
    if int(diag["n_reached_max_treedepth"].iloc[0]):
        notes.append(f"{int(diag['n_reached_max_treedepth'].iloc[0])} transitions reached the maximum tree depth")
    notes += list(sampler_warnings or [])
    return {"fit_id": diag["fit_id"].iloc[0], "passed": not reasons, "reasons": reasons, "notes": notes,
            "max_r_hat": float(diag["r_hat"].max()), "min_ess_bulk": float(diag["ess_bulk"].min()),
            "min_ess_tail": float(diag["ess_tail"].min()), "max_mcse_mean_to_sd": float(diag["mcse_mean_to_sd"].max()),
            "n_divergences": n_div, "mean_acceptance_rate": float(diag["mean_acceptance_rate"].iloc[0]),
            "max_tree_depth_observed": int(diag["max_tree_depth_observed"].iloc[0]),
            "n_reached_max_treedepth": int(diag["n_reached_max_treedepth"].iloc[0])}


# --------------------------------------------------------------------------- #
# Coefficients
# --------------------------------------------------------------------------- #
def coefficient_summary(bundle: dict, idata, priors: mc.Priors = mc.PRIORS) -> pd.DataFrame:
    alpha, beta = BL.posterior_arrays(idata)
    rows = []

    def add(name, kind, label, x, pm_, ps, n_rows, subs):
        lo, hi = np.quantile(x, [mc.Q_LO, mc.Q_HI])
        rows.append({"fit_id": bundle["fit_id"], "model": bundle["model"], "sample": bundle["sample"],
                     "parameter": name, "kind": kind, "name": label, "prior_mean": pm_, "prior_sd": ps,
                     "posterior_mean": float(x.mean()), "posterior_median": float(np.median(x)),
                     "posterior_sd": float(x.std(ddof=1)), "ci_low": float(lo), "ci_high": float(hi),
                     "ci_level": mc.CI, "prob_positive": float((x > 0).mean()), "prob_negative": float((x < 0).mean()),
                     "posterior_sd_to_prior_sd": float(x.std(ddof=1) / ps),
                     "odds_multiplier_median": float(np.exp(np.median(x))), "odds_multiplier_ci_low": float(np.exp(lo)),
                     "odds_multiplier_ci_high": float(np.exp(hi)), "ci_excludes_zero": bool(lo > 0 or hi < 0),
                     "n_applicable_training_rows": n_rows, "applicable_subsectors": ";".join(subs),
                     "n_applicable_subsectors": len(subs),
                     "single_subsector_feature": bool(kind == "slope" and len(subs) == 1),
                     "focus_feature": label in FOCUS_FEATURES})

    obs = pd.Series(bundle["training_observations"]).str.split("|").str[0].value_counts()
    for i, s in enumerate(bundle["subsectors"]):
        add(f"alpha[{s}]", "intercept", s, alpha[:, i], priors.intercept_mean, priors.intercept_sd,
            int(obs.get(s, 0)), [s])
    for j, f in enumerate(bundle["features"]):
        add(f"beta[{f}]", "slope", f, beta[:, j], priors.coefficient_mean, priors.coefficient_sd,
            int(bundle["applicable_rows_per_feature"][f]), bundle["applicable_subsectors_per_feature"][f])
    return pd.DataFrame(rows)


def coefficient_correlations(bundle: dict, idata) -> pd.DataFrame:
    """Posterior correlation of every parameter pair (long, upper triangle)."""
    alpha, beta = BL.posterior_arrays(idata)
    names = param_names(bundle)
    C = np.corrcoef(np.column_stack([alpha, beta]), rowvar=False)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            fa, fb = a[a.index("[") + 1:-1], b[b.index("[") + 1:-1]
            rows.append({"fit_id": bundle["fit_id"], "model": bundle["model"], "parameter_a": a, "parameter_b": b,
                         "posterior_correlation": float(C[i, j]), "abs_correlation": float(abs(C[i, j])),
                         "focus_pair": bool(fa in FOCUS_FEATURES and fb in FOCUS_FEATURES
                                            and a.startswith("beta") and b.startswith("beta"))})
    return pd.DataFrame(rows)


def correlation_matrix(bundle: dict, idata) -> pd.DataFrame:
    alpha, beta = BL.posterior_arrays(idata)
    names = param_names(bundle)
    return pd.DataFrame(np.corrcoef(np.column_stack([alpha, beta]), rowvar=False), index=names, columns=names)


# --------------------------------------------------------------------------- #
# Posterior predictive checks
# --------------------------------------------------------------------------- #
def _persistence_pairs(obs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (i, j) of the same subsector in consecutive calendar months."""
    o = obs.reset_index(drop=True)
    key = {(s, pd.Timestamp(t)): i for i, (s, t) in enumerate(zip(o["subsector"], o["month_end"]))}
    a, b = [], []
    for (s, t), i in key.items():
        j = key.get((s, t + pd.offsets.MonthEnd(1)))
        if j is not None:
            a.append(i)
            b.append(j)
    return np.asarray(a, dtype=int), np.asarray(b, dtype=int)


def _full_months(design: BL.Design) -> np.ndarray:
    """(n_full_months, n_subsectors) row indices for months where every subsector is present."""
    o = design.obs.reset_index(drop=True)
    out = []
    for _, g in o.groupby("month_end"):
        if len(g) == len(design.subsectors):
            out.append(g.index.to_numpy())
    return np.asarray(out, dtype=int).reshape(-1, len(design.subsectors))


def posterior_predictive(bundle: dict, idata, design: BL.Design, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Replicated-outcome checks. Returns (summary table, posterior mean fitted probabilities).

    For each statistic: observed value, replicated mean and 5-95% band, and the posterior
    predictive p-value P(T(y_rep) >= T(y)). Replications are independent Bernoulli draws
    given the fitted probabilities, so statistics that depend on dependence across
    subsectors or over time (number of outperformers per month, persistence) show what
    the working likelihood does not capture.
    """
    alpha, beta = BL.posterior_arrays(idata)
    p = PR.probability_draws(alpha, beta, design.X, design.sub_idx)
    rng = np.random.default_rng(int(seed))
    yrep = (rng.random(p.shape) < p).astype(np.int8)
    y = design.y.astype(int)
    rows = []

    def add(stat, group, obs_val, rep, n):
        rep = np.asarray(rep, dtype=float)
        rows.append({"fit_id": bundle["fit_id"], "model": bundle["model"], "statistic": stat, "group": group,
                     "n": int(n), "observed": float(obs_val), "replicated_mean": float(rep.mean()),
                     "replicated_p05": float(np.quantile(rep, 0.05)), "replicated_p95": float(np.quantile(rep, 0.95)),
                     "ppc_p_value": float((rep >= obs_val).mean()),
                     "observed_outside_90pct_band": bool(obs_val < np.quantile(rep, 0.05) or obs_val > np.quantile(rep, 0.95))})

    add("outperformance_frequency", "all", y.mean(), yrep.mean(axis=1), len(y))
    for i, s in enumerate(design.subsectors):
        m = design.sub_idx == i
        if m.any():
            add("outperformance_frequency", s, y[m].mean(), yrep[:, m].mean(axis=1), m.sum())
    full = _full_months(design)
    if len(full):
        obs_cnt = y[full].sum(axis=1)
        rep_cnt = yrep[:, full].sum(axis=2)                           # (draws, months)
        add("outperformers_per_month_sd", "complete_months", obs_cnt.std(), rep_cnt.std(axis=1), len(full))
        for k in range(len(design.subsectors) + 1):
            add(f"share_of_months_with_{k}_outperformers", "complete_months", (obs_cnt == k).mean(),
                (rep_cnt == k).mean(axis=1), len(full))
    a, b = _persistence_pairs(design.obs)
    if len(a):
        add("same_outcome_next_month", "all", (y[a] == y[b]).mean(), (yrep[:, a] == yrep[:, b]).mean(axis=1), len(a))
        for i, s in enumerate(design.subsectors):
            m = design.sub_idx[a] == i
            if m.sum() >= 3:
                add("same_outcome_next_month", s, (y[a[m]] == y[b[m]]).mean(),
                    (yrep[:, a[m]] == yrep[:, b[m]]).mean(axis=1), m.sum())
    pm_ = p.mean(axis=0)
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        rows.append({"fit_id": bundle["fit_id"], "model": bundle["model"], "statistic": f"fitted_probability_q{int(q * 100):02d}",
                     "group": "all", "n": len(y), "observed": float(np.quantile(pm_, q)), "replicated_mean": np.nan,
                     "replicated_p05": np.nan, "replicated_p95": np.nan, "ppc_p_value": np.nan,
                     "observed_outside_90pct_band": False})
    return pd.DataFrame(rows), pm_
