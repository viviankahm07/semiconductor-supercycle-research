"""Prior predictive checks.

Draws (alpha, beta, y) from the priors of the PyMC model itself, so the check always
describes the model that is estimated. The summary asks whether the neutral priors
imply plausible outperformance probabilities for the actual design matrix: where the
probabilities concentrate, how often they are near 0 or 1, and how this varies by
subsector and model. It is a screening description only; priors are never tuned to
return-prediction performance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting import bayesian_logistic as BL
from forecasting import model_config as mc
from forecasting import predict as PR


def sample_prior(design: BL.Design, priors: mc.Priors = mc.PRIORS, draws: int | None = None, seed: int = mc.SEED):
    """dict with alpha (m, S), beta (m, k), p (m, n) and y (m, n) prior draws."""
    import pymc as pm

    draws = int(draws or mc.PRIOR_PREDICTIVE["draws"])
    d = design if design.y is not None else BL.Design(design.X, design.sub_idx, np.zeros(design.n, dtype=int),
                                                      design.applicable, design.features, design.subsectors, design.obs)
    with BL.build_model(d, priors):
        idata = pm.sample_prior_predictive(draws=draws, random_seed=int(seed))
    alpha, beta = BL.posterior_arrays(idata, "prior")
    y = idata.prior_predictive["y"].stack(sample=("chain", "draw")).transpose("sample", "obs_id").to_numpy()
    return {"alpha": alpha, "beta": beta, "p": PR.probability_draws(alpha, beta, design.X, design.sub_idx),
            "y": y.astype(int)}


def summarize_prior(fit_id: str, model: str, design: BL.Design, prior: dict,
                    priors: mc.Priors = mc.PRIORS) -> pd.DataFrame:
    """One row per group (all + each subsector) describing the prior-implied probabilities."""
    lo, hi = float(mc.PRIOR_PREDICTIVE["extreme_low"]), float(mc.PRIOR_PREDICTIVE["extreme_high"])
    lim = float(mc.PRIOR_PREDICTIVE["flag_if_extreme_share_above"])
    rows = []
    groups = [("all", np.ones(design.n, dtype=bool))] + \
             [(s, design.sub_idx == i) for i, s in enumerate(design.subsectors)]
    for name, mask in groups:
        if not mask.any():
            continue
        p, y = prior["p"][:, mask], prior["y"][:, mask]
        freq = y.mean(axis=1)                                         # implied outperformance frequency per draw
        q = np.quantile(p, [0.05, 0.25, 0.5, 0.75, 0.95])
        ext = float(((p < lo) | (p > hi)).mean())
        rows.append({"fit_id": fit_id, "model": model, "group": name, "n_observations": int(mask.sum()),
                     "n_prior_draws": int(p.shape[0]), "n_features": len(design.features),
                     "probability_mean": float(p.mean()), "probability_sd": float(p.std()),
                     "probability_p05": q[0], "probability_p25": q[1], "probability_median": q[2],
                     "probability_p75": q[3], "probability_p95": q[4],
                     f"share_below_{lo:g}": float((p < lo).mean()), f"share_above_{hi:g}": float((p > hi).mean()),
                     "share_extreme": ext, "linear_predictor_prior_sd": float(np.sqrt(
                         priors.intercept_sd ** 2 + priors.coefficient_sd ** 2 *
                         (design.X[mask] ** 2).sum(axis=1).mean())),
                     "implied_frequency_mean": float(freq.mean()), "implied_frequency_p05": float(np.quantile(freq, 0.05)),
                     "implied_frequency_p95": float(np.quantile(freq, 0.95)),
                     "flag_extreme_prior": bool(ext > lim)})
    return pd.DataFrame(rows)
