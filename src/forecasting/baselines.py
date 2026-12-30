"""Baselines that need no MCMC: the naive 0.5 forecast and the Beta-Bernoulli model.

Beta-Bernoulli, per subsector: p_s ~ Beta(a, b); with k_s outperforming months out of
n_s training rows the posterior is Beta(a + k_s, b + n_s - k_s) and the posterior
predictive probability is (a + k_s) / (a + b + n_s). The conjugate update treats the
n_s monthly labels as independent; overlapping three-month windows make them
dependent, so the credible intervals are narrower than the data justify.
"""
from __future__ import annotations

import pandas as pd
from scipy import stats

from forecasting import config as cfg
from forecasting import model_config as mc

PRED_COLS = ["model", "subsector", "month_end", "probability_mean", "probability_median", "probability_p05",
             "probability_p95", "interval_width"]


def beta_bernoulli_fit(train: pd.DataFrame, a: float | None = None, b: float | None = None,
                       subsectors: list[str] = cfg.SUBSECTORS, ci: float = mc.CI) -> pd.DataFrame:
    """Posterior per subsector from the training labels (column ``outperformance_target``)."""
    a = float(mc.BASELINES["beta_bernoulli_prior"]["a"] if a is None else a)
    b = float(mc.BASELINES["beta_bernoulli_prior"]["b"] if b is None else b)
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2
    rows = []
    for s in subsectors:
        y = train.loc[train["subsector"] == s, "outperformance_target"].astype(int)
        n, k = int(len(y)), int(y.sum())
        pa, pb = a + k, b + n - k
        d = stats.beta(pa, pb)
        rows.append({"subsector": s, "prior_a": a, "prior_b": b, "n": n, "k": k, "posterior_a": pa, "posterior_b": pb,
                     "posterior_mean": pa / (pa + pb), "posterior_median": float(d.median()),
                     "ci_low": float(d.ppf(lo)), "ci_high": float(d.ppf(hi)), "ci_level": ci,
                     "posterior_predictive_probability": (a + k) / (a + b + n)})
    return pd.DataFrame(rows)


def beta_bernoulli_predict(post: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Constant per-subsector forecasts for ``rows`` (subsector, month_end)."""
    p = post.set_index("subsector")
    out = rows[["subsector", "month_end"]].copy()
    out["model"] = "beta_bernoulli"
    out["probability_mean"] = out["subsector"].map(p["posterior_mean"]).to_numpy()
    out["probability_median"] = out["subsector"].map(p["posterior_median"]).to_numpy()
    out["probability_p05"] = out["subsector"].map(p["ci_low"]).to_numpy()
    out["probability_p95"] = out["subsector"].map(p["ci_high"]).to_numpy()
    out["interval_width"] = out["probability_p95"] - out["probability_p05"]
    return out[PRED_COLS].reset_index(drop=True)


def naive_predict(rows: pd.DataFrame, p: float | None = None) -> pd.DataFrame:
    p = float(mc.BASELINES["naive_probability"] if p is None else p)
    out = rows[["subsector", "month_end"]].copy()
    out["model"] = "naive"
    for c in ("probability_mean", "probability_median", "probability_p05", "probability_p95"):
        out[c] = p
    out["interval_width"] = 0.0
    return out[PRED_COLS].reset_index(drop=True)


def baseline_predictions(train: pd.DataFrame, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(predictions for ``rows`` from both baselines, Beta-Bernoulli posterior table)."""
    post = beta_bernoulli_fit(train)
    return pd.concat([naive_predict(rows), beta_bernoulli_predict(post, rows)], ignore_index=True), post
