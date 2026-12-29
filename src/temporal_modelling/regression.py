"""Small OLS models with Newey-West (HAC) inference and residual diagnostics.

Registry: HAC bandwidth max(k - 1, floor(4 (n/100)^(2/9))), small-sample correction,
t reference distribution with n - p degrees of freedom. Quarterly models with more
regressors than the registry cap (2) are estimated descriptively only: coefficients
and fit are reported, inference is withheld.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson

from temporal_modelling import config as cfg
from temporal_modelling.correlation import autocorr


def fit(y, X: pd.DataFrame, k: int, freq: str, inference: bool = True) -> dict:
    """OLS of y on [1, X]. Returns coefficients, HAC errors and diagnostics, or a skip reason."""
    y = np.asarray(y, float)
    n, p = len(y), X.shape[1] + 1
    out: dict = {"n_obs": n, "n_regressors": X.shape[1]}
    if n < cfg.MIN_REG[freq]:
        out["skip_reason"] = f"insufficient_observations (n={n} < {cfg.MIN_REG[freq]})"
        return out
    if n - p < 3:
        out["skip_reason"] = "too_few_degrees_of_freedom"
        return out
    Xc = sm.add_constant(X.astype(float), has_constant="add")
    if np.linalg.matrix_rank(Xc.to_numpy()) < p:
        out["skip_reason"] = "collinear_regressors"
        return out
    bw = cfg.hac_bandwidth(n, max(k, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ols = sm.OLS(y, Xc).fit()
        hac = sm.OLS(y, Xc).fit(cov_type="HAC", cov_kwds={"maxlags": bw, "use_correction": True}, use_t=True)
    out.update({"r2": float(ols.rsquared), "adj_r2": float(ols.rsquared_adj), "hac_bandwidth": bw,
                "resid_sd": float(np.sqrt(ols.mse_resid))})
    over_cap = freq == "Q" and X.shape[1] > cfg.MAX_REGRESSORS_Q
    out["inference"] = "withheld_exceeds_quarterly_regressor_cap" if over_cap or not inference else (
        "hac_indicative_small_sample" if n < cfg.SMALL_SAMPLE_INFERENCE_N else "hac")
    ci = hac.conf_int(alpha=1 - cfg.CI_LEVEL)
    for name in Xc.columns:
        out[f"coef_{name}"] = float(ols.params[name])
        if out["inference"].startswith("hac"):
            out[f"se_{name}"] = float(hac.bse[name])
            out[f"p_{name}"] = float(hac.pvalues[name])
            out[f"ci_lo_{name}"] = float(ci.loc[name, 0])
            out[f"ci_hi_{name}"] = float(ci.loc[name, 1])
    r = ols.resid
    out["durbin_watson"] = float(durbin_watson(r))
    out["resid_ac1"] = autocorr(r, 1)
    lb_lag = max(1, min(4, n // 4))
    try:
        out["ljung_box_p"] = float(acorr_ljungbox(r, lags=[lb_lag], return_df=True)["lb_pvalue"].iloc[0])
    except Exception:  # noqa: BLE001 - diagnostic only
        out["ljung_box_p"] = np.nan
    out["ljung_box_lag"] = lb_lag
    return out


def predict(train_y, train_X: pd.DataFrame, new_X: pd.DataFrame) -> float:
    Xc = sm.add_constant(train_X.astype(float), has_constant="add")
    beta, *_ = np.linalg.lstsq(Xc.to_numpy(), np.asarray(train_y, float), rcond=None)
    xn = np.concatenate([[1.0], new_X.astype(float).to_numpy().ravel()])
    return float(xn @ beta)
