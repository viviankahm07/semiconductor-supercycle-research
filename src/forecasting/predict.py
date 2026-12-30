"""Posterior predictive probabilities and (separately) matching to realised outcomes.

For draw m:  p^(m)_{s,t} = sigmoid(alpha_s^(m) + beta^(m)' X_{s,t});  the forecast is the
mean over all draws (never the sigmoid of mean coefficients). The 5th-95th percentile
band is a credible interval for the estimated probability under the working likelihood;
it is not a prediction interval for future returns.

Prediction generation (:func:`predict_rows`, :func:`predict_master`) never reads a
label. Realised outcomes are attached afterwards by :func:`match_outcomes`, which keeps
unresolved forecasts in a separate table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from forecasting import bayesian_logistic as BL
from forecasting import dataset as D
from forecasting import features as F
from forecasting import model_config as mc

IN_SAMPLE, VALIDATION, TESTING = "in_sample_fitted", "chronological_validation", "out_of_sample_testing"
OUTCOME_COLS = ["forward_return_start_date", "forward_return_end_date", "label_available_date",
                "forward_subsector_return_3m", "forward_benchmark_return_3m", "forward_relative_return_3m",
                "outperformance_target", "label_eligible", "missing_label_reason"]


def linear_predictor(alpha: np.ndarray, beta: np.ndarray, X: np.ndarray, sub_idx: np.ndarray) -> np.ndarray:
    """(m, n) log-odds for m draws and n observations."""
    return alpha[:, sub_idx] + beta @ X.T


def probability_draws(alpha: np.ndarray, beta: np.ndarray, X: np.ndarray, sub_idx: np.ndarray) -> np.ndarray:
    return expit(linear_predictor(alpha, beta, X, sub_idx))


def summarize(p: np.ndarray) -> pd.DataFrame:
    """Per-observation summary over draws (rows of ``p`` are draws)."""
    lo, hi = np.quantile(p, [mc.Q_LO, mc.Q_HI], axis=0)
    return pd.DataFrame({"probability_mean": p.mean(axis=0), "probability_median": np.median(p, axis=0),
                         "probability_p05": lo, "probability_p95": hi, "interval_width": hi - lo})


def predict_rows(bundle: dict, idata, scaler, rows: pd.DataFrame, prediction_type: str,
                 in_sample: bool = False) -> pd.DataFrame:
    """Probabilities for complete-case ``rows`` (dataset layout: design values + audit columns).

    Outside the in-sample case the scaler's look-ahead guard is applied with the
    earliest forecast origin in ``rows``.
    """
    cols = ["forecast_date", "subsector", "month_end", "model", "fit_id", "prediction_type", "probability_mean",
            "probability_median", "probability_p05", "probability_p95", "interval_width", "features_complete"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    origin = None if in_sample else pd.to_datetime(rows["month_end"]).min()
    design = BL.build_design(rows, bundle["features"], scaler, bundle["subsectors"], origin=origin, with_labels=False)
    alpha, beta = BL.posterior_arrays(idata)
    out = pd.concat([design.obs.reset_index(drop=True),
                     summarize(probability_draws(alpha, beta, design.X, design.sub_idx))], axis=1)
    out["forecast_date"] = out["month_end"]
    out["model"], out["fit_id"], out["prediction_type"] = bundle["model"], bundle["fit_id"], prediction_type
    out["features_complete"] = True
    return out[cols]


def feature_complete_rows(master: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a master table into (model-ready rows, ineligible rows with reasons).

    Eligibility for *prediction* depends on features only (every applicable feature
    observed); it never depends on whether the label exists.
    """
    miss = pd.DataFrame({f: master[f"{f}__status"].eq(F.MISSING) for f in features})
    ok = ~miss.any(axis=1)
    ready = D.model_dataset(master, features, ok) if ok.any() else pd.DataFrame()
    bad = master.loc[~ok, ["subsector", "month_end"]].copy()
    bad["missing_features"] = [",".join(f for f in features if miss.at[i, f]) for i in bad.index]
    return ready, bad.reset_index(drop=True)


def predict_master(bundle: dict, idata, scaler, master: pd.DataFrame, prediction_type: str = TESTING):
    """(forecasts, forecasts not possible) for every row of a master table. Reads no label."""
    feats = bundle["features"]
    safe = master.drop(columns=[c for c in ("outperformance_target", "forward_relative_return_3m",
                                            "forward_subsector_return_3m", "forward_benchmark_return_3m")
                                if c in master], errors="ignore")
    for c in D.TARGET_KEEP:                                           # model_dataset expects the columns to exist
        if c not in safe:
            safe[c] = np.nan
    ready, bad = feature_complete_rows(safe, feats)
    pred = predict_rows(bundle, idata, scaler, ready, prediction_type)
    bad["model"], bad["fit_id"], bad["prediction_type"] = bundle["model"], bundle["fit_id"], prediction_type
    bad["features_complete"] = False
    return pred, bad


def match_outcomes(pred: pd.DataFrame, targets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach realised outcomes. Returns (resolved, unresolved); only fully realised,
    label-eligible windows are resolved. Forecast columns are never modified."""
    t = targets[["subsector", "month_end"] + [c for c in OUTCOME_COLS if c in targets]]
    j = pred.merge(t, on=["subsector", "month_end"], how="left", validate="many_to_one")
    ok = j["label_eligible"].eq(True)
    resolved = j[ok].reset_index(drop=True)
    unresolved = j[~ok].drop(columns=[c for c in ("outperformance_target", "forward_relative_return_3m",
                                                  "forward_subsector_return_3m", "forward_benchmark_return_3m")
                                      if c in j]).reset_index(drop=True)
    return resolved, unresolved
