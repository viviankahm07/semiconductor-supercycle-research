"""Incremental predictive information: own-lag baseline vs augmented models.

Registry (methods.distributed_lag), horizon k in the relationship's lag units:

    explanatory   Y(t)     = a + b0 X(t)                         (k = 0; association)
    baseline      Y(t + k) = a + phi Y(t)
    augmented     Y(t + k) = a + phi Y(t) + b X(t)
    distributed   Y(t + k) = a + phi Y(t) + b0 X(t) + b1 X(t - 1)
    control       augmented + one registry control C(t), one at a time

Baseline and augmented share one matched sample. Every regressor must be an
analysis-period observation known at the origin t (information date <= t). For a
prior lag of 0 the "nowcast" form Y(t) = a + phi Y(t - 1) + b X(t) is reported and
labelled non-predictive. Chronological evaluation: expanding window inside 2015-2021,
training only on pairs whose target was known at the forecast origin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from temporal_modelling import alignment as A
from temporal_modelling import config as cfg
from temporal_modelling import regression as R

BASE_COLS = ["relationship_id", "method", "variant", "lag", "model", "predictive"]


def _design(rel: dict, source: pd.DataFrame, target: pd.DataFrame, k: int,
            extras: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    align = rel["frequency_alignment"]
    s_freq, t_freq, unit = cfg.ALIGNMENT[align]
    own_off = 0 if k > 0 else -cfg.FREQ_UNIT_MONTHS[t_freq]
    ex = {"y_own": A.with_offset(target, own_off),
          "x_lag1": A.with_offset(source, -cfg.FREQ_UNIT_MONTHS[s_freq])}
    ex.update(extras or {})
    pairs, _ = A.make_pairs(source, target, k, unit, ex)
    return pairs


def _check_origin(p: pd.DataFrame, cols: list[str]) -> bool:
    """Every regressor known at the origin (look-ahead guard)."""
    for c in cols:
        if c == "source_value":
            if (p["source_info_date"] > p["source_ref_date"]).any():
                return False
        elif f"{c}_info_date" in p:
            if (p[f"{c}_info_date"] > p["source_ref_date"]).any():
                return False
    return True


def _row(rel, method, variant, k, model, predictive, res: dict, src_col: str | None) -> dict:
    row = {"relationship_id": rel["id"], "method": method, "variant": variant, "lag": k, "model": model,
           "predictive": predictive}
    for key, v in res.items():
        row[key.replace(f"_{src_col}", "_source") if src_col else key] = v
    if src_col and f"coef_{src_col}" in res:
        row["source_direction"] = "positive" if res[f"coef_{src_col}"] > 0 else "negative"
    return row


def regressions(rel: dict, source: pd.DataFrame, target: pd.DataFrame, method: str, variant: str,
                lags: list[int], controls: dict[str, pd.DataFrame]) -> list[dict]:
    freq = cfg.EFFECTIVE_FREQ[rel["frequency_alignment"]]
    rows = []
    for k in lags:
        pairs = _design(rel, source, target, k, controls)
        predictive = k > 0
        if k == 0:
            # explanatory association on its own sample
            p0 = pairs.dropna(subset=["source_value", "target_value"])
            res = R.fit(p0["target_value"], p0[["source_value"]], 0, freq)
            rows.append(_row(rel, method, variant, k, "explanatory", False, res, "source_value"))
        if k == 0 and rel["economic_prior_lag"] != 0:
            continue                       # nowcast form only for contemporaneous relationships
        base = pairs.dropna(subset=["source_value", "target_value", "y_own"])
        if not _check_origin(base, ["source_value", "y_own"]):
            raise AssertionError(f"{rel['id']}: regressor not known at origin (look-ahead)")
        res_b = R.fit(base["target_value"], base[["y_own"]], k, freq)
        res_a = R.fit(base["target_value"], base[["y_own", "source_value"]], k, freq)
        label = "" if predictive else "_nowcast"
        rows.append(_row(rel, method, variant, k, "baseline" + label, predictive, res_b, None))
        ra = _row(rel, method, variant, k, "augmented" + label, predictive, res_a, "source_value")
        if "adj_r2" in res_a and "adj_r2" in res_b:
            ra["baseline_r2"], ra["baseline_adj_r2"] = res_b["r2"], res_b["adj_r2"]
            ra["incremental_r2"] = res_a["r2"] - res_b["r2"]
            ra["incremental_adj_r2"] = res_a["adj_r2"] - res_b["adj_r2"]
        rows.append(ra)
        # distributed lag (descriptive for quarterly: exceeds the regressor cap)
        d = base.dropna(subset=["x_lag1"])
        if _check_origin(d, ["x_lag1"]):
            res_d = R.fit(d["target_value"], d[["y_own", "source_value", "x_lag1"]], k, freq)
            rows.append(_row(rel, method, variant, k, "distributed" + label, predictive, res_d, "source_value"))
        for name in controls:
            c = base.dropna(subset=[name])
            if not _check_origin(c, [name]):
                raise AssertionError(f"{rel['id']}: control {name} not known at origin")
            res_c = R.fit(c["target_value"], c[["y_own", "source_value", name]], k, freq)
            r = _row(rel, method, variant, k, f"control:{name}" + label, predictive, res_c, "source_value")
            r["control"] = name
            rows.append(r)
    return rows


def chronological(rel: dict, source: pd.DataFrame, target: pd.DataFrame, method: str, variant: str,
                  k: int) -> tuple[dict, pd.DataFrame]:
    """Expanding-window one-step-ahead comparison of baseline vs augmented at lag k (k >= 1)."""
    freq = cfg.EFFECTIVE_FREQ[rel["frequency_alignment"]]
    out = {"relationship_id": rel["id"], "method": method, "variant": variant, "lag": k}
    if k <= 0:
        out["skip_reason"] = "prior lag 0: no forecast horizon (contemporaneous relationship)"
        return out, pd.DataFrame()
    p = _design(rel, source, target, k).dropna(subset=["source_value", "target_value", "y_own"])
    p = p.sort_values("source_ref_date").reset_index(drop=True)
    fc = []
    for i, row in p.iterrows():
        origin = row["source_ref_date"]
        train = p[(p["target_ref_date"] <= origin) & (p["target_info_date"] <= origin)]
        if len(train) < cfg.MIN_TRAIN[freq]:
            continue
        yb = R.predict(train["target_value"], train[["y_own"]], row[["y_own"]].to_frame().T)
        ya = R.predict(train["target_value"], train[["y_own", "source_value"]],
                       row[["y_own", "source_value"]].to_frame().T)
        fc.append({"relationship_id": rel["id"], "method": method, "variant": variant, "lag": k,
                   "origin": origin, "target_ref_date": row["target_ref_date"], "n_train": len(train),
                   "actual": row["target_value"], "forecast_baseline": yb, "forecast_augmented": ya})
    fc = pd.DataFrame(fc)
    out["n_pairs_available"] = len(p)
    out["n_forecasts"] = len(fc)
    if fc.empty:
        out["skip_reason"] = f"fewer than {cfg.MIN_TRAIN[freq]} training pairs known before any origin"
        return out, fc
    eb = fc["actual"] - fc["forecast_baseline"]
    ea = fc["actual"] - fc["forecast_augmented"]
    out.update({"first_origin": fc["origin"].min(), "last_origin": fc["origin"].max(),
                "mae_baseline": float(eb.abs().mean()), "mae_augmented": float(ea.abs().mean()),
                "rmse_baseline": float(np.sqrt((eb ** 2).mean())), "rmse_augmented": float(np.sqrt((ea ** 2).mean())),
                "share_augmented_better": float((ea.abs() < eb.abs()).mean())})
    out["mae_improvement"] = out["mae_baseline"] - out["mae_augmented"]
    out["rmse_improvement"] = out["rmse_baseline"] - out["rmse_augmented"]
    out["indicative_only"] = out["n_forecasts"] < cfg.WALK_FORWARD_MIN_FORECASTS
    return out, fc
