"""Imbalance vs component diagnostics (registry component_comparison, models M0-M4).

An imbalance S = A - B (first leg minus second leg, the exact legs stored in
cross_subsector_signals.csv for the same variant). If the target is (built from) B,
S may correlate with the future target only because it contains B. On one common
sample (S, A, B, Y(t), Y(t+k) all valid and known at t):

    correlations  S, A, B (and -B) with Y(t + k)
    M0  Y(t+k) ~ Y(t)                  M1  M0 + A(t)          M2  M0 + B(t)
    M3  M0 + A(t) + B(t)  (descriptive for quarterly: exceeds the regressor cap)
    M4  M0 + S(t)

A, B and S are never in one model (perfect collinearity). The imbalance is judged to
add information only if M4's adjusted R^2 exceeds both M1 and M2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from temporal_modelling import alignment as A
from temporal_modelling import config as cfg
from temporal_modelling import correlation as C
from temporal_modelling import regression as R


def own_leg(rel: dict, first_term: str, second_term: str) -> str:
    """Which leg belongs to the target subsector ('first', 'second' or '')."""
    t = rel["target_subsector"]
    if isinstance(second_term, str) and second_term.split(".")[0] == t:
        return "second"
    if isinstance(first_term, str) and first_term.split(".")[0] == t:
        return "first"
    return ""


def analyse(rel: dict, source: pd.DataFrame, target: pd.DataFrame, method: str, lags: list[int]) -> list[dict]:
    rows = []
    if "component_comparison" not in rel or source.empty or "comp_a" not in source:
        return rows
    freq = cfg.EFFECTIVE_FREQ[rel["frequency_alignment"]]
    unit = cfg.ALIGNMENT[rel["frequency_alignment"]][2]
    ft = source["first_term_name"].dropna().iloc[0] if source["first_term_name"].notna().any() else ""
    st = source["second_term_name"].dropna().iloc[0] if source["second_term_name"].notna().any() else ""
    leg = own_leg(rel, ft, st)
    for k in lags:
        if k < 1:
            continue
        p, _ = A.make_pairs(source, target, k, unit, {"y_own": A.with_offset(target, 0)})
        p = p.dropna(subset=["source_value", "comp_a", "comp_b", "y_own", "target_value"])
        row = {"relationship_id": rel["id"], "method": method, "variant": rel["source_variant"], "lag": k,
               "lag_role": "predetermined" if k == rel["economic_prior_lag"] else "exploratory",
               "mechanical_level": rel["mechanical_dependence"]["level"], "first_component": ft,
               "second_component": st, "target_own_leg": leg, "n_common": len(p)}
        if len(p) < cfg.MIN_PAIRS[freq]:
            row["skip_reason"] = f"insufficient_observations (n={len(p)} < {cfg.MIN_PAIRS[freq]})"
            rows.append(row)
            continue
        y = p["target_value"]
        for name, col in (("imbalance", "source_value"), ("first", "comp_a"), ("second", "comp_b")):
            row[f"pearson_{name}"] = C.pearson(p[col], y)
            row[f"spearman_{name}"] = C.spearman(p[col], y)
        row["pearson_target_own_lag"] = C.pearson(p["y_own"], y)
        models = {"M0": ["y_own"], "M1": ["y_own", "comp_a"], "M2": ["y_own", "comp_b"],
                  "M3": ["y_own", "comp_a", "comp_b"], "M4": ["y_own", "source_value"]}
        for m, cols in models.items():
            res = R.fit(y, p[cols], k, freq)
            row[f"{m}_adj_r2"] = res.get("adj_r2", np.nan)
            row[f"{m}_r2"] = res.get("r2", np.nan)
            last = cols[-1]
            if m in ("M1", "M2", "M4"):
                row[f"{m}_coef"] = res.get(f"coef_{last}", np.nan)
                row[f"{m}_p"] = res.get(f"p_{last}", np.nan)
            if m == "M3":
                row["M3_inference"] = res.get("inference", "")
        best_comp = np.nanmax([row["M1_adj_r2"], row["M2_adj_r2"]])
        row["imbalance_beats_components"] = bool(row["M4_adj_r2"] > best_comp) if np.isfinite(best_comp) else None
        row["imbalance_beats_baseline"] = bool(row["M4_adj_r2"] > row["M0_adj_r2"])
        row["M4_minus_best_component_adj_r2"] = row["M4_adj_r2"] - best_comp
        row["M3_minus_M4_adj_r2"] = row["M3_adj_r2"] - row["M4_adj_r2"]
        if leg:
            own = "second" if leg == "second" else "first"
            sgn = -1 if own == "second" else 1           # contribution of the own leg to S = A - B
            row["own_leg_signed_pearson"] = sgn * row[f"pearson_{own}"]
            row["own_leg_explains_imbalance"] = bool(abs(row["own_leg_signed_pearson"]) >= abs(row["pearson_imbalance"])
                                                     and np.sign(row["own_leg_signed_pearson"]) == np.sign(row["pearson_imbalance"]))
        row["assessment"] = assess(row)
        rows.append(row)
    return rows


def assess(row: dict) -> str:
    if row.get("imbalance_beats_components") is None:
        return "not_assessed"
    if row.get("own_leg_explains_imbalance"):
        return "likely_mechanical: the target's own leg alone matches or exceeds the imbalance correlation"
    if not row["imbalance_beats_components"]:
        return "no_incremental_information: a single component fits as well as the imbalance"
    if not row["imbalance_beats_baseline"]:
        return "no_gain_over_own_lag_baseline"
    return "imbalance_adds_information_beyond_components (descriptive, small sample)"
