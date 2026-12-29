"""Lead-lag correlation profile rho(k) = Corr(X(t), Y(t + k)).

Positive k: X is observed before Y. Reverse direction (core relationships only):
rho_rev(k) = Corr(Y(t), X(t + k)), reported with negative lag labels (-k) so that
"negative lag = Y leads X". The registry's economic_prior_lag is the primary
(confirmatory) result; every other lag is exploratory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from temporal_modelling import alignment as A
from temporal_modelling import config as cfg
from temporal_modelling import correlation as C


def lag_grid(rel: dict) -> list[int]:
    return list(rel["candidate_lags"]) + list(rel.get("extended_capacity_lags") or [])


def pair_summary(pairs: pd.DataFrame) -> dict:
    if pairs.empty:
        return {"n_distinct_source": 0, "n_distinct_target": 0, "sample_start": pd.NaT, "sample_end": pd.NaT,
                "precedence_mean_share": np.nan, "precedence_min_share": np.nan,
                "share_pairs_precedence_ok": np.nan}
    ps = pairs["precedence_share"]
    return {"n_distinct_source": int(pairs["source_ref_date"].nunique()),
            "n_distinct_target": int(pairs["target_ref_date"].nunique()),
            "sample_start": pairs["source_ref_date"].min(), "sample_end": pairs["target_ref_date"].max(),
            "precedence_mean_share": float(ps.mean()) if ps.notna().any() else np.nan,
            "precedence_min_share": float(ps.min()) if ps.notna().any() else np.nan,
            "share_pairs_precedence_ok": float((ps >= cfg.PRECEDENCE_THRESHOLD).mean()) if ps.notna().any()
            else np.nan}


def profile(rel: dict, source: pd.DataFrame, target: pd.DataFrame, method: str, variant: str,
            direction: str = "forward", bootstrap: bool = True) -> tuple[list[dict], dict[int, pd.DataFrame]]:
    """Statistics for every lag in the registry grid. Returns (rows, {lag: pairs})."""
    align = rel["frequency_alignment"]
    unit = cfg.ALIGNMENT[align][2]
    freq = cfg.EFFECTIVE_FREQ[align]
    if direction == "reverse":
        # Y(t) -> X(t + k): swap roles; QM/MQ reverse is computed on the converted frequencies
        source, target = target, source
    extended = set(rel.get("extended_capacity_lags") or [])
    rows, pairs_by_lag = [], {}
    for k in lag_grid(rel):
        if direction == "reverse" and k == 0:
            continue                       # identical to the forward contemporaneous correlation
        pairs, miss = A.make_pairs(source, target, k, unit)
        n = len(pairs)
        lag_label = k if direction == "forward" else -k
        row = {"relationship_id": rel["id"], "method": method, "variant": variant, "direction": direction,
               "lag": lag_label, "lag_units": rel["lag_units"], "alignment": align,
               "lag_role": ("predetermined" if k == rel["economic_prior_lag"] else
                            ("extended_capacity" if k in extended else "exploratory")),
               "expected_direction": rel["expected_direction"]}
        row.update(pair_summary(pairs))
        row.update({f"missing_{key}": v for key, v in miss.items()})
        eligible = n >= cfg.MIN_PAIRS[freq]
        if k in extended and n < cfg.EXTENDED_MIN_PAIRS:
            eligible = False
        row["eligible"] = eligible
        if eligible:
            row.update(C.correlation_block(pairs["source_value"], pairs["target_value"], freq,
                                           C.seed_for(rel["id"], method, variant, direction, k), bootstrap))
            row["observed_direction"] = C.sign_of(row["pearson"])
            dm = C.direction_match(rel["expected_direction"], row["pearson"])
            row["direction_match"] = dm
            row["direction_match_spearman"] = C.direction_match(rel["expected_direction"], row["spearman"])
            row["predictive_interpretation"] = ("contemporaneous association only" if k == 0
                                                else ("lead of source over target" if direction == "forward"
                                                      else "lead of target over source (reverse check)"))
        else:
            row["n_pairs"] = n
            row["skip_reason"] = f"insufficient_observations (n={n} < {cfg.MIN_PAIRS[freq]})"
        rows.append(row)
        pairs_by_lag[lag_label] = pairs
    return rows, pairs_by_lag


def strongest(rows: list[dict]) -> dict:
    """Descriptive only: lag with the largest |Pearson| among eligible lags (never re-specifies)."""
    el = [r for r in rows if r.get("eligible") and np.isfinite(r.get("pearson", np.nan))]
    if not el:
        return {"strongest_lag": np.nan, "strongest_lag_pearson": np.nan, "strongest_lag_n": np.nan}
    b = max(el, key=lambda r: abs(r["pearson"]))
    return {"strongest_lag": b["lag"], "strongest_lag_pearson": b["pearson"], "strongest_lag_n": b["n_pairs"]}


def common_sample(rel: dict, pairs_by_lag: dict[int, pd.DataFrame], method: str, variant: str) -> list[dict]:
    """Correlations across the candidate lags on the source dates valid at every lag (no extended lag)."""
    lags = list(rel["candidate_lags"])
    freq = cfg.EFFECTIVE_FREQ[rel["frequency_alignment"]]
    sets = [set(pairs_by_lag[k]["source_ref_date"]) for k in lags if k in pairs_by_lag]
    common = set.intersection(*sets) if sets else set()
    rows = []
    for k in lags:
        p = pairs_by_lag.get(k, pd.DataFrame())
        p = p[p["source_ref_date"].isin(common)] if not p.empty else p
        n = len(p)
        r = {"relationship_id": rel["id"], "method": method, "variant": variant, "lag": k,
             "n_common": n, "common_start": min(common) if common else pd.NaT,
             "common_end": max(common) if common else pd.NaT}
        if n >= cfg.MIN_PAIRS[freq]:
            r["pearson_common"] = C.pearson(p["source_value"], p["target_value"])
            r["spearman_common"] = C.spearman(p["source_value"], p["target_value"])
        else:
            r["skip_reason"] = "insufficient_common_sample"
        rows.append(r)
    return rows
