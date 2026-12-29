"""Prior-lag robustness checks (registry: frequency_alignment, inputs, methods.inference).

All checks use the primary (equal-weighted) method and the predetermined lag unless
stated, and analysis-period pairs only:

    precedence_share       drop pairs whose precedence share < 0.5 (registry sensitivity)
    mq_quarter_end_month   MQ only: quarter-end month value instead of the quarter mean
    alternate_variant      cross-subsector sources: other retained variants
    section2_raw_aggregate within-subsector sides replaced by the Section 2 raw aggregates
    fiscal_period_alignment quarterly sides by the calendar quarter of each fiscal period end
    leave_one_year_out     drop pairs whose target falls in one calendar year
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from temporal_modelling import alignment as A
from temporal_modelling import config as cfg
from temporal_modelling import correlation as C


def _stat_row(rel, sensitivity, setting, method, variant, pairs, base, note="") -> dict:
    freq = cfg.EFFECTIVE_FREQ[rel["frequency_alignment"]]
    r = {"relationship_id": rel["id"], "sensitivity": sensitivity, "setting": setting, "method": method,
         "variant": variant, "lag": rel["economic_prior_lag"], "n_pairs": len(pairs), "pearson_primary": base,
         "note": note}
    if len(pairs) >= cfg.MIN_PAIRS[freq]:
        r["pearson"] = C.pearson(pairs["source_value"], pairs["target_value"])
        r["spearman"] = C.spearman(pairs["source_value"], pairs["target_value"])
        r["sample_start"], r["sample_end"] = pairs["source_ref_date"].min(), pairs["target_ref_date"].max()
    else:
        r["note"] = (note + "; " if note else "") + "insufficient_observations"
    return r


def finalize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ("pearson", "spearman", "pearson_primary"):
        if c not in df:
            df[c] = np.nan
    df["delta_pearson"] = df["pearson"] - df["pearson_primary"]
    df["sign_flip"] = np.where(df["pearson"].notna() & df["pearson_primary"].notna(),
                               np.sign(df["pearson"]) != np.sign(df["pearson_primary"]), None)
    return df


def run(data: dict, rel: dict, primary_pairs: pd.DataFrame, base_pearson: float) -> list[dict]:
    method = cfg.PRIMARY_METHOD
    k = rel["economic_prior_lag"]
    unit = cfg.ALIGNMENT[rel["frequency_alignment"]][2]
    var = rel["source_variant"]
    rows = []
    # precedence share
    if k > 0:
        p = primary_pairs[primary_pairs["precedence_share"] >= cfg.PRECEDENCE_THRESHOLD]
        rows.append(_stat_row(rel, "precedence_share", f">= {cfg.PRECEDENCE_THRESHOLD}", method, var, p,
                              base_pearson, f"{len(primary_pairs) - len(p)} pairs dropped"))
    tgt = A.side_frame(data, rel, "target", method)
    src = A.side_frame(data, rel, "source", method)
    # MQ quarter-end month
    if rel["frequency_alignment"] == "MQ":
        s2 = A.side_frame(data, rel, "source", method, mode="mq_quarter_end_month")
        p, _ = A.make_pairs(s2, tgt, k, unit)
        rows.append(_stat_row(rel, "mq_quarter_end_month", "source = quarter-end month value", method, var, p,
                              base_pearson))
    # alternate variants
    for alt in rel["source"].get("alternate_variants", []) or []:
        s2 = A.side_frame(data, rel, "source", method, variant=alt)
        p, _ = A.make_pairs(s2, tgt, k, unit)
        rows.append(_stat_row(rel, "alternate_variant", alt["panel_column"], method, alt["variant"], p,
                              base_pearson))
    # raw Section 2 aggregates and fiscal-period alignment
    for mode in ("section2_raw_aggregate", "fiscal_period_alignment"):
        changed = [r for r in ("source", "target") if rel[r]["level"] == "within_subsector"
                   and (mode == "section2_raw_aggregate"
                        or data["native_frequency"].get(rel[r]["signal"]) == "quarterly")]
        if not changed:
            continue
        s2 = A.side_frame(data, rel, "source", method, mode=mode) if "source" in changed else src
        t2 = A.side_frame(data, rel, "target", method, mode=mode) if "target" in changed else tgt
        if s2.empty or t2.empty:
            rows.append(_stat_row(rel, mode, "+".join(changed), method, mode, pd.DataFrame(columns=A.PAIR_COLS),
                                  base_pearson, "series not available in this form"))
            continue
        p, _ = A.make_pairs(s2, t2, k, unit)
        if mode == "fiscal_period_alignment" and k > 0 and not p.empty:
            p = p[p["source_info_date"] <= p["target_ref_date"]]
        rows.append(_stat_row(rel, mode, "+".join(changed), method, mode, p, base_pearson,
                              "coverage robustness only" if mode == "section2_raw_aggregate" else ""))
    # leave one (target) year out
    years = sorted(primary_pairs["target_ref_date"].dt.year.unique()) if not primary_pairs.empty else []
    for y in years:
        p = primary_pairs[primary_pairs["target_ref_date"].dt.year != y]
        rows.append(_stat_row(rel, "leave_one_year_out", str(y), method, var, p, base_pearson))
    return rows


def single_year_sensitive(sens: pd.DataFrame, rid: str) -> tuple[bool | None, str]:
    s = sens[(sens["relationship_id"] == rid) & (sens["sensitivity"] == "leave_one_year_out")].dropna(
        subset=["pearson"])
    if s.empty:
        return None, ""
    big = s[(s["delta_pearson"].abs() > cfg.EVIDENCE_RULES["single_year_delta"]) | (s["sign_flip"] == True)]  # noqa: E712
    return (not big.empty), ";".join(big["setting"].astype(str))
