"""Equal-weighted vs market-cap-weighted (and matched equal-weighted) comparison.

Same relationship definition, lag and alignment under every method. Direct
comparisons use common dates (pairs valid under all methods). Concentration comes
from aggregation_diagnostics.csv at the dates actually used; market-cap weights there
were observable at each month-end (market date <= month-end, <= 10 days old), which
the runner re-validates from aggregation_contributions.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from temporal_modelling import alignment as A
from temporal_modelling import config as cfg
from temporal_modelling import correlation as C


def common_dates(pairs_by_method: dict[str, pd.DataFrame]) -> set:
    sets = [set(p["source_ref_date"]) for p in pairs_by_method.values() if not p.empty]
    return set.intersection(*sets) if len(sets) == len(pairs_by_method) and sets else set()


def compare(rel: dict, pairs_by_method: dict[str, pd.DataFrame]) -> list[dict]:
    """Prior-lag correlations per method on the common-date sample."""
    freq = cfg.EFFECTIVE_FREQ[rel["frequency_alignment"]]
    common = common_dates(pairs_by_method)
    rows = []
    for m, p in pairs_by_method.items():
        q = p[p["source_ref_date"].isin(common)] if common else p.iloc[0:0]
        r = {"relationship_id": rel["id"], "method": m, "lag": rel["economic_prior_lag"], "n_common": len(q)}
        if len(q) >= cfg.MIN_PAIRS[freq]:
            r["pearson_common"] = C.pearson(q["source_value"], q["target_value"])
            r["spearman_common"] = C.spearman(q["source_value"], q["target_value"])
            r["direction_match_common"] = C.direction_match(rel["expected_direction"], r["pearson_common"])
        else:
            r["skip_reason"] = "insufficient_common_sample"
        rows.append(r)
    return rows


def concentration(data: dict, side: dict, dates) -> dict:
    """Mean weight concentration of a within-subsector side over the dates it was used."""
    if side["level"] != "within_subsector" or len(dates) == 0:
        return {}
    dg = data["diagnostics"]
    dg = dg[(dg["subsector"] == side["subsector"]) & (dg["signal"] == side["signal"])]
    dg = dg[dg["month_end"].isin(pd.to_datetime(list(dates)))]
    if dg.empty:
        return {}
    top = dg["max_weight_company"].dropna()
    differs = (dg["contributors_equal"].fillna("") != dg["contributors_marketcap"].fillna(""))
    return {"mean_max_weight_mcw": float(dg["max_weight_marketcap"].mean()),
            "max_max_weight_mcw": float(dg["max_weight_marketcap"].max()),
            "dominant_company": (f"{data['companies'].get(top.mode().iloc[0], top.mode().iloc[0])} "
                                 f"({top.mode().iloc[0]})") if not top.empty else "",
            "dominant_company_share_of_dates": float((top == top.mode().iloc[0]).mean()) if not top.empty else np.nan,
            "mean_hhi_mcw": float(dg["hhi_marketcap"].mean()),
            "mean_effective_n_mcw": float(dg["effective_n_marketcap"].mean()),
            "mean_n_contrib_equal": float(dg["n_contrib_equal"].mean()),
            "mean_n_contrib_mcw": float(dg["n_contrib_marketcap"].mean()),
            "share_dates_contributors_differ": float(differs.mean())}


def side_companies(data: dict, side: dict) -> list[str]:
    if side["level"] != "within_subsector":
        return []
    c = data["contrib"]
    c = c[(c["subsector"] == side["subsector"]) & (c["signal"] == side["signal"])
          & c["month_end"].between(cfg.ANALYSIS_START, cfg.ANALYSIS_END)]
    return sorted(c["ric"].unique())


def leave_one_company_out(data: dict, rel: dict, method: str, base_pearson: float) -> list[dict]:
    """Recompute the prior-lag correlation with one company removed from a within-subsector side
    (same aggregation rule: mean / market-cap-weighted mean of the remaining z, >= 2 contributors)."""
    unit = cfg.ALIGNMENT[rel["frequency_alignment"]][2]
    freq = cfg.EFFECTIVE_FREQ[rel["frequency_alignment"]]
    k = rel["economic_prior_lag"]
    full = {r: A.side_frame(data, rel, r, method) for r in ("source", "target")}
    rows = []
    for role in ("source", "target"):
        for ric in side_companies(data, rel[role]):
            fr = dict(full)
            fr[role] = A.side_frame(data, rel, role, method, exclude_ric=ric)
            p, _ = A.make_pairs(fr["source"], fr["target"], k, unit)
            r = {"relationship_id": rel["id"], "sensitivity": "leave_one_company_out",
                 "setting": f"{data['companies'].get(ric, ric)} ({ric}) removed from the {role}", "method": method,
                 "variant": rel["source_variant"], "lag": k, "n_pairs": len(p), "pearson_primary": base_pearson,
                 "excluded_company": ric, "side": role}
            if len(p) >= cfg.MIN_PAIRS[freq]:
                r["pearson"] = C.pearson(p["source_value"], p["target_value"])
                r["spearman"] = C.spearman(p["source_value"], p["target_value"])
            else:
                r["note"] = "insufficient_observations"
            rows.append(r)
    return rows
