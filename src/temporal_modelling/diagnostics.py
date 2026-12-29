"""Multiple testing, optional Granger tests, evidence classes and validation checks."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from temporal_modelling import alignment as A
from temporal_modelling import config as cfg


# --------------------------------------------------------------------------- #
# Multiple testing
# --------------------------------------------------------------------------- #
def bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (NaN kept as NaN)."""
    p = pd.Series(p, dtype=float)
    ok = p.dropna()
    m = len(ok)
    if m == 0:
        return p * np.nan
    order = ok.sort_values()
    ranks = np.arange(1, m + 1)
    adj = (order.to_numpy() * m / ranks)
    adj = np.minimum.accumulate(adj[::-1])[::-1].clip(max=1)
    out = pd.Series(np.nan, index=p.index)
    out.loc[order.index] = adj
    return out


def holm(p: pd.Series) -> pd.Series:
    p = pd.Series(p, dtype=float)
    ok = p.dropna()
    m = len(ok)
    out = pd.Series(np.nan, index=p.index)
    if m == 0:
        return out
    order = ok.sort_values()
    adj = np.maximum.accumulate(order.to_numpy() * (m - np.arange(m))).clip(max=1)
    out.loc[order.index] = adj
    return out


def apply_multiple_testing(ll: pd.DataFrame, core_ids: set[str]) -> pd.DataFrame:
    """Adds q-values to the lead-lag table.

    confirmatory family: forward, predetermined lag, primary method, primary variant, Pearson
                         (one test per relationship) -> BH; core subset -> Holm.
    exploratory family:  every other forward test (lag x method x Pearson/Spearman) within a
                         relationship category -> BH. Reverse-direction tests form their own family.
    """
    ll = ll.copy()
    for c in ("q_confirmatory_bh", "p_holm_core", "q_exploratory_bh"):
        ll[c] = np.nan
    conf = ((ll["direction"] == "forward") & (ll["lag_role"] == "predetermined")
            & (ll["method"] == cfg.PRIMARY_METHOD) & ll["is_primary_variant"])
    ll.loc[conf, "q_confirmatory_bh"] = bh(ll.loc[conf, "pearson_p_neff"])
    core = conf & ll["relationship_id"].isin(core_ids)
    ll.loc[core, "p_holm_core"] = holm(ll.loc[core, "pearson_p_neff"])
    ll["test_family"] = np.where(conf, "confirmatory", np.where(ll["direction"] == "reverse",
                                                                 "reverse_direction", "exploratory"))
    # exploratory: stack Pearson and Spearman p-values per category / family
    for (fam, cat), g in ll[~conf].groupby(["test_family", "category"]):
        stacked = pd.concat([g["pearson_p_neff"].rename(lambda i: (i, "p")),
                             g["spearman_p_neff"].rename(lambda i: (i, "s"))])
        q = bh(stacked)
        for (i, kind), v in q.items():
            col = "q_exploratory_bh" if kind == "p" else "q_exploratory_bh_spearman"
            ll.loc[i, col] = v
    ll["fdr_significant_confirmatory"] = ll["q_confirmatory_bh"].le(cfg.FDR_Q).where(ll["q_confirmatory_bh"].notna())
    return ll


# --------------------------------------------------------------------------- #
# Granger (optional)
# --------------------------------------------------------------------------- #
def _contiguous(pairs: pd.DataFrame, unit: int) -> pd.DataFrame:
    """Longest run of consecutive (equally spaced) observations."""
    if pairs.empty:
        return pairs
    d = pairs["date"].sort_values().reset_index(drop=True)
    step = A.shift_months(d.shift(1).bfill(), unit)
    brk = ~(d == step)
    brk.iloc[0] = True
    seg = brk.cumsum()
    best = seg.value_counts().idxmax()
    return pairs.sort_values("date").reset_index(drop=True)[seg.to_numpy() == best]


def granger(rel: dict, source: pd.DataFrame, target: pd.DataFrame, method: str) -> list[dict]:
    """Bivariate Granger predictability, lags 1 and 2 (predetermined, not selected)."""
    from statsmodels.tsa.stattools import adfuller, grangercausalitytests

    base = {"relationship_id": rel["id"], "method": method, "alignment": rel["frequency_alignment"]}
    if rel["frequency_alignment"] != "MM":
        return [{**base, "status": "skipped",
                 "skip_reason": "quarterly-spaced observations: fewer than 40 distinct analysis-period "
                                "observations (registry minimum); not forced onto short series"}]
    s = source.dropna(subset=["value"])
    t = target.dropna(subset=["value"])
    s = s[s["is_new"].astype(bool) & A.in_analysis(s["date"])]
    t = t[t["is_new"].astype(bool) & A.in_analysis(t["date"])]
    j = s[["date", "value"]].merge(t[["date", "value"]], on="date", suffixes=("_x", "_y"))
    j = _contiguous(j, 1)
    n = len(j)
    out = []
    if n < cfg.GRANGER_MIN_OBS + 2:
        return [{**base, "n_obs": n, "status": "skipped",
                 "skip_reason": f"longest contiguous monthly run n={n} < {cfg.GRANGER_MIN_OBS} + lags"}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_x = adfuller(j["value_x"], autolag="AIC")[1]
        adf_y = adfuller(j["value_y"], autolag="AIC")[1]
    stationary = adf_x < 0.10 and adf_y < 0.10
    common = {**base, "n_obs": n, "sample_start": j["date"].min(), "sample_end": j["date"].max(),
              "adf_p_source": adf_x, "adf_p_target": adf_y}
    if not stationary:
        return [{**common, "status": "skipped",
                 "skip_reason": "ADF does not reject a unit root at 10% for source and/or target"}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = grangercausalitytests(j[["value_y", "value_x"]].to_numpy(), maxlag=2, verbose=False)
    for p in (1, 2):
        f, pv, df_d, df_n = res[p][0]["ssr_ftest"]
        out.append({**common, "var_lags": p, "status": "estimated", "f_stat": f, "p_value": pv,
                    "df_num": df_n, "df_denom": df_d,
                    "interpretation": "within-sample predictive precedence only; not structural or economic "
                                      "causality"})
    return out


# --------------------------------------------------------------------------- #
# Evidence classes (registry selection_framework.classes)
# --------------------------------------------------------------------------- #
def evidence(row: dict) -> tuple[str, str]:
    """(class, criteria string) from transparent diagnostics; see config.EVIDENCE_RULES."""
    exp = row.get("expected_direction")
    n_ok = row.get("prior_lag_eligible")
    if not n_ok:
        return "insufficient_data", "prior-lag n below registry minimum"
    r = row.get("prior_lag_pearson", np.nan)
    lo, hi = row.get("prior_lag_boot_lo", np.nan), row.get("prior_lag_boot_hi", np.nan)
    excl = np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0)
    crit = []
    if exp in ("positive", "negative"):
        sign_ok = (r > 0) if exp == "positive" else (r < 0)
        crit.append(f"sign={'expected' if sign_ok else 'opposite'}")
    else:
        sign_ok = True
        crit.append("sign=ambiguous hypothesis")
    crit.append(f"bootstrap_ci_excludes_0={excl}")
    if exp in ("positive", "negative") and not sign_ok and excl:
        return "contradicted", "; ".join(crit)
    q = row.get("q_confirmatory_bh", np.nan)
    fdr_ok = np.isfinite(q) and q <= cfg.FDR_Q
    crit.append(f"bh_q<={cfg.FDR_Q}={fdr_ok}")
    stab = row.get("rolling_stability", "")
    stab_ok = stab not in ("unstable", "stable_opposite")
    crit.append(f"rolling={stab or 'n/a'}")
    inc_ok = True
    if row.get("economic_prior_lag", 0) >= 1:
        b_ok = row.get("augmented_source_direction") == exp if exp in ("positive", "negative") else True
        d = row.get("incremental_adj_r2", np.nan)
        inc_ok = bool(b_ok and np.isfinite(d) and d > 0)
        crit.append(f"incremental={inc_ok}")
    mech_ok = True
    if row.get("mechanical_level") == "high" and row.get("component_comparison"):
        mech_ok = row.get("imbalance_beats_components") is True
        crit.append(f"imbalance_beats_components={row.get('imbalance_beats_components')}")
    if sign_ok and excl and fdr_ok and stab_ok and inc_ok and mech_ok:
        return "supported", "; ".join(crit)
    return "inconclusive", "; ".join(crit)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_pairs(issues, rel_id: str, pairs: pd.DataFrame, label: str) -> None:
    if pairs.empty:
        return
    bad_info = (pairs["source_info_date"] > pairs["source_ref_date"]) | (pairs["target_info_date"] > pairs["target_ref_date"])
    if bad_info.any():
        issues.add("critical", "information_after_reference_date", f"{label}: {int(bad_info.sum())} pairs",
                   signal=rel_id, n=int(bad_info.sum()))
    outside = ~(A.in_analysis(pairs["source_ref_date"]) & A.in_analysis(pairs["target_ref_date"])
                & A.in_analysis(pairs["source_info_date"]) & A.in_analysis(pairs["target_info_date"]))
    if outside.any():
        issues.add("critical", "pair_outside_analysis_period", f"{label}: {int(outside.sum())} pairs",
                   signal=rel_id, n=int(outside.sum()))
    lead = pairs["lag"] > 0
    if lead.any() and (pairs.loc[lead, "source_ref_date"] >= pairs.loc[lead, "target_ref_date"]).any():
        issues.add("critical", "lead_pair_not_ordered", f"{label}: source not before target", signal=rel_id)
    if pairs["source_ref_date"].duplicated().any():
        issues.add("critical", "duplicate_source_observation", f"{label}: a source observation used twice",
                   signal=rel_id)
