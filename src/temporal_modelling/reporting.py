"""Consolidated result tables (master table, derived summaries, schema)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from temporal_modelling import config as cfg
from temporal_modelling import diagnostics as D
from temporal_modelling import sensitivity as SE

EW, MCW = cfg.PRIMARY_METHOD, cfg.ROBUSTNESS_METHOD


def _one(df: pd.DataFrame, **eq) -> dict:
    if df is None or df.empty:
        return {}
    m = pd.Series(True, index=df.index)
    for k, v in eq.items():
        if k not in df:
            return {}
        m &= df[k] == v
    s = df[m]
    return s.iloc[0].to_dict() if len(s) else {}


def contemporaneous(ll: pd.DataFrame) -> pd.DataFrame:
    c = ll[(ll["direction"] == "forward") & (ll["lag"] == 0)].copy()
    c["interpretation"] = "co-movement within the same quarter-end / month-end information state; not causal, not predictive"
    return c.reset_index(drop=True)


def incremental(reg: pd.DataFrame, chrono: pd.DataFrame, rels: dict) -> pd.DataFrame:
    if reg.empty:
        return pd.DataFrame()
    a = reg[reg["model"].str.startswith("augmented") & reg["adj_r2"].notna()].copy()
    a["expected_direction"] = a["relationship_id"].map(lambda r: rels[r]["expected_direction"])
    a["lag_role"] = [("predetermined" if l == rels[r]["economic_prior_lag"] else "exploratory")
                     for r, l in zip(a["relationship_id"], a["lag"])]
    a["source_direction_match"] = [None if e not in ("positive", "negative") or pd.isna(d) else d == e
                                   for e, d in zip(a["expected_direction"], a["source_direction"])]
    excl = ((a["ci_lo_source"] > 0) | (a["ci_hi_source"] < 0)).astype(object)
    a["ci_excludes_zero"] = excl.where(a["ci_lo_source"].notna(), None)
    a["augmented_adj_r2"] = a["adj_r2"]
    keep = ["relationship_id", "category", "priority", "method", "variant", "lag", "lag_role", "model",
            "predictive", "n_obs", "expected_direction", "coef_source", "se_source", "ci_lo_source",
            "ci_hi_source", "p_source", "source_direction", "source_direction_match", "ci_excludes_zero",
            "coef_y_own", "baseline_r2", "r2", "baseline_adj_r2", "augmented_adj_r2", "incremental_r2",
            "incremental_adj_r2", "inference", "hac_bandwidth", "durbin_watson", "resid_ac1", "ljung_box_p",
            "ljung_box_lag"]
    a = a[[c for c in keep if c in a]].rename(columns={"r2": "augmented_r2"})
    if not chrono.empty:
        ch = chrono[["relationship_id", "method", "lag", "n_forecasts", "mae_baseline", "mae_augmented",
                     "rmse_baseline", "rmse_augmented", "mae_improvement", "rmse_improvement",
                     "indicative_only"]].rename(columns={c: f"chrono_{c}" for c in
                                                         ["n_forecasts", "mae_baseline", "mae_augmented",
                                                          "rmse_baseline", "rmse_augmented", "mae_improvement",
                                                          "rmse_improvement", "indicative_only"]})
        ch = ch[[c for c in ch.columns if c not in ("chrono_skip_reason",)]]
        a = a.merge(ch, on=["relationship_id", "method", "lag"], how="left")
    return a.reset_index(drop=True)


def master(rels: list[dict], res: dict, previous: pd.DataFrame | None, decisions: dict[str, str],
           notes: dict[str, str] | None = None) -> pd.DataFrame:
    ll, rs, reg, ch = res["lead_lag"], res["rolling_summary"], res["regression"], res["chrono"]
    mech, agg, conc, sens = res["mechanical"], res["agg"], res["concentration"], res["sensitivity"]
    rows = []
    prev = previous.set_index("relationship_id") if previous is not None and not previous.empty else None
    for rel in rels:
        rid, k = rel["id"], rel["economic_prior_lag"]
        e = _one(ll, relationship_id=rid, method=EW, direction="forward", lag=k)
        mc = _one(ll, relationship_id=rid, method=MCW, direction="forward", lag=k)
        c0 = _one(ll, relationship_id=rid, method=EW, direction="forward", lag=0)
        fwd = ll[(ll["relationship_id"] == rid) & (ll["method"] == EW) & (ll["direction"] == "forward")
                 & ll["eligible"].astype(bool)]
        st = fwd.loc[fwd["pearson"].abs().idxmax()] if not fwd.empty else None
        rev = ll[(ll["relationship_id"] == rid) & (ll["method"] == EW) & (ll["direction"] == "reverse")
                 & ll["eligible"].astype(bool)]
        rv = rev.loc[rev["pearson"].abs().idxmax()] if not rev.empty else None
        ro = _one(rs, relationship_id=rid, method=EW)
        rom = _one(rs, relationship_id=rid, method=MCW)
        am = "augmented" if k > 0 else "augmented_nowcast"
        rg = _one(reg, relationship_id=rid, method=EW, lag=k, model=am)
        rgm = _one(reg, relationship_id=rid, method=MCW, lag=k, model=am)
        cr = _one(ch, relationship_id=rid, method=EW)
        md = _one(mech, relationship_id=rid, method=EW, lag=k)
        ae = _one(agg, relationship_id=rid, method=EW)
        amc = _one(agg, relationship_id=rid, method=MCW)
        ct = _one(conc, relationship_id=rid, method=MCW, side="target")
        cs = _one(conc, relationship_id=rid, method=MCW, side="source")
        lo = sens[(sens["relationship_id"] == rid) & (sens["sensitivity"] == "leave_one_company_out")
                  & (sens["method"] == EW)].dropna(subset=["pearson"]) if not sens.empty else pd.DataFrame()
        loy, loy_years = SE.single_year_sensitive(sens, rid) if not sens.empty else (None, "")
        r = {
            "relationship_id": rid, "category": rel["category"], "priority": rel["priority"],
            "source_subsector": rel["source_subsector"], "source_signal": rel["source_signal"],
            "target_subsector": rel["target_subsector"], "target_signal": rel["target_signal"],
            "transmission_channel": rel["transmission_channel"], "alignment": rel["frequency_alignment"],
            "economic_hypothesis": rel["hypothesis"], "expected_direction": rel["expected_direction"],
            "primary_source_variant": rel["source_variant"], "primary_target_variant": rel["target_variant"],
            "primary_method": EW, "predetermined_lag": k, "lag_units": rel["lag_units"],
            "candidate_lags": ";".join(map(str, rel["candidate_lags"] + (rel.get("extended_capacity_lags") or []))),
            "n_matched_pairs": e.get("n_pairs"), "n_distinct_source": e.get("n_distinct_source"),
            "n_distinct_target": e.get("n_distinct_target"), "sample_start": e.get("sample_start"),
            "sample_end": e.get("sample_end"),
            "prior_lag_pearson": e.get("pearson"), "prior_lag_spearman": e.get("spearman"),
            "prior_lag_effective_n": e.get("effective_n"),
            "prior_lag_boot_lo": e.get("boot_pearson_lo"), "prior_lag_boot_hi": e.get("boot_pearson_hi"),
            "prior_lag_spearman_boot_lo": e.get("boot_spearman_lo"), "prior_lag_spearman_boot_hi": e.get("boot_spearman_hi"),
            "prior_lag_p_neff": e.get("pearson_p_neff"), "q_confirmatory_bh": e.get("q_confirmatory_bh"),
            "p_holm_core": e.get("p_holm_core"), "fdr_significant": e.get("fdr_significant_confirmatory"),
            "observed_direction": e.get("observed_direction"), "direction_match": e.get("direction_match"),
            "precedence_mean_share": e.get("precedence_mean_share"),
            "share_pairs_precedence_ok": e.get("share_pairs_precedence_ok"),
            "contemporaneous_pearson": c0.get("pearson"), "contemporaneous_spearman": c0.get("spearman"),
            "contemporaneous_n": c0.get("n_pairs"),
            "strongest_lag": st["lag"] if st is not None else np.nan,
            "strongest_lag_pearson": st["pearson"] if st is not None else np.nan,
            "strongest_lag_n": st["n_pairs"] if st is not None else np.nan,
            "strongest_differs_from_predetermined": (bool(st["lag"] != k) if st is not None else None),
            "reverse_strongest_lag": rv["lag"] if rv is not None else np.nan,
            "reverse_strongest_pearson": rv["pearson"] if rv is not None else np.nan,
            "rolling_n_windows": ro.get("n_valid_windows"), "rolling_mean": ro.get("pearson_mean"),
            "rolling_sd": ro.get("pearson_sd"), "rolling_min": ro.get("pearson_min"),
            "rolling_max": ro.get("pearson_max"), "rolling_share_expected": ro.get("pearson_share_expected"),
            "rolling_sign_reversals": ro.get("pearson_sign_reversals"), "rolling_stability": ro.get("stability"),
            "leave_one_year_out_sensitive": loy, "leave_one_year_out_years": loy_years,
            "regression_model": am if rg else "", "regression_n": rg.get("n_obs"),
            "augmented_source_coef": rg.get("coef_source"), "augmented_source_se": rg.get("se_source"),
            "augmented_source_ci_lo": rg.get("ci_lo_source"), "augmented_source_ci_hi": rg.get("ci_hi_source"),
            "augmented_source_p": rg.get("p_source"), "augmented_source_direction": rg.get("source_direction"),
            "baseline_adj_r2": rg.get("baseline_adj_r2"), "augmented_adj_r2": rg.get("adj_r2"),
            "incremental_adj_r2": rg.get("incremental_adj_r2"), "regression_inference": rg.get("inference"),
            "chrono_n_forecasts": cr.get("n_forecasts"), "chrono_mae_improvement": cr.get("mae_improvement"),
            "chrono_rmse_improvement": cr.get("rmse_improvement"), "chrono_indicative_only": cr.get("indicative_only"),
            "mcw_pearson": mc.get("pearson"), "mcw_spearman": mc.get("spearman"), "mcw_n_pairs": mc.get("n_pairs"),
            "mcw_direction_match": mc.get("direction_match"), "mcw_rolling_stability": rom.get("stability"),
            "mcw_incremental_adj_r2": rgm.get("incremental_adj_r2"),
            "common_dates_n": ae.get("n_common"), "ew_common_pearson": ae.get("pearson_common"),
            "mcw_common_pearson": amc.get("pearson_common"),
            "mcw_target_dominant_company": ct.get("dominant_company"),
            "mcw_target_mean_max_weight": ct.get("mean_max_weight_mcw"),
            "mcw_target_effective_n": ct.get("mean_effective_n_mcw"),
            "mcw_source_dominant_company": cs.get("dominant_company"),
            "mcw_source_mean_max_weight": cs.get("mean_max_weight_mcw"),
            "mechanical_level": rel["mechanical_dependence"]["level"],
            "mechanical_description": rel["mechanical_dependence"]["description"],
            "component_comparison": "component_comparison" in rel,
            "mech_assessment": md.get("assessment"), "imbalance_beats_components": md.get("imbalance_beats_components"),
            "input_dependencies": "; ".join(f"{d['input']} ({d['standalone_decision']})"
                                            for d in rel.get("input_dependencies") or []),
            "redundancy_with": ";".join(rel.get("redundancy_with") or []),
            "data_limitations": " | ".join(rel.get("data_limitations") or []),
            "review_flags": " | ".join(rel.get("review_flags") or []),
        }
        a, b = r["ew_common_pearson"], r["mcw_common_pearson"]
        r["aggregation_sign_agreement"] = (bool(np.sign(a) == np.sign(b)) if pd.notna(a) and pd.notna(b) else None)
        w = r["mcw_target_mean_max_weight"]
        r["mcw_target_dominated"] = bool(w > cfg.EVIDENCE_RULES["dominant_weight"]) if pd.notna(w) else None
        if not lo.empty:
            i = lo["delta_pearson"].abs().idxmax()
            r["loco_max_abs_delta"] = float(abs(lo.loc[i, "delta_pearson"]))
            r["loco_most_influential"] = lo.loc[i, "setting"]
            r["loco_sign_flips"] = int((lo["sign_flip"] == True).sum())  # noqa: E712
        r["prior_lag_eligible"] = bool(e.get("eligible", False))
        r["analysis_eligibility"] = ("evaluated" if r["prior_lag_eligible"] else
                                     f"skipped: {e.get('skip_reason', 'no pairs')}")
        r["economic_prior_lag"] = k
        cls, crit = D.evidence(r)
        r["statistical_evidence_class"] = cls
        r["evidence_criteria"] = crit
        r["final_decision"] = decisions.get(rid, "")
        r["researcher_notes"] = ""
        if prev is not None and rid in prev.index:
            pn = prev.loc[rid].get("researcher_notes")
            r["researcher_notes"] = pn if isinstance(pn, str) else ""
            pd_ = prev.loc[rid].get("final_decision")
            if not r["final_decision"] and isinstance(pd_, str):
                r["final_decision"] = pd_
        if notes and rid in notes:                       # selection file is the source of truth
            r["researcher_notes"] = notes[rid]
        rows.append(r)
    out = pd.DataFrame(rows).drop(columns=["economic_prior_lag"])
    return out


def network_edges(m: pd.DataFrame) -> pd.DataFrame:
    e = m[["relationship_id", "category", "priority", "source_subsector", "target_subsector", "source_signal",
           "target_signal", "expected_direction", "predetermined_lag", "lag_units", "prior_lag_pearson",
           "n_matched_pairs", "strongest_lag", "rolling_stability", "statistical_evidence_class"]].copy()
    e["hypothesis_edge"] = True
    e["observed_sign_at_prior_lag"] = np.where(e["prior_lag_pearson"].notna(),
                                               np.where(e["prior_lag_pearson"] > 0, "positive", "negative"), "")
    e["note"] = "edges are registered hypotheses; observed fields are within-sample 2015-2021 descriptions, not causal claims"
    return e


def coverage_by_group(m: pd.DataFrame) -> pd.DataFrame:
    g = m.assign(evaluated=m["prior_lag_eligible"]).groupby(["category", "alignment"])
    return g.agg(relationships=("relationship_id", "count"), evaluated=("evaluated", "sum"),
                 core=("priority", lambda s: int((s == "core").sum())),
                 median_pairs=("n_matched_pairs", "median"), min_pairs=("n_matched_pairs", "min"),
                 max_pairs=("n_matched_pairs", "max")).reset_index()


# --------------------------------------------------------------------------- #
# Output schema
# --------------------------------------------------------------------------- #
FILE_DESCRIPTIONS = {
    "master_relationship_results.csv": "Primary review table: one row per registry relationship (all 52).",
    "contemporaneous_results.csv": "Lag-0 Pearson / Spearman per relationship x method (co-movement only).",
    "lead_lag_results.csv": "rho(k) over the registry lag grid per relationship x method; reverse direction for core.",
    "lead_lag_common_sample.csv": "rho(k) on the source dates valid at every candidate lag (sample-composition check).",
    "rolling_correlation_results.csv": "Rolling Pearson / Spearman at the predetermined lag on calendar windows.",
    "rolling_stability_summary.csv": "Summary of rolling windows per relationship x method.",
    "regression_results.csv": "Explanatory, baseline, augmented, distributed and control models (HAC).",
    "incremental_information_results.csv": "Augmented vs own-lag baseline per relationship x method x lag.",
    "chronological_evaluation_results.csv": "Expanding-window walk-forward comparison at the predetermined lag.",
    "chronological_forecasts.csv": "Individual walk-forward forecasts behind the chronological summary.",
    "aggregation_comparison.csv": "Prior-lag correlations per aggregation method on common dates + concentration.",
    "mechanical_dependence_results.csv": "Imbalance vs component correlations and models M0-M4.",
    "sensitivity_results.csv": "Prior-lag robustness checks (precedence, variants, raw, fiscal, year, company).",
    "granger_results.csv": "Optional Granger predictability (MM relationships only) or skip reason.",
    "coverage_summary.csv": "Observation and pair counts per relationship x method.",
    "coverage_by_category.csv": "Relationship counts and pair counts by category x alignment.",
    "validation_issues.csv": "Validation checks (critical / warning / info).",
    "skipped_relationships.csv": "Every relationship-level or analysis-level skip with its reason.",
    "aligned_observations.csv": "Matched source-target observations used in the lead-lag analysis (long format).",
    "network_edges.csv": "Supply chain network edges: registered hypotheses with within-sample descriptions.",
    "output_schema.csv": "This file.",
    "run_metadata.json": "Run configuration, input hashes, versions and counts.",
}
COLUMN_DESCRIPTIONS = {
    "relationship_id": "Registry relationship id (config/temporal_relationships.json)",
    "method": "Aggregation method of the within-subsector sides: equal_weighted (primary), market_cap_weighted, matched_equal_weighted",
    "lag": "k in Corr(X(t), Y(t+k)); positive = source leads; negative = reverse check (target leads)",
    "lag_role": "predetermined (registry economic_prior_lag, confirmatory) / exploratory / extended_capacity",
    "n_pairs": "Matched distinct source-target pairs in 2015-2021",
    "pearson": "Pearson correlation", "spearman": "Spearman rank correlation",
    "effective_n": "Autocorrelation-adjusted effective sample size (Bartlett)",
    "pearson_p_neff": "Two-sided Fisher-z p-value on the effective n (indicative for small samples)",
    "boot_pearson_lo": "Moving-block bootstrap 2.5% quantile of Pearson", "boot_pearson_hi": "97.5% quantile",
    "q_confirmatory_bh": "BH-adjusted p across the confirmatory family (predetermined lag, EW, Pearson)",
    "p_holm_core": "Holm-adjusted p across the 14 core relationships at the predetermined lag",
    "q_exploratory_bh": "BH-adjusted Pearson p within the exploratory family of the category",
    "precedence_mean_share": "Mean share of target contributors whose information is newer than the source information",
    "incremental_adj_r2": "Augmented minus baseline adjusted R^2 on the same sample",
    "inference": "hac / hac_indicative_small_sample / withheld_exceeds_quarterly_regressor_cap",
    "statistical_evidence_class": "supported / inconclusive / contradicted / insufficient_data (rules in run_metadata.json)",
    "final_decision": "Researcher decision (Retain / Deprioritize) from config/temporal_relationship_selection.json",
    "researcher_notes": "Researcher interpretation from config/temporal_relationship_selection.json; preserved across runs",
}


def output_schema(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for f, df in tables.items():
        for c in df.columns:
            rows.append({"file": f, "column": c, "dtype": str(df[c].dtype),
                         "description": COLUMN_DESCRIPTIONS.get(c, ""), "file_description": FILE_DESCRIPTIONS.get(f, "")})
    for f in ("run_metadata.json",):
        rows.append({"file": f, "column": "", "dtype": "json", "description": "", "file_description": FILE_DESCRIPTIONS[f]})
    return pd.DataFrame(rows)
