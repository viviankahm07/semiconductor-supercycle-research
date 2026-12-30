"""Coverage validation, feature diagnostics, point-in-time checks and the coverage gate.

Every function here receives tables that were built from inputs cut at the analysis
data end and from analysis-period forecast origins only, so no testing-period value can
enter a statistic. Nothing here looks at the relationship between features and returns:
feature statistics and correlations use feature values only, and class balance counts
labels only.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from forecasting import config as cfg
from forecasting import dataset as D
from forecasting import features as F

FOCUS_PAIRS = [  # (a, b, why) from the feature-registry review notes
    ("inventory_absorption", "inventory_efficiency", "two inventory views of the same balance sheet"),
    ("revenue_growth", "demand_transmission_gap", "the gap is built from the receiving subsector's revenue growth"),
    ("capex_growth", "demand_capacity_gap", "the capacity gap is built from capex growth"),
    ("customer_capex_revision", "demand_capacity_gap", "temporal vs cross-subsector capex information"),
    ("customer_capex_revision", "demand_transmission_gap", "temporal vs cross-subsector demand information"),
    ("supplier_equipment_growth", "demand_capacity_gap", "temporal vs cross-subsector capacity information"),
    ("supplier_equipment_growth", "demand_transmission_gap", "temporal vs cross-subsector demand information"),
    ("supplier_equipment_growth", "demand_inventory_gap", "temporal vs cross-subsector memory information"),
    ("customer_capex_revision", "customer_capex_acceleration", "S11 extension vs the S05 capex revision"),
]
SAMPLES = {"common_primary": ("eligible__common_primary", "model_3"),
           "common_s11": ("eligible__common_with_s11", "model_3_s11_extension")}


def _d(x):
    return None if pd.isna(x) else str(pd.Timestamp(x).date())


def _phase_counts(months: pd.Series, step: int) -> tuple[int, int]:
    """Rows kept by the sparsest / densest non-overlapping phase (every ``step`` months)."""
    if months.empty:
        return 0, 0
    idx = months.dt.year * 12 + months.dt.month
    c = [int((idx % step == p).sum()) for p in range(step)]
    return min(c), max(c)


def n_params(model: str) -> int:
    return len(cfg.MODELS[model]) + cfg.N_INTERCEPTS


# --------------------------------------------------------------------------- #
# Coverage
# --------------------------------------------------------------------------- #
def model_coverage(m: pd.DataFrame) -> pd.DataFrame:
    step = int(cfg.DIAG["nonoverlapping_step_months"])
    rows = []
    targets = [(x, f"eligible__{x}", x) for x in cfg.ALL_MODELS] + \
              [("common_primary", "eligible__common_primary", "model_3"),
               ("common_s11_comparison", "eligible__common_with_s11", "model_3_s11_extension")]
    for name, col, spec in targets:
        feats = cfg.MODELS[spec]
        e = m[m[col]]
        feat_ok = ~pd.concat([m[f"{f}__status"].eq(F.MISSING) for f in feats], axis=1).any(axis=1)
        per_sub = e.groupby("subsector")["month_end"].nunique().reindex(cfg.SUBSECTORS, fill_value=0)
        lo, hi = _phase_counts(e["month_end"], step)
        k = n_params(spec)
        rows.append({"model": name, "feature_spec": spec, "n_slopes": len(feats), "n_subsector_intercepts": cfg.N_INTERCEPTS,
                     "n_parameters": k, "total_possible_rows": len(m),
                     "rows_with_realized_target": int(m["forward_relative_return_3m"].notna().sum()),
                     "rows_with_mature_eligible_label": int(m["label_eligible"].sum()),
                     "rows_with_all_applicable_features": int(feat_ok.sum()),
                     "complete_case_rows": len(e), "unique_forecast_dates": int(e["month_end"].nunique()),
                     "min_months_per_subsector": int(per_sub.min()), "max_months_per_subsector": int(per_sub.max()),
                     "first_date": _d(e["month_end"].min()), "last_date": _d(e["month_end"].max()),
                     "positives": int((e["outperformance_target"] == 1).sum()),
                     "negatives": int((e["outperformance_target"] == 0).sum()),
                     "obs_per_parameter": round(len(e) / k, 2),
                     "unique_dates_per_parameter": round(e["month_end"].nunique() / k, 2),
                     "nonoverlapping_rows_min_phase": lo, "nonoverlapping_rows_max_phase": hi,
                     "approx_independent_windows_per_parameter": round(lo / k, 2)})
    return pd.DataFrame(rows)


def subsector_coverage(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    targets = [(x, f"eligible__{x}", x) for x in cfg.ALL_MODELS] + [("common_primary", "eligible__common_primary", "model_3")]
    for name, col, spec in targets:
        feats = cfg.MODELS[spec]
        for s in cfg.SUBSECTORS:
            g = m[m["subsector"] == s]
            e = g[g[col]]
            miss = {f: int(g.loc[g["label_eligible"], f"{f}__status"].eq(F.MISSING).sum()) for f in feats}
            binding = max(miss, key=miss.get) if any(miss.values()) else ""
            pos = int((e["outperformance_target"] == 1).sum())
            rows.append({"model": name, "subsector": s, "possible_rows": len(g), "eligible_rows": len(e),
                         "excluded_rows": len(g) - len(e),
                         "excluded_label_ineligible": int((~g["label_eligible"]).sum()),
                         "excluded_missing_feature_only": int((g["label_eligible"] & ~g[col]).sum()),
                         "excluded_pct": round(100 * (len(g) - len(e)) / len(g), 1) if len(g) else np.nan,
                         "unique_months": int(e["month_end"].nunique()), "first_date": _d(e["month_end"].min()),
                         "last_date": _d(e["month_end"].max()), "positives": pos, "negatives": len(e) - pos,
                         "outperformance_frequency": round(pos / len(e), 3) if len(e) else np.nan,
                         "most_binding_feature": binding,
                         "rows_lost_to_most_binding_feature": miss.get(binding, 0) if binding else 0})
    return pd.DataFrame(rows)


def feature_coverage(m: pd.DataFrame, long: pd.DataFrame, prov: pd.DataFrame) -> pd.DataFrame:
    """Feature x subsector coverage; inapplicable cells are counted separately, never as missing."""
    pv = prov.set_index(["subsector", "month_end", "feature"])
    lg = long.set_index(["subsector", "month_end", "feature"])
    rows = []
    for f in cfg.FEATURE_ORDER:
        for s in cfg.SUBSECTORS:
            g = m[m["subsector"] == s]
            st = g[f"{f}__status"]
            applicable = bool(st.ne(F.INAPPLICABLE).any())
            rec = {"feature": f, "feature_set": cfg.FEATURES[f]["feature_set"], "subsector": s,
                   "applicable": applicable, "rows": len(g), "applicable_rows": int(st.ne(F.INAPPLICABLE).sum()),
                   "observed_rows": int(st.eq(F.OBSERVED).sum()), "missing_rows": int(st.eq(F.MISSING).sum()),
                   "inapplicable_rows": int(st.eq(F.INAPPLICABLE).sum())}
            if not applicable:
                rows.append(rec)
                continue
            obs = g[st.eq(F.OBSERVED)]
            lab = g[g["label_eligible"]]
            keys = [(s, t, f) for t in obs["month_end"]]
            p = pv.loc[keys] if keys else pv.iloc[0:0]
            states = p["native_state"][p["native_state"].astype(str).ne("")]
            vals = obs[f].round(10)
            mk = [(s, t, f) for t in g.loc[st.eq(F.MISSING), "month_end"]]
            reasons = lg.loc[mk, "reason"].str.replace(r"[:(].*", "", regex=True).value_counts() if mk else pd.Series(dtype=int)
            lag = (p.index.get_level_values("month_end") - pd.to_datetime(p["max_source_available_date"])).dt.days
            cp = g[g["eligible__common_primary"]]
            rec.update({"coverage_pct": round(100 * len(obs) / rec["applicable_rows"], 1),
                        "observed_among_label_eligible": int(lab[f"{f}__status"].eq(F.OBSERVED).sum()),
                        "label_eligible_rows": len(lab),
                        "first_valid": _d(obs["month_end"].min()), "last_valid": _d(obs["month_end"].max()),
                        "distinct_values": int(vals.nunique()), "distinct_native_observations": int(states.nunique()),
                        "repeated_monthly_values": int(len(obs) - vals.nunique()),
                        "common_primary_rows": len(cp), "common_primary_distinct_native": int(
                            pv.loc[[(s, t, f) for t in cp["month_end"]], "native_state"].nunique()) if len(cp) else 0,
                        "rows_with_stale_contributor_excluded": int((p["n_stale_excluded"].fillna(0) > 0).sum()),
                        "median_days_since_source_available": float(lag.median()) if len(lag) else np.nan,
                        "max_days_since_source_available": float(lag.max()) if len(lag) else np.nan,
                        "missing_reasons": "; ".join(f"{k} ({v})" for k, v in reasons.items())})
            rows.append(rec)
    return pd.DataFrame(rows)


def class_balance(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, col in [("all_eligible_labels", "label_eligible"), ("common_primary", "eligible__common_primary")] + \
                     [(x, f"eligible__{x}") for x in cfg.ALL_MODELS]:
        e = m[m[col]]
        for s in cfg.SUBSECTORS + ["all"]:
            g = e if s == "all" else e[e["subsector"] == s]
            y = g["outperformance_target"]
            pos = int((y == 1).sum())
            rows.append({"sample": name, "subsector": s, "year": "all", "n": len(g), "positives": pos,
                         "negatives": len(g) - pos, "outperformance_frequency": round(pos / len(g), 3) if len(g) else np.nan,
                         "both_classes_present": bool(pos > 0 and pos < len(g))})
            if name == "common_primary":
                for yr, h in g.groupby(g["month_end"].dt.year):
                    p = int((h["outperformance_target"] == 1).sum())
                    rows.append({"sample": name, "subsector": s, "year": str(yr), "n": len(h), "positives": p,
                                 "negatives": len(h) - p, "outperformance_frequency": round(p / len(h), 3),
                                 "both_classes_present": bool(0 < p < len(h))})
    return pd.DataFrame(rows)


def missingness(m: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Applicable-but-missing cells by feature, subsector, year and reason category."""
    x = long[long["month_end"].isin(m["month_end"]) & long["status"].ne(F.INAPPLICABLE)].copy()
    x["year"] = x["month_end"].dt.year
    x["reason_category"] = np.where(x["status"].eq(F.MISSING), x["reason"].str.replace(r"[:(].*", "", regex=True), "")
    g = x.groupby(["feature", "subsector", "year"])
    out = g.agg(applicable=("status", "size"), observed=("status", lambda s: int((s == F.OBSERVED).sum())),
                missing=("status", lambda s: int((s == F.MISSING).sum()))).reset_index()
    out["missing_pct"] = (100 * out["missing"] / out["applicable"]).round(1)
    r = x[x["status"].eq(F.MISSING)].groupby(["feature", "subsector", "year"])["reason_category"].agg(
        lambda s: "; ".join(f"{k} ({v})" for k, v in s.value_counts().items()))
    out = out.merge(r.rename("missing_reasons").reset_index(), how="left").fillna({"missing_reasons": ""})
    out["feature"] = pd.Categorical(out["feature"], cfg.FEATURE_ORDER, ordered=True)
    return out.sort_values(["feature", "subsector", "year"]).reset_index(drop=True).astype({"feature": str})


# --------------------------------------------------------------------------- #
# Feature statistics, correlations, redundancy, rank
# --------------------------------------------------------------------------- #
def _stats(x: pd.Series) -> dict:
    x = x.dropna().astype(float)
    if x.empty:
        return {"n": 0}
    q = x.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    share_mode = float(x.round(10).value_counts(normalize=True).iloc[0])
    sd = float(x.std(ddof=1)) if len(x) > 1 else np.nan
    return {"n": len(x), "mean": x.mean(), "std": sd, "min": x.min(), "p05": q[0.05], "p25": q[0.25],
            "median": q[0.5], "p75": q[0.75], "p95": q[0.95], "max": x.max(), "n_distinct": int(x.round(10).nunique()),
            "share_of_mode": round(share_mode, 3),
            "constant": bool(not np.isfinite(sd) or sd <= cfg.GATE["near_constant_std"]),
            "near_constant": bool((not np.isfinite(sd)) or sd <= cfg.GATE["near_constant_std"]
                                  or share_mode >= cfg.GATE["near_constant_share_mode"])}


def feature_statistics(m: pd.DataFrame) -> pd.DataFrame:
    """Statistics over applicable, observed values only (structural zeros excluded)."""
    rows = []
    samples = {"analysis_observed": pd.Series(True, index=m.index), "label_eligible": m["label_eligible"],
               "common_primary": m["eligible__common_primary"], "common_s11": m["eligible__common_with_s11"]}
    for sample, mask in samples.items():
        for f in cfg.FEATURE_ORDER:
            if sample == "common_primary" and f not in cfg.MODELS["model_3"]:
                continue
            ok = mask & m[f"{f}__status"].eq(F.OBSERVED)
            for s in ["pooled"] + cfg.SUBSECTORS:
                sel = ok if s == "pooled" else ok & m["subsector"].eq(s)
                if s != "pooled" and not m.loc[m["subsector"].eq(s), f"{f}__applicable"].any():
                    continue
                rows.append({"sample": sample, "feature": f, "subsector": s, **_stats(m.loc[sel, f])})
    return pd.DataFrame(rows)


def _design(d: pd.DataFrame, feats: list[str], scaler: F.TrainingScaler | None) -> pd.DataFrame:
    """Design values; controls (applicable everywhere) put on the z scale by a diagnostic scaler."""
    x = d[feats].astype(float).copy()
    return scaler.transform(x) if scaler is not None else x


def correlations(m: pd.DataFrame, sets: dict, scalers: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long Pearson / Spearman tables on two bases.

    * ``design_matrix``: the model-ready matrix of the sample (inapplicable = 0 included),
      which is what the estimator sees;
    * ``jointly_applicable``: rows of the sample where both features are applicable and
      observed (economic co-movement without structural zeros).
    """
    out = {"pearson": [], "spearman": []}
    for sample, (col, spec) in SAMPLES.items():
        feats = cfg.MODELS[spec]
        d = sets[D.COMMON_PRIMARY_FILE if sample == "common_primary" else D.COMMON_S11_FILE]
        X = _design(d, feats, scalers.get(sample))
        sub = m[m[col]]
        for a, b in itertools.combinations(feats, 2):
            for method in out:
                r_d = X[a].corr(X[b], method=method) if X[a].std() > 0 and X[b].std() > 0 else np.nan
                j = sub[sub[f"{a}__status"].eq(F.OBSERVED) & sub[f"{b}__status"].eq(F.OBSERVED)]
                r_j = j[a].corr(j[b], method=method) if len(j) >= 3 else np.nan
                subs = ";".join(sorted(j["subsector"].unique()))
                out[method].append({"sample": sample, "feature_a": a, "feature_b": b, "basis": "design_matrix",
                                    "n": len(X), "subsectors": "all", "correlation": r_d})
                out[method].append({"sample": sample, "feature_a": a, "feature_b": b, "basis": "jointly_applicable",
                                    "n": len(j), "subsectors": subs, "correlation": r_j})
    return pd.DataFrame(out["pearson"]), pd.DataFrame(out["spearman"])


def redundancy_flags(pear: pd.DataFrame, spear: pd.DataFrame) -> pd.DataFrame:
    hi, mod = cfg.DIAG["high_correlation_abs"], cfg.DIAG["moderate_correlation_abs"]
    key = ["sample", "feature_a", "feature_b", "basis"]
    j = pear.merge(spear[key + ["correlation"]], on=key, suffixes=("_pearson", "_spearman"))
    j["max_abs"] = j[["correlation_pearson", "correlation_spearman"]].abs().max(axis=1)
    focus = {frozenset((a, b)): why for a, b, why in FOCUS_PAIRS}
    j["focus_pair"] = [frozenset((a, b)) in focus for a, b in zip(j["feature_a"], j["feature_b"])]
    j["focus_reason"] = [focus.get(frozenset((a, b)), "") for a, b in zip(j["feature_a"], j["feature_b"])]
    j["level"] = np.select([j["max_abs"] >= hi, j["max_abs"] >= mod], ["high", "moderate"], "low")
    j.loc[j["max_abs"].isna(), "level"] = "not_estimable"
    keep = j[(j["level"].isin(["high", "moderate"])) | j["focus_pair"]].copy()

    def rec(r):
        if r.level == "high":
            return ("review: |r| >= %.1f; consider documenting the overlap or a pre-registered sensitivity that "
                    "drops one of the pair (no automatic removal)" % hi)
        if r.level == "moderate":
            return "monitor: moderate overlap; check posterior correlation of the two coefficients"
        if r.level == "not_estimable":
            if r.n == 0:
                return "never jointly applicable (different subsectors), so no collinearity between them"
            return "not estimable on this basis (fewer than 3 jointly observed rows or a constant column)"
        return "no action: focus pair below the moderate threshold"
    keep["recommendation"] = [rec(r) for r in keep.itertuples()]
    keep = keep.sort_values(["sample", "basis", "max_abs"], ascending=[True, True, False])
    return keep.reset_index(drop=True)


def _vif(X: np.ndarray, names: list[str], slope_idx: list[int]) -> dict:
    out = {}
    for i in slope_idx:
        y = X[:, i]
        Z = np.delete(X, i, axis=1)
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        resid = y - Z @ beta
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2 = 1 - (resid @ resid) / ss_tot if ss_tot > 0 else np.nan
        out[names[i]] = np.inf if r2 >= 1 - 1e-12 else 1 / (1 - r2)
    return out


def rank_diagnostics(sets: dict, scalers: dict) -> pd.DataFrame:
    """Rank, condition number and VIF of [5 subsector intercept dummies | slopes]."""
    rows = []
    targets = [(x, D.DATASET_FILES[x], x) for x in cfg.ALL_MODELS] + \
              [("common_primary:" + x, D.COMMON_PRIMARY_FILE, x) for x in cfg.PRIMARY_MODELS] + \
              [("common_s11:model_3_s11_extension", D.COMMON_S11_FILE, "model_3_s11_extension")]
    for name, file, spec in targets:
        d = sets[file]
        feats = cfg.MODELS[spec]
        rec = {"model": name, "dataset": file, "n_rows": len(d), "n_slopes": len(feats),
               "n_intercepts": cfg.N_INTERCEPTS, "n_columns": len(feats) + cfg.N_INTERCEPTS}
        if len(d) == 0:
            rows.append(rec)
            continue
        sc = scalers.get(file)
        X = _design(d, feats, sc)
        dummies = pd.get_dummies(pd.Categorical(d["subsector"], cfg.SUBSECTORS), prefix="int", dtype=float)
        M = np.column_stack([dummies.to_numpy(), X.to_numpy()])
        names = list(dummies.columns) + feats
        rank = int(np.linalg.matrix_rank(M))
        sv = np.linalg.svd(M, compute_uv=False)
        Mu = M / np.linalg.norm(M, axis=0, keepdims=True).clip(min=1e-300)
        svu = np.linalg.svd(Mu, compute_uv=False)
        vif = _vif(M, names, list(range(cfg.N_INTERCEPTS, M.shape[1])))
        worst = max(vif, key=lambda k: vif[k]) if vif else ""
        # single-subsector features: identified only from within-subsector variation
        single = [f for f in feats if d[f"audit_applicable__{f}"].groupby(d["subsector"]).any().sum() == 1]
        within_const = [f for f in single
                        if d.loc[d[f"audit_applicable__{f}"], f].std(ddof=1) <= cfg.GATE["near_constant_std"]]
        rec.update({"rank": rank, "full_column_rank": rank == M.shape[1],
                    "condition_number_raw": float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf,
                    "condition_number_unit_length": float(svu[0] / svu[-1]) if svu[-1] > 0 else np.inf,
                    "condition_number_warning": bool(svu[-1] == 0 or svu[0] / svu[-1] > cfg.DIAG["condition_number_warning"]),
                    "max_vif": float(vif[worst]) if worst else np.nan, "max_vif_feature": worst,
                    "vif": "; ".join(f"{k}={v:.2f}" for k, v in vif.items()),
                    "single_subsector_features": ";".join(single), "n_single_subsector_features": len(single),
                    "single_subsector_features_constant_within": ";".join(within_const),
                    "unique_dates": int(d["month_end"].nunique()),
                    "obs_per_parameter": round(len(d) / M.shape[1], 2)})
        rows.append(rec)
    return pd.DataFrame(rows)


def diagnostic_scalers(sets: dict) -> dict:
    """Diagnostic-only control scalers, one per dataset (fitted on that dataset's rows).

    Used only to put the controls on the z scale of the other features for rank and
    condition-number diagnostics; never saved into a dataset. Estimation must refit a
    :class:`features.TrainingScaler` on each chronological fold's training rows.
    """
    out = {}
    for file, d in sets.items():
        if len(d) >= 2:
            out[file] = F.TrainingScaler(cfg.CONTROL_FEATURES).fit(d)
    out["common_primary"] = out.get(D.COMMON_PRIMARY_FILE)
    out["common_s11"] = out.get(D.COMMON_S11_FILE)
    return out


# --------------------------------------------------------------------------- #
# Point-in-time checks
# --------------------------------------------------------------------------- #
def pit_checks(res: dict, data: dict, issues) -> pd.DataFrame:
    """Look-ahead verification. Returns a table of checks (check, n_tested, n_violations, severity, detail)."""
    out = []
    end = pd.Timestamp(res["data_end"])

    def chk(name, n_tested, viol, severity="critical", detail="", note=""):
        n_v = int(viol)
        out.append({"check": name, "n_tested": int(n_tested), "n_violations": n_v,
                    "severity_if_violated": severity, "result": "pass" if n_v == 0 else "FAIL",
                    "detail": detail, "verification_limit": note})
        if n_v:
            issues.add(severity, f"pit_{name}", f"{n_v} of {n_tested} violations. {detail}", n=n_v)

    # inputs cut
    for k, v in data.items():
        if k.startswith("_") or k == "companies":
            continue
        for c in [c for c in v.columns if c in ("date", "month_end", "obs_date", "available_date")]:
            chk(f"input_{k}_{c}_within_data_end", v[c].notna().sum(), (v[c] > end).sum(),
                detail=f"{k}.{c} <= {end.date()}")
    m, long, prov = res["master"], res["features_long"], res["provenance"]
    chk("master_origins_in_dataset_periods", len(m),
        (~cfg.period_of(m["month_end"]).isin(cfg.DATASET_ORIGIN_PERIODS)).sum(),
        detail="master rows are analysis-period origins only")
    # features
    obs = prov[prov["status"].eq(F.OBSERVED)]
    av = pd.to_datetime(obs["max_source_available_date"])
    chk("feature_source_available_by_origin", av.notna().sum(), (av > obs["month_end"]).sum(),
        detail="latest contributor availability (z_available_date / available_date / pe_available_date / "
               "market_date) <= forecast month-end")
    chk("feature_source_availability_traced", len(obs), av.isna().sum(), severity="warning",
        detail="observed feature cells with a traced upstream availability date",
        note="cells without a traced date rely on the upstream panel's own availability check")
    chk("feature_read_from_same_month_end", len(long[long["status"].ne(F.INAPPLICABLE)]),
        (long["status"].ne(F.INAPPLICABLE) & (long["source_row_month_end"] != long["month_end"])).sum(),
        detail="every feature (incl. temporal) is read at the forecast month-end; no lag shift is applied")
    xs = prov[prov["source_column"].astype(str).str.startswith("xs__") & prov["status"].eq(F.OBSERVED)]
    chk("cross_subsector_quarter_not_after_origin", len(xs), (xs["observation_date"] > xs["month_end"]).sum(),
        detail="cross-subsector state is the latest calendar quarter-end on or before the month-end")
    ctl = long[long["feature"].isin(cfg.CONTROL_FEATURES) & long["status"].eq(F.OBSERVED)]
    w = pd.to_datetime(ctl["momentum_window_end_max"])
    chk("momentum_window_ends_by_origin", w.notna().sum(), (w > ctl["month_end"]).sum(),
        detail="company 3-month return windows end on or before the month-end")
    # standardization
    std = data["std_monthly"]
    z = std[std["z"].notna()]
    chk("upstream_z_available_by_month_end", len(z), (z["z_available_date"] > z["month_end"]).sum(),
        detail="standardized company signals: z_available_date <= month_end (expanding PIT standardization upstream)",
        note="the panel's series_z and z_ew are taken as published upstream; their expanding-window "
             "construction is verified by the upstream stage, not recomputed here")
    # returns / execution
    cr = res["company_returns"]
    c = cr[cr["return_status"].eq("complete")]
    chk("execution_after_formation", len(c), (c["execution_start"] <= c["formation_date"]).sum(),
        detail="execution close strictly after the month-end (information cutoff)")
    chk("holding_end_after_start", len(c), (c["execution_end"] <= c["execution_start"]).sum())
    ce = cr[cr["formation_eligible"]]
    chk("formation_eligibility_from_month_end_info", len(ce),
        (pd.to_datetime(ce["market_date"]) > ce["formation_date"]).sum(),
        detail="eligibility uses the last price on or before the month-end")
    wts = res["weights"]
    chk("no_weight_for_ineligible_company", len(wts), ((~wts["formation_eligible"]) & (wts["weight"] != 0)).sum(),
        detail="companies not listed / not priced at formation have zero weight (no future membership)")
    # targets
    tg = res["targets"]
    e = tg[tg["label_eligible"]]
    fe = e.merge(prov.groupby(["subsector", "month_end"])["max_source_available_date"].max().rename("feat_av").reset_index(),
                 on=["subsector", "month_end"], how="left")
    chk("forward_window_starts_after_origin", len(e), (e["forward_return_start_date"] <= e["month_end"]).sum(),
        detail="forward window starts at the first execution close after the origin")
    chk("forward_window_starts_after_feature_information", fe["feat_av"].notna().sum(),
        (fe["forward_return_start_date"] <= pd.to_datetime(fe["feat_av"])).sum())
    per = cfg.period_of(e["month_end"])
    pend = per.map(lambda p: cfg.PERIODS[p][1] if p in cfg.PERIODS else pd.NaT)
    chk("labels_realized_within_origin_period", len(e), (e["label_available_date"].to_numpy() > pend.to_numpy()).sum(),
        detail="no analysis label uses returns after the analysis end (2021-12-31)")
    chk("labels_realized_by_data_end", len(e), (e["label_available_date"] > end).sum())
    chk("no_labels_in_initialization_or_testing", len(e), (~per.isin(cfg.LABEL_ORIGIN_PERIODS)).sum())
    hp = e["holding_period_formations"].str.split(";")
    expect = e["month_end"].map(lambda t: [str((t + pd.offsets.MonthEnd(k)).date()) for k in range(cfg.HORIZON)])
    chk("label_formations_by_calendar", len(e), sum(a != b for a, b in zip(hp, expect)),
        detail="holding periods t, t+1, t+2 are looked up by calendar month-end, not row position")
    chk("no_missing_label_coded_zero", int((~tg["label_eligible"]).sum()),
        tg.loc[~tg["label_eligible"], "outperformance_target"].notna().sum(),
        detail="ineligible or incomplete windows carry no label")
    # temporal features never use the target subsector's own future
    tm = prov[prov["relationship_id"].notna() & prov["status"].eq(F.OBSERVED)]
    chk("temporal_source_not_target_subsector", len(tm), (tm["source_subsector"] == tm["subsector"]).sum(),
        detail="temporal features come from a different (source) subsector at the same month-end")
    chk("temporal_source_before_forward_window", len(tm),
        (pd.to_datetime(tm["max_source_available_date"]) > tm["month_end"]).sum())
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Gate
# --------------------------------------------------------------------------- #
def coverage_gate(m: pd.DataFrame, cov: pd.DataFrame, stats: pd.DataFrame, rank: pd.DataFrame,
                  pit: pd.DataFrame, issues) -> dict:
    need = int(cfg.GATE["min_complete_months_per_subsector_common_primary"])
    cp = m[m["eligible__common_primary"]]
    per = {}
    for s in cfg.SUBSECTORS:
        g = cp[cp["subsector"] == s]
        pos = int((g["outperformance_target"] == 1).sum())
        per[s] = {"complete_months": int(g["month_end"].nunique()), "positives": pos, "negatives": len(g) - pos,
                  "months_ok": int(g["month_end"].nunique()) >= need,
                  "both_classes": bool(0 < pos < len(g))}
    st = stats[(stats["sample"] == "common_primary") & (stats["n"] > 0)]
    const = st[st["constant"].fillna(True)][["feature", "subsector"]].to_dict("records")
    near = st[st["near_constant"].fillna(True) & ~st["constant"].fillna(True)][["feature", "subsector"]].to_dict("records")
    missing_feats = [f for f in cfg.MODELS["model_3"] if not ((st["feature"] == f) & (st["subsector"] == "pooled")).any()]
    pit_fail = pit[(pit["result"] == "FAIL") & (pit["severity_if_violated"] == "critical")]["check"].tolist()
    crit = [r["check"] for r in issues.criticals()]
    rk = rank.set_index("model")
    criteria = {
        "min_complete_months_per_subsector": {"threshold": need, "pass": all(v["months_ok"] for v in per.values()),
                                              "failing": [s for s, v in per.items() if not v["months_ok"]]},
        "both_classes_per_subsector": {"pass": all(v["both_classes"] for v in per.values()),
                                       "failing": [s for s, v in per.items() if not v["both_classes"]]},
        "applicable_features_nonconstant": {"pass": not const and not missing_feats, "constant": const,
                                            "unobserved_features": missing_feats, "near_constant_warning": near},
        "no_unresolved_critical_pit_issue": {"pass": not pit_fail and not crit, "failed_checks": pit_fail,
                                             "critical_issues": crit},
        "common_primary_design_full_rank": {"pass": bool(rk.loc["common_primary:model_3", "full_column_rank"])
                                            if "common_primary:model_3" in rk.index else False},
    }
    passed = all(v["pass"] for v in criteria.values())
    models = {}
    for r in cov.itertuples():
        models[r.model] = {"n_parameters": r.n_parameters, "complete_case_rows": r.complete_case_rows,
                           "unique_forecast_dates": r.unique_forecast_dates, "obs_per_parameter": r.obs_per_parameter,
                           "unique_dates_per_parameter": r.unique_dates_per_parameter,
                           "nonoverlapping_rows_min_phase": r.nonoverlapping_rows_min_phase,
                           "approx_independent_windows_per_parameter": r.approx_independent_windows_per_parameter,
                           "min_months_per_subsector": r.min_months_per_subsector}
    return {"gate": "forecasting dataset coverage gate (analysis period)", "passed": bool(passed),
            "status": "ready_for_researcher_review" if passed else "failed_stop_before_estimation",
            "criteria": criteria, "per_subsector_common_primary": per, "models": models,
            "single_subsector_features": {r.model: r.single_subsector_features for r in rank.itertuples()
                                          if isinstance(getattr(r, "single_subsector_features", None), str)},
            "serial_dependence_note": ("Consecutive monthly origins share two of three forward months, so labels "
                                       "overlap; the non-overlapping counts (one origin every 3 months) are a rough "
                                       "lower bound on independent windows. Quarterly features repeat across months, "
                                       "so distinct native observations are far fewer than rows."),
            "note": cfg.GATE.get("note", "")}


# --------------------------------------------------------------------------- #
# Review findings and recommendations (nothing is applied)
# --------------------------------------------------------------------------- #
def sole_cause_losses(m: pd.DataFrame, model: str = "model_3") -> pd.DataFrame:
    """Label-eligible rows that a single missing feature alone keeps out of ``model``."""
    feats = cfg.MODELS[model]
    lab = m[m["label_eligible"]]
    miss = pd.DataFrame({f: lab[f"{f}__status"].eq(F.MISSING) for f in feats})
    only = miss[miss.sum(axis=1) == 1]
    rows = []
    for f in feats:
        idx = only.index[only[f]]
        for s, n in lab.loc[idx, "subsector"].value_counts().items():
            rows.append({"model": model, "feature": f, "subsector": s, "rows_lost_only_to_feature": int(n)})
    return pd.DataFrame(rows, columns=["model", "feature", "subsector", "rows_lost_only_to_feature"])


def review(m: pd.DataFrame, res: dict, cov: pd.DataFrame, red: pd.DataFrame, rank: pd.DataFrame,
           stats: pd.DataFrame, gate: dict, issues) -> list[str]:
    """Log warnings and return plain-language recommendations for the researcher."""
    rec = []
    need = int(cfg.GATE["min_complete_months_per_subsector_common_primary"])
    per = gate["per_subsector_common_primary"]
    thin = {s: v["complete_months"] for s, v in per.items() if v["complete_months"] < need + 12}
    sole = sole_cause_losses(m)
    for s, n in sorted(thin.items(), key=lambda x: x[1]):
        top = sole[sole["subsector"] == s].sort_values("rows_lost_only_to_feature", ascending=False).head(1)
        why = (f"; the largest single-feature loss is {top['feature'].iloc[0]} "
               f"({int(top['rows_lost_only_to_feature'].iloc[0])} rows)") if len(top) else ""
        issues.add("warning", "thin_subsector_common_sample", f"{s}: {n} common-primary months (minimum {need}){why}",
                   n=n)
        rec.append(f"{s} has only {n} common-primary months (minimum {need}){why}. Decide before estimation "
                   "whether that is acceptable or whether to pre-register a sensitivity on the larger "
                   "Model 1 / traditional samples; the registry is not changed here.")
    mom = sole[sole["feature"] == "momentum_3m"]
    if len(mom):
        txt = ", ".join(f"{r.subsector} {r.rows_lost_only_to_feature}" for r in mom.itertuples())
        n = int(mom["rows_lost_only_to_feature"].sum())
        issues.add("warning", "momentum_flag_exclusion_cost",
                   f"{n} label-eligible rows leave Model 3 only because momentum_3m is missing ({txt})", n=n)
        rec.append(f"momentum_3m alone removes {n} label-eligible Model 3 rows ({txt}), mostly where the "
                   "registry excludes company windows containing a > 10-day trading gap (exchange holidays or "
                   "suspensions; see the traditional-control company audit) and the remaining companies fall "
                   "below the minimum. Consider whether holiday "
                   "gaps should be excluded (they are not stale prices); this is a registry decision.")
    hi = red[(red["sample"] == "common_primary") & (red["level"] == "high")]
    for r in hi.itertuples():
        issues.add("warning", "high_feature_correlation",
                   f"{r.feature_a} vs {r.feature_b} ({r.basis}, {r.subsectors}): max |r| = {r.max_abs:.2f}, n = {r.n}")
    if len(hi):
        pairs = "; ".join(f"{r.feature_a} / {r.feature_b} ({r.basis}, {r.subsectors}, |r| = {r.max_abs:.2f})"
                          for r in hi.itertuples())
        rec.append(f"High correlations: {pairs}. Keep the features as specified, but report coefficient "
                   "posterior correlations for these pairs and consider a pre-registered sensitivity that drops "
                   "one member; do not reinterpret either coefficient in isolation.")
    seg = hi[hi["feature_a"].isin(["supplier_equipment_growth"]) | hi["feature_b"].isin(["supplier_equipment_growth"])]
    if len(seg):
        rec.append("supplier_equipment_growth (equipment revenue growth, mapped to memory) moves closely with "
                   "memory's own within-subsector fundamentals in the jointly applicable rows, so Model 3's "
                   "incremental temporal information for memory may be hard to separate from Model 1 signals.")
    cp = rank[rank["model"] == "common_primary:model_3"]
    if len(cp) and bool(cp["condition_number_warning"].iloc[0]):
        issues.add("warning", "design_condition_number", f"common primary Model 3 condition number "
                   f"{cp['condition_number_unit_length'].iloc[0]:.1f}")
    single = set()
    for x in rank["single_subsector_features"].dropna():
        single |= {f for f in str(x).split(";") if f}
    if single:
        issues.add("info", "single_subsector_features", ", ".join(sorted(single)))
    near = gate["criteria"]["applicable_features_nonconstant"]["near_constant_warning"]
    for d in near:
        issues.add("warning", "near_constant_feature", f"{d['feature']} ({d['subsector']})")
    # recurring quarter-end gaps in the cross-subsector features (missing March quarter states)
    long = res["features_long"]
    xs_q = long[long["status"].eq(F.MISSING) & long["reason"].str.startswith("raw_spread_missing")].copy()
    xs_q["quarter"] = xs_q["reason"].str.split(":").str[1]
    if len(xs_q):
        lost = m["label_eligible"] & m["eligible__model_1"] & ~m["eligible__model_2"]
        lost_rows = m[lost].merge(xs_q[["subsector", "month_end", "quarter"]].drop_duplicates(["subsector", "month_end"]),
                                  on=["subsector", "month_end"])
        q = xs_q.groupby("quarter").size().sort_index()
        qtxt = ", ".join(f"{a} ({b} cells)" for a, b in q.items())
        issues.add("warning", "cross_subsector_quarter_gaps",
                   f"raw spread missing for quarters {qtxt}; {len(lost_rows)} label-eligible Model 1 rows are "
                   "lost to Model 2/3 by these quarters alone or with other gaps", n=len(lost_rows))
        rec.append(f"Cross-subsector spreads are missing for whole quarter states ({qtxt}). Upstream, the "
                   "March month-end subsector aggregates fall below minimum coverage because stale-data rules "
                   "exclude companies whose Q4/annual figures are not yet available, and a missing quarter "
                   "state is (correctly) never filled, so the spread stays missing for March-May. "
                   f"{len(lost_rows)} label-eligible Model 1 rows fall out of Model 2/3 in those months. Review "
                   "the upstream staleness threshold against annual-report lags; nothing is changed here.")
    k = cov.set_index("model")
    rec.append("Labels overlap (3-month windows, monthly origins) and quarterly features repeat: use "
               "chronological folds with at least a 3-month embargo between training labels and the next "
               "origin, and report effective sample sizes, not row counts "
               f"(common primary: {k.loc['common_primary', 'complete_case_rows']} rows, "
               f"{k.loc['common_primary', 'nonoverlapping_rows_min_phase']} non-overlapping).")
    rec.append("Fit forecasting.features.TrainingScaler on each fold's training rows only (controls); its "
               "check_usable_for() refuses an origin earlier than the information it was fitted on.")
    rec.append("Review the execution interpretation (exchange-closure exception and short-halt execution) in "
               "section 1 and the incomplete benchmark months in section 2 before estimation.")
    return rec
