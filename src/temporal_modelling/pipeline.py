"""Run every registered analysis for a set of relationships (no file writing here)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from signal_engineering.common import Issues
from temporal_modelling import aggregation_comparison as AG
from temporal_modelling import alignment as A
from temporal_modelling import config as cfg
from temporal_modelling import diagnostics as D
from temporal_modelling import incremental_information as INC
from temporal_modelling import lead_lag as LL
from temporal_modelling import mechanical_dependence as MD
from temporal_modelling import rolling as RO
from temporal_modelling import sensitivity as SE

log = logging.getLogger("temporal")
METHODS = list(cfg.METHODS)
REVERSE_METHODS = [cfg.PRIMARY_METHOD, cfg.ROBUSTNESS_METHOD]


def select(registry: dict, core_only=False, ids=None, categories=None) -> list[dict]:
    rels = registry["relationships"]
    if core_only:
        rels = [r for r in rels if r["priority"] == "core"]
    if ids:
        rels = [r for r in rels if r["id"] in set(ids)]
    if categories:
        rels = [r for r in rels if r["category"] in set(categories)]
    return rels


def validate_registry(registry: dict, data: dict, issues: Issues) -> None:
    rels = registry["relationships"]
    ids = [r["id"] for r in rels]
    if len(ids) != len(set(ids)):
        issues.add("critical", "registry_duplicate_ids", "relationship ids are not unique")
    expected = {"within_subsector": 13, "demand_transmission": 9, "supply_capacity_transmission": 11,
                "cross_subsector_imbalance": 19}
    got = pd.Series([r["category"] for r in rels]).value_counts().to_dict()
    for c, n in expected.items():
        if got.get(c, 0) != n:
            issues.add("warning", "registry_category_count", f"{c}: {got.get(c, 0)} relationships (expected {n})")
    if sum(r["priority"] == "core" for r in rels) != 14:
        issues.add("warning", "registry_core_count", "core relationships != 14")
    cols_e, cols_m = set(data["panel_equal"].columns), set(data["panel_mcap"].columns)
    for r in rels:
        for role in ("source", "target"):
            s = r[role]
            pc = s.get("panel_columns")
            if pc:
                for m, col in pc.items():
                    if col not in (cols_e if m == "equal_weighted" else cols_m):
                        issues.add("critical", "registry_column_missing", f"{r['id']} {role}: {col}", signal=r["id"])
            elif s.get("panel_column") and s["panel_column"] not in cols_e:
                issues.add("critical", "registry_column_missing", f"{r['id']} {role}: {s['panel_column']}",
                           signal=r["id"])
            if s.get("selection_status") not in (None, "Retain"):
                issues.add("critical", "registry_non_retained_signal", f"{r['id']} {role} {s['signal']}",
                           signal=r["id"])
        if r["frequency_alignment"] not in cfg.ALIGNMENT:
            issues.add("critical", "registry_alignment", f"{r['id']}: {r['frequency_alignment']}", signal=r["id"])
        grid = cfg.LAG_GRIDS[r["frequency_alignment"]]["lags"]
        if list(r["candidate_lags"]) != list(grid):
            issues.add("warning", "registry_lag_grid", f"{r['id']}: {r['candidate_lags']} vs grid {grid}",
                       signal=r["id"])
        if r["economic_prior_lag"] not in r["candidate_lags"]:
            issues.add("critical", "registry_prior_lag", f"{r['id']}: prior lag not in grid", signal=r["id"])
        for dep in r.get("input_dependencies") or []:
            issues.add("info", "unreviewed_or_deprioritized_input",
                       f"{r['id']}: {dep['input']} ({dep['standalone_decision']}) used only inside the retained "
                       f"spread", signal=r["id"])


def validate_aggregates(data: dict, rels: list[dict], issues: Issues) -> None:
    """The panel values equal the approved aggregation rule applied to the contributors."""
    seen = set()
    for r in rels:
        for role in ("source", "target"):
            s = r[role]
            if s["level"] != "within_subsector":
                continue
            for m in METHODS:
                key = (s["subsector"], s["signal"], m)
                if key in seen:
                    continue
                seen.add(key)
                c = A._contributors(data, s["subsector"], s["signal"], m)
                rec = A.recompute_values(c, m)
                pan = A._panel_values(data, s["subsector"], s["signal"], m)
                j = pd.concat([rec.rename("r"), pan.rename("p")], axis=1).dropna()
                diff = (j["r"] - j["p"]).abs().max() if not j.empty else 0.0
                if diff > 1e-8:
                    issues.add("critical", "aggregate_recompute_mismatch", f"{key}: max |diff| {diff:.2e}",
                               signal=s["signal"])
    mc = data["contrib"][data["contrib"]["w_marketcap"].notna()]
    bad = mc["market_cap_age_days"].lt(0) | mc["market_cap_age_days"].gt(cfg.AGG["aggregation"]["market_cap_max_age_days"])
    if bad.any():
        issues.add("critical", "market_cap_not_observable", f"{int(bad.sum())} weights", n=int(bad.sum()))
    nl = data["contrib"]["is_listed"].eq(False)
    if nl.any():
        issues.add("critical", "pre_listing_contributor", f"{int(nl.sum())} contributor rows not listed",
                   n=int(nl.sum()))
    late = data["contrib"]["z_available_date"] > data["contrib"]["month_end"]
    if late.any():
        issues.add("critical", "contributor_information_after_month_end", f"{int(late.sum())} rows")


def _tag(rows, rel, **kw):
    for r in rows:
        r.setdefault("category", rel["category"])
        r.setdefault("priority", rel["priority"])
        r.update(kw)
    return rows


def _aligned(pairs: pd.DataFrame, rel: dict, method: str, variant: str, direction: str) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame()
    p = pairs[[c for c in A.PAIR_COLS if c in pairs]].copy()
    p.insert(0, "relationship_id", rel["id"])
    p.insert(1, "category", rel["category"])
    p.insert(2, "priority", rel["priority"])
    p.insert(3, "direction", direction)
    p.insert(4, "method", method)
    p.insert(5, "variant", variant)
    p["lag_units"] = rel["lag_units"]
    p["alignment"] = rel["frequency_alignment"]
    p["research_period"] = "analysis"
    if direction == "forward":
        p["source_signal"], p["target_signal"] = rel["source_signal"], rel["target_signal"]
    else:
        p["source_signal"], p["target_signal"] = rel["target_signal"], rel["source_signal"]
    return p


def evaluate(data: dict, rels: list[dict], issues: Issues, bootstrap: bool = True) -> dict[str, pd.DataFrame]:
    out: dict[str, list] = {k: [] for k in ("lead_lag", "common", "rolling", "rolling_summary", "regression",
                                            "chrono", "forecasts", "mechanical", "agg", "concentration",
                                            "sensitivity", "granger", "aligned", "coverage", "skips", "series")}
    for rel in rels:
        rid = rel["id"]
        log.info("%s  %s -> %s (%s, prior lag %s)", rid, rel["source_signal"], rel["target_signal"],
                 rel["frequency_alignment"], rel["economic_prior_lag"])
        freq = cfg.EFFECTIVE_FREQ[rel["frequency_alignment"]]
        unit = cfg.ALIGNMENT[rel["frequency_alignment"]][2]
        k0 = rel["economic_prior_lag"]
        variant = rel["source_variant"]
        prior_pairs = {}
        frames = {}
        for m in METHODS:
            S = A.side_frame(data, rel, "source", m)
            Y = A.side_frame(data, rel, "target", m)
            frames[m] = (S, Y)
            if m != "matched_equal_weighted":
                for role, fr in (("source", S), ("target", Y)):
                    if fr.empty:
                        continue
                    f = fr.dropna(subset=["value"])
                    f = f[A.in_analysis(f["date"]) & A.in_analysis(f["info_date"])]
                    out["series"].append(pd.DataFrame({
                        "relationship_id": rid, "role": role, "method": m, "date": f["date"].to_numpy(),
                        "info_date": f["info_date"].to_numpy(), "value": f["value"].astype(float).to_numpy(),
                        "is_new": f["is_new"].astype(bool).to_numpy(), "n_contrib": f["n_contrib"].to_numpy()}))
            rows, pbl = LL.profile(rel, S, Y, m, variant, "forward", bootstrap)
            for r in rows:
                r["is_primary_variant"] = True
            out["lead_lag"] += _tag(rows, rel)
            for lag, p in pbl.items():
                D.validate_pairs(issues, rid, p, f"{m} lag {lag}")
                out["aligned"].append(_aligned(p, rel, m, variant, "forward"))
            out["common"] += _tag(LL.common_sample(rel, pbl, m, variant), rel)
            prior_pairs[m] = pbl.get(k0, pd.DataFrame(columns=A.PAIR_COLS))
            if rel["priority"] == "core" and m in REVERSE_METHODS:
                rrows, rpbl = LL.profile(rel, S, Y, m, variant, "reverse", bootstrap)
                for r in rrows:
                    r["is_primary_variant"] = True
                out["lead_lag"] += _tag(rrows, rel)
                for lag, p in rpbl.items():
                    if lag != 0:
                        D.validate_pairs(issues, rid, p, f"{m} reverse lag {lag}")
                        out["aligned"].append(_aligned(p, rel, m, variant, "reverse"))
            # rolling at the predetermined lag
            win = RO.rolling(prior_pairs[m], freq)
            if not win.empty:
                win.insert(0, "relationship_id", rid)
                win.insert(1, "method", m)
                win.insert(2, "lag", k0)
                out["rolling"].append(win)
            summ = RO.summarize(win, rel["expected_direction"])
            out["rolling_summary"] += _tag([{"relationship_id": rid, "method": m, "lag": k0,
                                             "expected_direction": rel["expected_direction"], **summ}], rel)
            if summ["stability"] == "insufficient_windows":
                out["skips"].append({"relationship_id": rid, "analysis": "rolling", "method": m,
                                     "reason": f"fewer than {cfg.EVIDENCE_RULES['min_rolling_windows']} windows with "
                                               f">= {cfg.ROLLING[freq]['min_pairs']} pairs"})
            # regressions at every eligible grid lag
            eligible = [r["lag"] for r in rows if r.get("eligible")]
            controls = {}
            for c in rel.get("controls", []):
                if c == "target_own_lag":
                    continue
                cf = A.control_frame(data, rel, c, m)
                name = "ctrl_" + c.split(" (")[0].replace(".", "__")
                if cf.empty:
                    issues.add("warning", "control_unavailable", f"{rid}: {c} ({m})", signal=rid)
                    continue
                controls[name] = cf
            regs = INC.regressions(rel, S, Y, m, variant, eligible, controls)
            out["regression"] += _tag(regs, rel)
            if not any(r["lag"] == k0 and r["model"].startswith("augmented") and "adj_r2" in r for r in regs):
                out["skips"].append({"relationship_id": rid, "analysis": "regression", "method": m,
                                     "reason": "insufficient observations at the predetermined lag"})
            ch, fc = INC.chronological(rel, S, Y, m, variant, k0)
            out["chrono"] += _tag([ch], rel)
            if not fc.empty:
                out["forecasts"].append(fc)
            if "skip_reason" in ch:
                out["skips"].append({"relationship_id": rid, "analysis": "chronological", "method": m,
                                     "reason": ch["skip_reason"]})
            if m != "matched_equal_weighted":
                mech = MD.analyse(rel, S, Y, m, eligible)
                out["mechanical"] += _tag(mech, rel)
                out["granger"] += _tag(D.granger(rel, S, Y, m), rel)
            # coverage
            sv = S.dropna(subset=["value"]) if not S.empty else S
            tv = Y.dropna(subset=["value"]) if not Y.empty else Y
            sa = sv[A.in_analysis(sv["date"])] if not sv.empty else sv
            ta = tv[A.in_analysis(tv["date"])] if not tv.empty else tv
            cov = {"relationship_id": rid, "method": m, "alignment": rel["frequency_alignment"],
                   "source_obs_analysis": len(sa), "source_distinct_analysis": int(sa["is_new"].astype(bool).sum()) if len(sa) else 0,
                   "source_first": sa["date"].min() if len(sa) else pd.NaT, "source_last": sa["date"].max() if len(sa) else pd.NaT,
                   "target_obs_analysis": len(ta), "target_distinct_analysis": int(ta["is_new"].astype(bool).sum()) if len(ta) else 0,
                   "target_first": ta["date"].min() if len(ta) else pd.NaT, "target_last": ta["date"].max() if len(ta) else pd.NaT,
                   "prior_lag": k0, "pairs_prior_lag": len(prior_pairs[m]),
                   "pairs_by_lag": ";".join(f"{r['lag']}:{r['n_pairs']}" for r in rows)}
            if rel["frequency_alignment"] == "QM":
                cov["qm_monthly_pairs_pooled_lags"] = int(sum(r["n_pairs"] for r in rows))
                cov["qm_distinct_source_releases"] = int(pd.concat([p["source_ref_date"] for p in pbl.values()
                                                                    if not p.empty]).nunique()) if pbl else 0
            if rel["frequency_alignment"] == "MQ" and len(sa):
                cov["mq_quarters_with_3_months"] = int((sa.get("n_months", pd.Series(dtype=float)) == 3).sum())
            out["coverage"] += _tag([cov], rel)
        # aggregation comparison
        out["agg"] += _tag(AG.compare(rel, prior_pairs), rel)
        for m in (cfg.PRIMARY_METHOD, cfg.ROBUSTNESS_METHOD):
            p = prior_pairs[m]
            for role, col in (("target", "target_ref_date"), ("source", "source_ref_date")):
                conc = AG.concentration(data, rel[role], p[col].unique() if not p.empty else [])
                if conc:
                    out["concentration"] += _tag([{"relationship_id": rid, "method": m, "side": role,
                                                    "subsector": rel[role]["subsector"],
                                                    "signal": rel[role]["signal"], **conc}], rel)
        # sensitivity (primary method) and leave-one-company-out (core, EW and MCW)
        ew_row = next((r for r in out["lead_lag"] if r["relationship_id"] == rid and r["method"] == cfg.PRIMARY_METHOD
                       and r["direction"] == "forward" and r["lag"] == k0), {})
        base = ew_row.get("pearson", np.nan)
        out["sensitivity"] += _tag(SE.run(data, rel, prior_pairs[cfg.PRIMARY_METHOD], base), rel)
        if rel["priority"] == "core":
            for m in (cfg.PRIMARY_METHOD, cfg.ROBUSTNESS_METHOD):
                mrow = next((r for r in out["lead_lag"] if r["relationship_id"] == rid and r["method"] == m
                             and r["direction"] == "forward" and r["lag"] == k0), {})
                out["sensitivity"] += _tag(AG.leave_one_company_out(data, rel, m, mrow.get("pearson", np.nan)), rel)
        if not ew_row.get("eligible"):
            out["skips"].append({"relationship_id": rid, "analysis": "relationship (predetermined lag, primary "
                                 "method)", "method": cfg.PRIMARY_METHOD,
                                 "reason": ew_row.get("skip_reason", "no pairs")})
    res = {}
    for k, v in out.items():
        if k in ("rolling", "forecasts", "aligned", "series"):
            v = [x for x in v if x is not None and not x.empty]
            res[k] = pd.concat(v, ignore_index=True) if v else pd.DataFrame()
        else:
            res[k] = pd.DataFrame(v)
    res["sensitivity"] = SE.finalize(res["sensitivity"].to_dict("records"))
    if not res["lead_lag"].empty:
        res["lead_lag"] = D.apply_multiple_testing(res["lead_lag"], {r["id"] for r in rels if r["priority"] == "core"})
    return res
