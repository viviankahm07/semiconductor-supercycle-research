"""Registry, coverage / dominance diagnostics and validation (Section 2.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering.common import Issues, assign_period
from signal_engineering.within_subsector import config
from signal_engineering.within_subsector.catalog import SPECS, monthly_spec
from signal_engineering.within_subsector.quarterly import STATUS_OK

TOL = 1e-9
ANALYSIS = "analysis"


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def registry(selections: dict, q: pd.DataFrame, m: pd.DataFrame, consumers: dict[tuple[str, str], list[str]]) -> pd.DataFrame:
    rows = []
    for group, sel in selections.items():
        for freq, items, data, date in (("quarterly", sel.quarterly, q, "obs_date"),
                                        ("monthly", sel.monthly, m, "month_end")):
            for name, roles in sorted(items.items()):
                if freq == "quarterly":
                    sp = SPECS[name]
                    fam, kind, formula, rule, units = sp.family, sp.kind, sp.formula, sp.rule, sp.units
                    comps = ", ".join(sp.components)
                else:
                    ms = monthly_spec(name)
                    fam, kind, formula, rule, units = ms.family, ms.method, ms.rule, ms.rule, ms.units
                    comps = ms.column
                d = data[(data["subsector"] == group) & (data["signal"] == name)]
                cov = {}
                for p in config.PERIODS:
                    dp = d[d["research_period"] == p]
                    cov[f"n_obs_{p}"] = len(dp)
                    cov[f"n_valid_{p}"] = int(dp["value"].notna().sum())
                v = d[d["value"].notna()]
                dec = sel.decisions.get(name, "")
                rows.append({
                    "subsector": group, "signal": name, "frequency": freq, "family": fam, "aggregation_kind": kind,
                    "formula": formula, "aggregation_rule": rule, "units": units, "company_inputs": comps,
                    "company_level_counterpart": name if name in sel.decisions or group != config.COMBINED else "",
                    "researcher_company_decision": dec,
                    "selection_basis": "; ".join(roles),
                    "dependency_only": ("retained_company_signal" not in roles and "control" not in roles),
                    "cross_subsector_consumers": "; ".join(consumers.get((group, name), [])),
                    **cov,
                    "first_valid": v[date].min() if len(v) else pd.NaT,
                    "last_valid": v[date].max() if len(v) else pd.NaT,
                    "coverage_rule": f"min {config.MIN_CONSTITUENTS} valid and {config.MIN_COVERAGE_FRACTION:.4f} of "
                                     "eligible constituents (2.3)",
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Coverage and dominance
# --------------------------------------------------------------------------- #
def coverage_summary(q: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for freq, d, date in (("quarterly", q, "obs_date"), ("monthly", m, "month_end")):
        for (sub, sig, per), g in d.groupby(["subsector", "signal", "research_period"], sort=True):
            v = g[g["value"].notna()]
            fl = g["flags"].fillna("")
            rows.append({
                "frequency": freq, "subsector": sub, "signal": sig, "family": g["family"].iat[0],
                "research_period": per, "n_obs": len(g), "n_valid": len(v),
                "first_valid": v[date].min() if len(v) else pd.NaT, "last_valid": v[date].max() if len(v) else pd.NaT,
                "mean_eligible": g["n_eligible"].mean(), "mean_valid_constituents": v["n_valid"].mean() if len(v) else np.nan,
                "mean_coverage_fraction": v["coverage_fraction"].mean() if len(v) else np.nan,
                "n_insufficient_coverage": int((~g["coverage_sufficient"].astype(bool)).sum()),
                "n_missing_due_to_stale": int(fl.str.contains("due_to_stale", regex=False).sum()),
                "n_constituent_set_changed": int(g["constituent_set_changed"].astype(bool).sum()),
                "n_dominant_constituent": int(fl.str.contains("dominant_constituent", regex=False).sum()),
                "max_dominance_share": g["dominance_share"].max() if "dominance_share" in g else np.nan,
            })
    return pd.DataFrame(rows)


def dominance_summary(q: pd.DataFrame) -> pd.DataFrame:
    d = q[q["value"].notna() & q["dominance_share"].notna()]
    rows = []
    for (sub, sig, per), g in d.groupby(["subsector", "signal", "research_period"], sort=True):
        top = g["dominant_constituent"].value_counts()
        rows.append({"subsector": sub, "signal": sig, "research_period": per, "n_valid": len(g),
                     "mean_dominance_share": g["dominance_share"].mean(), "max_dominance_share": g["dominance_share"].max(),
                     "most_frequent_dominant": top.index[0], "share_of_obs_most_frequent": top.iloc[0] / len(g),
                     "n_above_threshold": int((g["dominance_share"] > config.DOMINANCE_FLAG_SHARE).sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate(q: pd.DataFrame, m: pd.DataFrame, snaps: pd.DataFrame, companies: pd.DataFrame, selections: dict,
             required: dict[str, set[str]], issues: Issues) -> None:
    sub_of = companies.set_index("ric")["subsector"]
    mfg = set(companies.loc[companies["subsector"].isin(config.MANUFACTURING_SUBSECTORS), "ric"])
    for freq, d, date in (("quarterly", q, "obs_date"), ("monthly", m, "month_end")):
        key = [date, "subsector", "signal"]
        if d.duplicated(key).any():
            issues.add("critical", f"{freq}_duplicates", "duplicate (date, subsector, signal) rows")
        v = d["value"].notna()
        if d.loc[v, "available_date"].isna().any() or (d.loc[v, "available_date"] > d.loc[v, date]).any():
            issues.add("critical", f"{freq}_point_in_time", "value without availability or available after its date")
        bad = v & ~d["coverage_sufficient"].astype(bool)
        if bad.any():
            issues.add("critical", f"{freq}_coverage_rule", "value present despite insufficient coverage", n=int(bad.sum()))
        low = v & ((d["n_valid"] < config.MIN_CONSTITUENTS)
                   | (d["coverage_fraction"] < config.MIN_COVERAGE_FRACTION - config.COVERAGE_TOLERANCE))
        if low.any() and not config.MIN_COVERAGE_OVERRIDES:
            issues.add("critical", f"{freq}_coverage_threshold", "valid value below the 2.3 baseline", n=int(low.sum()))
        if (d["research_period"] != assign_period(d[date])).any():
            issues.add("critical", f"{freq}_research_period", "research period label does not match the date")
        # Constituent identities belong to the group.
        for _, r in d.loc[v, ["subsector", "constituents"]].drop_duplicates().iterrows():
            rics = [c.split("@")[0] for c in str(r["constituents"]).split(";") if c]
            if len(rics) != len(set(rics)):
                issues.add("critical", f"{freq}_double_count", f"company counted twice in {r['subsector']}")
            allowed = mfg if r["subsector"] == config.COMBINED else set(sub_of[sub_of == r["subsector"]].index)
            if not set(rics) <= allowed:
                issues.add("critical", f"{freq}_membership", f"constituent outside {r['subsector']}: "
                           f"{sorted(set(rics) - allowed)}")
        issues.add("info", f"{freq}_rows", f"{len(d)} rows, {int(v.sum())} valid values", n=len(d))

    # Reconciliation: recompute every quarterly value from the constituent snapshots.
    ok = snaps[(snaps["status"] == STATUS_OK) & snaps["eligible"]]
    n_checked = n_bad = 0
    for (sig,), s in ok.groupby(["signal"]):
        spec = SPECS[sig]
        rows = q[(q["signal"] == sig) & q["value"].notna()]
        for sub, rq in rows.groupby("subsector"):
            uni = mfg if sub == config.COMBINED else set(sub_of[sub_of == sub].index)
            ss = s[s["ric"].isin(uni)].groupby("obs_date")[spec.components].sum()
            for obs, val in zip(rq["obs_date"], rq["value"]):
                sums = ss.loc[obs].to_dict()
                exp, _ = spec.fn(sums)
                n_checked += 1
                if not np.isclose(exp, val, rtol=1e-12, atol=1e-12):
                    n_bad += 1
    if n_bad:
        issues.add("critical", "reconciliation", f"{n_bad} of {n_checked} aggregate values do not reconcile with "
                   "their constituent sums")
    else:
        issues.add("info", "reconciliation", f"{n_checked} quarterly aggregate values reconcile exactly with "
                   "constituent monetary sums and ratios", n=n_checked)
    # Matched sets: every contributor has every component (no zero-filled component).
    for sig, s in ok.groupby("signal"):
        if s[SPECS[sig].components].isna().any(axis=None):
            issues.add("critical", "matched_set", "a contributing company lacks a required component", signal=sig)
    if (ok["available_date"] > ok["obs_date"]).any():
        issues.add("critical", "constituent_point_in_time", "constituent observation available after obs date")
    # Section 3 inputs produced.
    for sub, names in required.items():
        have = set(q.loc[q["subsector"] == sub, "signal"])
        miss = names - have
        if miss:
            issues.add("critical", "section3_inputs", f"{sub}: Section 3 inputs not produced: {sorted(miss)}")
    issues.add("info", "section3_inputs", "every Section 3 input produced: " +
               "; ".join(f"{k}: {len(v)}" for k, v in sorted(required.items())))
    # Deprioritized company signals kept because Section 3 needs them (2.3: retain dependencies).
    kept = [f"{g}.{n}" for g, sel in selections.items() for n, roles in sel.quarterly.items()
            if "section3_dependency" in roles and sel.decisions.get(n) == "Deprioritize"]
    if kept:
        issues.add("info", "deprioritized_dependencies", "deprioritized company-level signals kept as Section 3 "
                   "dependencies: " + ", ".join(sorted(kept)), n=len(kept))
    unexplored = [f"{g}.{n}" for g, sel in selections.items() if g != config.COMBINED
                  for n, roles in sel.quarterly.items()
                  if "section3_dependency" in roles and n not in sel.decisions]
    if unexplored:
        issues.add("warning", "unexplored_dependencies", "Section 3 dependencies whose company-level signal was not "
                   "reviewed in the subsector exploratory document: " + ", ".join(sorted(unexplored)), n=len(unexplored))


def stale_impact(q: pd.DataFrame, issues: Issues) -> None:
    hit = q[q["flags"].str.contains("due_to_stale", regex=False)]
    if len(hit):
        by = hit.groupby(["subsector", "signal"])["obs_date"].apply(lambda d: ",".join(d.dt.strftime("%Y-%m")))
        issues.add("warning", "stale_exclusion_impact",
                   f"{len(hit)} quarterly aggregates missing only because stale (>{config.STALE_DAYS}d) constituents "
                   "were excluded (WS-A05/CS-U08): " + "; ".join(f"{a}.{b}: {v}" for (a, b), v in by.items()),
                   n=len(hit))
