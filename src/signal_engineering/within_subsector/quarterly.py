"""Quarterly within-subsector aggregation (Sections 2.1-2.3).

For every calendar quarter-end observation date t, subsector A and spec:

1. Temporal alignment (shared with Section 3, ``cross_subsector.timeline``):
   each company contributes its NEWEST fiscal period whose components were
   all available by t (latest-known state; a late older period never
   replaces a newer one; a newer period with a missing component is used as
   missing, never replaced by an older value); nothing older than 200 days
   is carried forward; information older than 135 days is stale (excluded).
2. Eligibility C_(A,t): companies that have entered the observable universe
   by t and structurally report the metric (WS-A03).
3. Valid matched set V/M_(A,t): eligible, fresh, every component valid. The
   value is a function of component SUMS over that one set, so growth,
   acceleration and ratio changes always compare the same companies.
4. Coverage (2.3): at least MIN_CONSTITUENTS valid companies and at least
   MIN_COVERAGE_FRACTION of eligible constituents; otherwise missing and
   flagged. Missing values are never zero-filled.
5. Availability = latest availability of every contributing component.

Lineage per row: eligible / valid / not-yet-observable counts, coverage,
contributing companies with fiscal period ends, reporting ages, constituent
changes, repeat signature, dominance (largest share of the nonnegative
monetary component) and supplementary median / breadth / cross-company
dispersion of the per-company counterpart (diagnostic, 2.1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering.common import FLAG_SEP
from signal_engineering.cross_subsector.timeline import company_snapshots
from signal_engineering.within_subsector import config
from signal_engineering.within_subsector.catalog import SPECS, Spec
from signal_engineering.within_subsector.records import comp_var, spec_availability

METHOD = "section2_matched_aggregate"

ROW_COLUMNS = [
    "obs_date", "subsector", "signal", "family", "kind", "value", "available_date", "units", "flags",
    "n_eligible", "n_valid", "n_not_yet_observable", "n_structurally_ineligible", "coverage_fraction",
    "coverage_sufficient", "constituents", "constituent_set_changed", "is_repeat_observation",
    "new_information_count", "n_stale_excluded", "n_missing_component", "max_info_age_days", "mean_info_age_days",
    "max_period_age_days", "reporting_period_spread_days", "dominance_share", "dominant_constituent",
    "cw_median", "cw_breadth_positive", "cw_dispersion", "component_sums", "aggregation_method",
]

STATUS_OK = "ok"


def coverage_rule(group: str) -> tuple[int, float]:
    return config.MIN_COVERAGE_OVERRIDES.get(group, (config.MIN_CONSTITUENTS, config.MIN_COVERAGE_FRACTION))


def snapshots(rec: pd.DataFrame, spec: Spec, timeline: pd.DatetimeIndex, companies: pd.DataFrame,
              entry: pd.Series, unavailable: dict[str, set[str]]) -> pd.DataFrame:
    """As-of company observations for one spec (every obs_date x company, with status)."""
    cols = spec.components
    r = rec[["ric", "fiscal_period_end", "fiscal_year", "fiscal_quarter", *cols]].copy()
    r["_av"] = spec_availability(rec, cols)
    r = r.rename(columns={"fiscal_year": "_keep_fiscal_year", "fiscal_quarter": "_keep_fiscal_quarter"})
    s = company_snapshots(r, timeline, companies, cols, avail_col="_av")
    s = s.rename(columns={"_keep_fiscal_year": "fiscal_year", "_keep_fiscal_quarter": "fiscal_quarter"})
    vars_needed = {comp_var(cmp) for cmp in cols}
    struct = s["ric"].map(lambda ric: bool(vars_needed & unavailable.get(ric, set())))
    observable = s["ric"].map(entry) <= s["obs_date"]
    s["eligible"] = observable & ~struct
    s["not_yet_observable"] = ~observable & ~struct
    s["structurally_ineligible"] = struct
    complete = s[cols].notna().all(axis=1)
    s["status"] = np.select(
        [struct, ~observable, s["available_date"].isna(), s["stale"] & config.EXCLUDE_STALE, ~complete],
        ["structurally_ineligible", "not_yet_observable", "no_observation_within_max_age", "stale_excluded",
         "missing_component"], default=STATUS_OK)
    s["signal"] = spec.name
    return s


def aggregate(snap: pd.DataFrame, spec: Spec, group: str, universe: list[str],
              member_groups: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Aggregate one spec for one group (a subsector, or combined manufacturing with per-member coverage)."""
    min_n, min_frac = coverage_rule(group)
    s = snap[snap["ric"].isin(universe)]
    rows, prev_set, seen, prev_periods = [], None, set(), {}
    for obs, g in s.groupby("obs_date", sort=True):
        elig = g[g["eligible"]]
        ok = elig[elig["status"] == STATUS_OK]
        n_el, n = len(elig), len(ok)
        frac = n / n_el if n_el else 0.0
        flags = []
        sufficient = _sufficient(n, n_el, min_n, min_frac)
        if n_el < min_n:
            flags.append("insufficient_eligible_constituents")
        if member_groups:                 # combined manufacturing: every member subsector must be covered
            for mg, mu in member_groups.items():
                e_m = elig[elig["ric"].isin(mu)]
                n_m = int((e_m["status"] == STATUS_OK).sum())
                mn, mf = coverage_rule(mg)
                if not _sufficient(n_m, len(e_m), mn, mf):
                    sufficient = False
                    flags.append(f"insufficient_coverage:{mg}")
                    n_st = int((e_m["status"] == "stale_excluded").sum())
                    if n_st and _sufficient(n_m + n_st, len(e_m), mn, mf):
                        flags.append(f"insufficient_coverage_due_to_stale:{mg}")
        n_stale = int((elig["status"] == "stale_excluded").sum())
        if not sufficient:
            flags.append("insufficient_coverage")
            if n_stale and _sufficient(n + n_stale, n_el, min_n, min_frac) and not member_groups:
                flags.append("insufficient_coverage_due_to_stale")
        sums = {cmp: float(ok[cmp].sum()) for cmp in spec.components} if n else {}
        value = np.nan
        if sufficient and n:
            value, vflag = spec.fn(sums)
            if vflag:
                flags.append(vflag)
            if not np.isfinite(value):
                value = np.nan
        rics = frozenset(ok["ric"])
        signature = frozenset(zip(ok["ric"], ok["fiscal_period_end"]))
        changed = prev_set is not None and rics != prev_set
        if changed:
            flags.append("constituent_set_changed")
        if n_stale:
            flags.append(f"stale_constituent_excluded:{n_stale}")
        n_missing = int((elig["status"].isin(["missing_component", "no_observation_within_max_age"])).sum())
        if n_missing:
            flags.append(f"missing_constituent:{n_missing}")
        n_rep = int(ok["repeated_snapshot"].sum())
        if n_rep:
            flags.append(f"repeated_constituent_snapshot:{n_rep}")
        spread = (ok["fiscal_period_end"].max() - ok["fiscal_period_end"].min()).days if n else np.nan
        if n and spread > config.REPORTING_PERIOD_SPREAD_FLAG_DAYS:
            flags.append("mixed_reporting_periods")
        dom, dom_ric = np.nan, ""
        if n and spec.dominance_component:
            x = ok[spec.dominance_component]
            if (x >= 0).all() and x.sum() > 0:
                share = x / x.sum()
                dom, dom_ric = float(share.max()), ok.loc[share.idxmax(), "ric"]
                if dom > config.DOMINANCE_FLAG_SHARE:
                    flags.append("dominant_constituent")
        med = brd = dsp = np.nan
        if n and spec.company_fn is not None:
            cv = np.array([spec.company_fn(r) for r in ok[spec.components].to_dict("records")], dtype=float)
            cv = cv[np.isfinite(cv)]
            if len(cv):
                med = float(np.median(cv))
                brd = float((cv > 0).mean()) if spec.signed else np.nan
                dsp = float(cv.std(ddof=1)) if len(cv) >= 2 else np.nan
        is_repeat = bool(n) and signature in seen
        if n:
            seen.add(signature)
        new_info = int(sum(prev_periods.get(r) != p for r, p in zip(ok["ric"], ok["fiscal_period_end"])))
        rows.append({
            "obs_date": obs, "subsector": group, "signal": spec.name, "family": spec.family, "kind": spec.kind,
            "value": value, "available_date": ok["available_date"].max() if not np.isnan(value) else pd.NaT,
            "units": spec.units, "flags": FLAG_SEP.join(flags),
            "n_eligible": n_el, "n_valid": n, "n_not_yet_observable": int(g["not_yet_observable"].sum()),
            "n_structurally_ineligible": int(g["structurally_ineligible"].sum()), "coverage_fraction": frac,
            "coverage_sufficient": sufficient,
            "constituents": ";".join(f"{r}@{p:%Y-%m-%d}" for r, p in sorted(zip(ok["ric"], ok["fiscal_period_end"]))),
            "constituent_set_changed": changed, "is_repeat_observation": is_repeat, "new_information_count": new_info,
            "n_stale_excluded": n_stale, "n_missing_component": n_missing,
            "max_info_age_days": ok["info_age_days"].max() if n else np.nan,
            "mean_info_age_days": ok["info_age_days"].mean() if n else np.nan,
            "max_period_age_days": ok["period_age_days"].max() if n else np.nan,
            "reporting_period_spread_days": spread, "dominance_share": dom, "dominant_constituent": dom_ric,
            "cw_median": med, "cw_breadth_positive": brd, "cw_dispersion": dsp,
            "component_sums": ";".join(f"{k}={v:.6g}" for k, v in sums.items()), "aggregation_method": METHOD,
        })
        prev_set = rics
        prev_periods.update(dict(zip(ok["ric"], ok["fiscal_period_end"])))
    return pd.DataFrame(rows, columns=ROW_COLUMNS)


def _sufficient(n: int, n_el: int, min_n: int, min_frac: float) -> bool:
    return n_el > 0 and n >= min_n and n / n_el >= min_frac - config.COVERAGE_TOLERANCE


def run_quarterly(rec: pd.DataFrame, selections: dict, companies: pd.DataFrame, timeline: pd.DatetimeIndex,
                  entry: pd.Series, unavailable: dict[str, set[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All selected quarterly aggregates. Returns (signal rows, constituent snapshots)."""
    wanted = sorted({name for sel in selections.values() for name in sel.quarterly})
    universe = {s: sorted(companies.loc[companies["subsector"] == s, "ric"]) for s in config.SUBSECTORS}
    members = {s: universe[s] for s in config.MANUFACTURING_SUBSECTORS}
    rows, snaps = [], []
    for name in wanted:
        spec = SPECS[name]
        snap = snapshots(rec, spec, timeline, companies, entry, unavailable)
        used = False
        for group, sel in selections.items():
            if name not in sel.quarterly:
                continue
            used = True
            if group == config.COMBINED:
                uni = sorted(r for m in members.values() for r in m)
                rows.append(aggregate(snap, spec, group, uni, member_groups=members))
            else:
                rows.append(aggregate(snap, spec, group, universe[group]))
        if used:
            snaps.append(snap)
    return pd.concat(rows, ignore_index=True), pd.concat(snaps, ignore_index=True)
