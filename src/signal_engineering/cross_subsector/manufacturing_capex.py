"""Combined manufacturing CAPEX (Section 3.3).

    CAPEX^Mfg_t = CAPEX^Foundries_t + CAPEX^Memory_t + CAPEX^Packaging_t
    g^MfgCAPEX_t = CAPEX^Mfg_t / CAPEX^Mfg_(t-4) - 1

Monetary sum, never an average of growth rates. Inputs (reused from the
company-level base, not recomputed): standalone-period USD CAPEX
``capex_period_usd`` (YTD-differenced), the preprocessing negative-period flag
(excluded) and the CAPEX availability date that includes the prior-YTD period
used in the derivation (``quarterly_base.build_qframe``).

At each calendar observation date t every manufacturing company contributes
its newest known fiscal quarter f (as-of, max age 200 days, stale > 135 days
excluded). Comparable coverage: the base CAPEX^Mfg_(t-4) is the sum of the
SAME companies' CAPEX at native fiscal f-4 (matched sample, CS-U04). A company
is included only if CAPEX at f and f-4 are both valid and both cover three
months (comparable reporting periods; semiannual or missing periods are
excluded, never zero-filled). Each company belongs to exactly one subsector in
companies.csv, so no company is counted twice.

Acceleration a_t = g_t - g_(t-1) uses the same matched companies at fiscal
f, f-4 (g_t) and f-1, f-5 (g_(t-1)).

The observation is missing and flagged when any manufacturing subsector lacks
sufficient matched coverage or the base sum is not positive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering.common import FLAG_SEP, Issues, combine_availability
from signal_engineering.cross_subsector import config
from signal_engineering.cross_subsector.aggregation import coverage_rule
from signal_engineering.cross_subsector.interface import SERIES_COLUMNS
from signal_engineering.cross_subsector.timeline import company_snapshots
from signal_engineering.quarterly_base import build_qframe

METHOD = "monetary_sum_matched_sample"


def capex_records(fund: pd.DataFrame, companies: pd.DataFrame, issues: Issues) -> pd.DataFrame:
    """One row per manufacturing company x fiscal quarter with CAPEX at f, f-1, f-4, f-5."""
    mfg = companies.loc[companies["subsector"].isin(config.MANUFACTURING_SUBSECTORS), "ric"]
    qf = build_qframe(fund[fund["ric"].isin(mfg)], Issues())   # company-level base; its info issues are not re-logged
    df = qf.df
    t = pd.Series(True, index=qf.index)
    rec = pd.DataFrame({"ric": df["ric"], "fiscal_period_end": df["fiscal_period_end"],
                        "fiscal_year": df["fiscal_year"], "fiscal_quarter": df["fiscal_quarter"],
                        "currency": df["value_currency"] if "value_currency" in df else np.nan})
    for k in (0, 1, 4, 5):
        c = qf.lag("capex_input", k) if k else df["capex_input"]
        m = qf.lag("capex_period_months", k) if k else df["capex_period_months"]
        rec[f"capex_t{k}"] = c.where(m == 3)                       # comparable three-month periods only
        rec[f"months_t{k}"] = m
    rec["av_g"] = combine_availability((df["capex_av"], t), (qf.lag("capex_av", 4), qf.exists(4)))
    rec["av_a"] = combine_availability((df["capex_av"], t), (qf.lag("capex_av", 1), qf.exists(1)),
                                       (qf.lag("capex_av", 4), qf.exists(4)), (qf.lag("capex_av", 5), qf.exists(5)))
    incomparable = rec[[f"months_t{k}" for k in (0, 4)]].notna().all(axis=1) & \
        (rec[[f"months_t{k}" for k in (0, 4)]] != 3).any(axis=1)
    if incomparable.any():
        issues.add("info", "combined_capex_incomparable_period",
                   "manufacturing fiscal quarters whose standalone CAPEX does not cover three months are excluded "
                   "from the combined CAPEX sum", signal="manufacturing_combined.capex",
                   ric=",".join(sorted(rec.loc[incomparable, "ric"].unique())), n=int(incomparable.sum()))
    neg = df["capex_period_negative_flag"].astype(bool)
    if neg.any():
        issues.add("info", "combined_capex_negative_excluded",
                   "negative derived standalone CAPEX (capex_period_negative_flag) excluded, not zero-filled",
                   signal="manufacturing_combined.capex", ric=",".join(sorted(df.loc[neg, "ric"].unique())),
                   n=int(neg.sum()))
    return rec


def _form_rows(snap: pd.DataFrame, companies: pd.DataFrame, form: str) -> tuple[list[dict], list[dict]]:
    need = ["capex_t0", "capex_t4"] + (["capex_t1", "capex_t5"] if form == "a" else [])
    sub_of = companies.set_index("ric")["subsector"]
    universe = {s: sorted(companies.loc[companies["subsector"] == s, "ric"]) for s in config.MANUFACTURING_SUBSECTORS}
    rows, detail = [], []
    prev_set, seen, prev_periods = None, set(), {}
    for obs, g in snap.groupby("obs_date", sort=True):
        g = g.copy()
        status = np.select([g["available_date"].isna(), g["stale"] & config.EXCLUDE_STALE,
                            g[need].isna().any(axis=1)],
                           ["no_observation_within_max_age", "stale_excluded", "missing_or_incomparable_capex"],
                           default="ok")
        g["status"] = status
        ok = g[g["status"] == "ok"]
        flags = []
        cov = {}
        for s in config.MANUFACTURING_SUBSECTORS:
            min_n, min_frac = coverage_rule(s)
            n_s = int(ok["ric"].map(sub_of).eq(s).sum())
            cov[s] = n_s
            if n_s < min_n or n_s / len(universe[s]) < min_frac:
                flags.append(f"insufficient_coverage:{s}")
                n2 = n_s + int((g["ric"].map(sub_of).eq(s) & (g["status"] == "stale_excluded")).sum())
                if n2 >= min_n and n2 / len(universe[s]) >= min_frac:
                    flags.append(f"insufficient_coverage_due_to_stale:{s}")
        sums = {c: float(ok[c].sum()) if len(ok) else np.nan for c in need}
        value = np.nan
        if not flags and sums["capex_t4"] > 0:
            g_cur = sums["capex_t0"] / sums["capex_t4"] - 1.0
            if form == "g":
                value = g_cur
            elif sums["capex_t5"] > 0:
                value = g_cur - (sums["capex_t1"] / sums["capex_t5"] - 1.0)
            else:
                flags.append("non_positive_base_sum")
        elif not flags:
            flags.append("non_positive_base_sum")
        rics = frozenset(ok["ric"])
        signature = frozenset(zip(ok["ric"], ok["fiscal_period_end"]))
        changed = prev_set is not None and rics != prev_set
        if changed:
            flags.append("constituent_set_changed")
        n_stale = int((g["status"] == "stale_excluded").sum())
        n_miss = int(((g["status"] != "ok") & (g["status"] != "stale_excluded")).sum())
        if n_stale:
            flags.append(f"stale_constituent_excluded:{n_stale}")
        if n_miss:
            flags.append(f"missing_constituent:{n_miss}")
        if int(ok["stale"].sum()):
            flags.append(f"stale_constituent_included:{int(ok['stale'].sum())}")
        n_rep = int(ok["repeated_snapshot"].sum())
        if n_rep:
            flags.append(f"repeated_constituent_snapshot:{n_rep}")
        spread = (ok["fiscal_period_end"].max() - ok["fiscal_period_end"].min()).days if len(ok) else np.nan
        if len(ok) and spread > config.REPORTING_PERIOD_SPREAD_FLAG_DAYS:
            flags.append("mixed_reporting_periods")
        n_univ = sum(len(v) for v in universe.values())
        is_repeat = bool(len(ok)) and signature in seen
        if len(ok):
            seen.add(signature)
        new_info = int(sum(prev_periods.get(r) != p for r, p in zip(ok["ric"], ok["fiscal_period_end"])))
        row = {
            "obs_date": obs, "subsector": config.COMBINED, "metric": "capex", "form": form, "value": value,
            "available_date": ok["available_date"].max() if not np.isnan(value) else pd.NaT,
            "is_repeat_observation": is_repeat, "flags": FLAG_SEP.join(["monetary_sum_matched_sample", *flags]),
            "n_constituents": len(ok), "n_universe": n_univ, "coverage_fraction": len(ok) / n_univ,
            "coverage_sufficient": not any(f.startswith("insufficient_coverage") for f in flags),
            "constituents": ";".join(f"{r}@{p:%Y-%m-%d}" for r, p in sorted(zip(ok["ric"], ok["fiscal_period_end"]))),
            "constituent_set_changed": changed, "new_information_count": new_info,
            "max_info_age_days": ok["info_age_days"].max() if len(ok) else np.nan,
            "mean_info_age_days": ok["info_age_days"].mean() if len(ok) else np.nan,
            "max_period_age_days": ok["period_age_days"].max() if len(ok) else np.nan,
            "reporting_period_spread_days": spread,
            "aggregation_method": METHOD, "aggregation_provisional": False,
        }
        rows.append(row)
        d = {"obs_date": obs, "form": form, "value": value, "available_date": row["available_date"],
             "n_constituents": len(ok), **{f"n_{s}": cov[s] for s in config.MANUFACTURING_SUBSECTORS},
             **{f"sum_{c}_usd": sums[c] for c in need}, "constituents": row["constituents"], "flags": row["flags"]}
        for s in config.MANUFACTURING_SUBSECTORS:
            d[f"sum_capex_t0_{s}_usd"] = float(ok.loc[ok["ric"].map(sub_of).eq(s), "capex_t0"].sum()) \
                if cov[s] else np.nan
        detail.append(d)
        prev_set = rics
        prev_periods.update(dict(zip(ok["ric"], ok["fiscal_period_end"])))
        snap.loc[g.index, "status"] = g["status"]
    return rows, detail


def combined_capex(fund: pd.DataFrame, companies: pd.DataFrame, timeline: pd.DatetimeIndex,
                   issues: Issues) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (series rows in the interface contract, detail table, constituent snapshots)."""
    dup = companies["ric"].duplicated()
    if dup.any():
        raise ValueError(f"company listed in more than one subsector: {companies.loc[dup, 'ric'].tolist()}")
    rec = capex_records(fund, companies, issues)
    mfg_co = companies[companies["subsector"].isin(config.MANUFACTURING_SUBSECTORS)]
    series, detail, snaps = [], [], []
    for form, av in (("g", "av_g"), ("a", "av_a")):
        cols = ["capex_t0", "capex_t4"] + (["capex_t1", "capex_t5"] if form == "a" else [])
        r = rec[["ric", "fiscal_period_end", av, *cols]].rename(columns={av: "available_date"})
        snap = company_snapshots(r, timeline, mfg_co, cols)
        snap["status"] = ""
        rows, det = _form_rows(snap, mfg_co, form)
        series += rows
        detail += det
        snap["signal"] = f"capex_period_usd_matched_{form}"
        snaps.append(snap)
    return (pd.DataFrame(series, columns=SERIES_COLUMNS), pd.DataFrame(detail),
            pd.concat(snaps, ignore_index=True))
