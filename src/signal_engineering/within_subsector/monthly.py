"""Monthly within-subsector aggregation (2.2 Market Expectations, Analyst
Uncertainty, Valuation and Market Momentum).

Input: data/signals/company_level/monthly_signals.csv, already point-in-time
at each month end (expectations snapshots no older than the 45-day limit,
market data within 10 days, P/E within 45 days). Nothing is re-aligned.

Per month end m, subsector A and signal:

* eligible = constituents listed at m (entered the observable universe);
* valid    = eligible with a non-missing company value (surprises: only the
  latest reported surprise, no older than SURPRISE_MAX_AGE_DAYS since its
  availability, WS-A07);
* value    = equal-weighted mean (revisions, expected growth, expectation gap,
  surprises, dispersion, earnings yield, relative P/E, P/E z-score,
  momentum), median of positive values (P/E), mean analyst count
  (diagnostic) or aggregate TTM revenue / aggregate market cap (sales yield);
* coverage rule of 2.3 (same thresholds as quarterly); missing otherwise.

FQ1, FQ2 and FY1 are never mixed: each horizon is its own signal, and the
same relative horizon may refer to different target dates across companies.
Raw EPS values are never summed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering.common import FLAG_SEP
from signal_engineering.within_subsector import config
from signal_engineering.within_subsector.catalog import MonthlySpec, monthly_spec
from signal_engineering.within_subsector.quarterly import _sufficient, coverage_rule

METHOD = "section2_monthly"
ROW_COLUMNS = ["month_end", "subsector", "signal", "family", "method", "value", "available_date", "units", "flags",
               "n_eligible", "n_valid", "coverage_fraction", "coverage_sufficient", "constituents",
               "constituent_set_changed", "new_reporting_count", "cw_median", "cw_breadth_positive", "cw_dispersion",
               "aggregation_method"]


def asof_column(name: str) -> list[str]:
    if name.startswith("total_return_usd"):
        return ["market_date"]
    if name in ("pe_ratio", "earnings_yield", "relative_pe", "pe_zscore"):
        return ["pe_available_date"]
    if name == "sales_yield":
        return ["market_date", "revenue_ttm_usd__available_date"]
    if name in ("revenue_surprise", "eps_surprise"):
        return [f"{name}__available_date"]
    if name == "revenue_growth_expectation_gap":
        return ["expectations_as_of_date", "realized_revenue_growth_yoy_ibes__available_date"]
    return ["expectations_as_of_date"]


def prepare(ms: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    m = ms.copy()
    mc = panel[["ric", "month_end", "market_cap_usd"]]
    m = m.merge(mc, on=["ric", "month_end"], how="left", validate="one_to_one")
    return m


def aggregate(m: pd.DataFrame, spec: MonthlySpec, group: str, universe: list[str]) -> pd.DataFrame:
    min_n, min_frac = coverage_rule(group)
    d = m[m["ric"].isin(universe)].copy()
    d["_val"] = d[spec.column]
    av_cols = asof_column(spec.name)
    d["_av"] = d[av_cols].max(axis=1) if len(av_cols) > 1 else d[av_cols[0]]
    if spec.freshness:
        age = (d["month_end"] - d["_av"]).dt.days
        d.loc[age > config.SURPRISE_MAX_AGE_DAYS, "_val"] = np.nan
    if spec.method == "median_positive":
        d.loc[~(d["_val"] > 0), "_val"] = np.nan
    if spec.method == "sum_ratio":
        ok = d["_val"].notna() & d["revenue_ttm_usd"].notna() & (d["market_cap_usd"] > 0)
        d.loc[~ok, "_val"] = np.nan
    rows, prev_set, prev_av = [], None, {}
    for me, g in d.groupby("month_end", sort=True):
        elig = g[g["is_listed"].astype(bool)]
        ok = elig[elig["_val"].notna()]
        n_el, n = len(elig), len(ok)
        if (ok["_av"] > me).any():
            raise ValueError(f"{spec.name} {group} {me}: company value available after month end")
        sufficient = _sufficient(n, n_el, min_n, min_frac)
        flags = [] if sufficient else ["insufficient_coverage"]
        if n_el < min_n:
            flags.append("insufficient_eligible_constituents")
        value = np.nan
        if sufficient:
            v = ok["_val"].to_numpy(dtype=float)
            if spec.method in ("equal_weight", "mean_count"):
                value = float(v.mean())
            elif spec.method == "median_positive":
                value = float(np.median(v))
            elif spec.method == "sum_ratio":
                value = float(ok["revenue_ttm_usd"].sum() / ok["market_cap_usd"].sum())
        rics = frozenset(ok["ric"])
        changed = prev_set is not None and rics != prev_set
        if changed:
            flags.append("constituent_set_changed")
        new_rep = int(sum(prev_av.get(r) != a for r, a in zip(ok["ric"], ok["_av"])))
        if spec.freshness and n and new_rep == 0:
            flags.append("no_new_reporting_activity")
        v = ok["_val"].to_numpy(dtype=float)
        rows.append({
            "month_end": me, "subsector": group, "signal": spec.name, "family": spec.family, "method": spec.method,
            "value": value, "available_date": ok["_av"].max() if not np.isnan(value) else pd.NaT,
            "units": spec.units, "flags": FLAG_SEP.join(flags), "n_eligible": n_el, "n_valid": n,
            "coverage_fraction": n / n_el if n_el else 0.0, "coverage_sufficient": sufficient,
            "constituents": ";".join(sorted(ok["ric"])), "constituent_set_changed": changed,
            "new_reporting_count": new_rep,
            "cw_median": float(np.median(v)) if n else np.nan,
            "cw_breadth_positive": float((v > 0).mean()) if (n and spec.signed) else np.nan,
            "cw_dispersion": float(v.std(ddof=1)) if n >= 2 else np.nan, "aggregation_method": METHOD,
        })
        prev_set = rics
        prev_av.update(dict(zip(ok["ric"], ok["_av"])))
    return pd.DataFrame(rows, columns=ROW_COLUMNS)


def run_monthly(m: pd.DataFrame, selections: dict, companies: pd.DataFrame) -> pd.DataFrame:
    out = []
    for group, sel in selections.items():
        if group == config.COMBINED:
            continue
        uni = sorted(companies.loc[companies["subsector"] == group, "ric"])
        for name in sorted(sel.monthly):
            out.append(aggregate(m, monthly_spec(name), group, uni))
    return pd.concat(out, ignore_index=True)
