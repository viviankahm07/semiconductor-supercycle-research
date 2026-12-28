"""Integrity checks on the computed signals (run before anything is written).

Critical failures stop the pipeline. Checks: unique keys, row counts, schema
consistency, point-in-time availability, research-period labels, finite
values, and flag tallies (zero / negative / near-zero denominators and other
quality flags), plus documentation of unresolved parameters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering import config, schema
from signal_engineering.common import FLAG_SEP, Issues, assign_period

SEVERITY_OF_FLAG = {
    "zero_denominator": "warning", "negative_denominator": "warning", "non_finite_result": "warning",
    "currency_mismatch": "warning", "near_zero_denominator": "info",
}


def _flag_tally(df: pd.DataFrame, flag_col: str, date_col: str, signal_col: str | None, issues: Issues,
                where: str) -> None:
    f = df[df[flag_col].fillna("") != ""]
    if f.empty:
        return
    rows = []
    for ric, date, sig, flags in zip(f["ric"], f[date_col], f[signal_col] if signal_col else [None] * len(f),
                                     f[flag_col]):
        for code in flags.split(FLAG_SEP):
            s = sig
            if s is None:
                s, code = code.split(":", 1)
            rows.append((ric, date, s, code))
    t = pd.DataFrame(rows, columns=["ric", "date", "signal", "code"])
    g = t.groupby(["code", "signal", "ric"]).agg(n=("date", "size"), first=("date", "min"), last=("date", "max"))
    for (code, sig, ric), r in g.iterrows():
        issues.add(SEVERITY_OF_FLAG.get(code, "info"), f"flag:{code}", f"{where}: {int(r['n'])} observations flagged",
                   signal=sig, ric=ric, first_date=r["first"], last_date=r["last"], n=int(r["n"]))


def run_checks(quarterly: pd.DataFrame, monthly: pd.DataFrame, monthly_panel: pd.DataFrame,
               n_fiscal_rows: int, issues: Issues) -> None:
    qnames = schema.names("quarterly")
    mnames = schema.names("monthly")

    # Keys and counts ---------------------------------------------------------
    for name, df, keys in (("quarterly_signals", quarterly, ["ric", "fiscal_period_end", "signal"]),
                           ("monthly_signals", monthly, ["ric", "month_end"])):
        dup = int(df.duplicated(keys).sum())
        issues.add("critical" if dup else "info", "duplicate_keys", f"{name}: {dup} duplicate {keys}", n=dup)
        nulls = int(df[keys].isna().any(axis=1).sum())
        if nulls:
            issues.add("critical", "null_keys", f"{name}: {nulls} rows with missing key", n=nulls)
    if len(quarterly) != n_fiscal_rows * len(qnames):
        issues.add("critical", "row_count", f"quarterly rows {len(quarterly)} != {n_fiscal_rows} x {len(qnames)}")
    if len(monthly) != len(monthly_panel):
        issues.add("critical", "row_count", f"monthly rows {len(monthly)} != monthly panel {len(monthly_panel)}")
    if set(quarterly["signal"].unique()) != set(qnames):
        issues.add("critical", "schema_consistency", "quarterly signals differ from the schema registry")
    missing_cols = [c for c in mnames + qnames if c not in monthly.columns]
    if missing_cols:
        issues.add("critical", "schema_consistency", f"monthly output lacks {missing_cols}")

    # Finite values -----------------------------------------------------------
    num = monthly.select_dtypes(include=[np.number])
    if np.isinf(num.to_numpy(dtype=float)).any() or np.isinf(quarterly["value"].astype(float)).any():
        issues.add("critical", "finite_values", "infinite signal values present")

    # Point-in-time -----------------------------------------------------------
    bad_q = quarterly["available_date"].notna() & (quarterly["available_date"] < quarterly["fiscal_period_end"])
    issues.add("critical" if bad_q.any() else "info", "pit_quarterly_after_period_end",
               f"{int(bad_q.sum())} quarterly signals available before their fiscal period ended", n=int(bad_q.sum()))
    surp = quarterly[quarterly["signal"].str.endswith("_surprise") & quarterly["value"].notna()]
    bad_s = (surp["estimate_as_of_date"] >= surp["report_date"]) | (surp["available_date"] <= surp["report_date"])
    issues.add("critical" if bad_s.any() else "info", "pit_surprise_pre_announcement",
               f"{len(surp)} surprises: consensus strictly before report date and availability after it; "
               f"{int(bad_s.sum())} violations", signal="*_surprise", n=int(bad_s.sum()))
    viol = 0
    over_age = 0
    for n in qnames:
        av = monthly[n + "__available_date"]
        viol += int((av > monthly["month_end"]).sum())
        over_age += int(((monthly["month_end"] - av).dt.days > config.MAX_AGE_DAYS["fundamentals"]).sum())
        orphan = monthly[n].notna() & av.isna()
        viol += int(orphan.sum())
    issues.add("critical" if viol else "info", "pit_monthly_quarterly_alignment",
               f"{len(qnames)} aligned quarterly signals x {len(monthly)} months: {viol} values available after month "
               f"end or without availability date", n=viol)
    if over_age:
        issues.add("critical", "staleness_limit", f"{over_age} aligned values older than the max age", n=over_age)
    checks = [("expectations_as_of_date", "month_end"), ("pe_available_date", "month_end"),
              ("market_date", "month_end"), ("realized_revenue_growth_yoy_ibes__available_date", "expectations_as_of_date")]
    for k in config.MOMENTUM_WINDOWS_MONTHS:
        checks.append((f"total_return_usd_{k}m__window_end", "month_end"))
    for a, b in checks:
        bad = int((monthly[a] > monthly[b]).sum())
        issues.add("critical" if bad else "info", "pit_monthly_inputs", f"{a} <= {b}: {bad} violations", n=bad)
    for x in config.REVISION_METRICS:
        for h in config.HORIZONS:
            t = monthly[f"{x}_{h.lower()}_target_period_end"]
            ended = (t < monthly["expectations_as_of_date"]).sum()
            if ended:
                issues.add("info", "ended_unreported_targets", f"{int(ended)} month-rows have a {h} {x} target that "
                           "ended before the snapshot but was not yet reported (valid pre-announcement estimate, P13)",
                           signal=f"{x}_revision_{h.lower()}", n=int(ended))

    # Research periods --------------------------------------------------------
    exp_q = assign_period(quarterly["available_date"])
    bad = int((exp_q != quarterly["research_period"]).sum())
    exp_m = assign_period(monthly["month_end"])
    bad += int((exp_m != monthly["research_period"]).sum())
    issues.add("critical" if bad else "info", "research_period_labels",
               f"quarterly labelled by signal availability date, monthly by month end: {bad} mismatches", n=bad)
    # Calculations crossing the analysis/testing boundary are not reset.
    first_test = quarterly[(quarterly["research_period"] == "testing") & quarterly["value"].notna() &
                           quarterly["input_fiscal_periods"].str.contains("20(?:19|20|21)Q", regex=True)]
    issues.add("info", "continuous_history_across_boundary",
               f"{len(first_test)} testing-period quarterly values use inputs from fiscal periods 2019-2021 "
               "(histories are continuous; lags and windows are not reset at period boundaries)", n=len(first_test))
    rel = monthly[(monthly["research_period"] == "testing") & monthly["relative_pe"].notna() &
                  (monthly["month_end"] <= pd.Timestamp("2022-12-31"))]
    issues.add("info", "continuous_history_across_boundary",
               f"{len(rel)} relative P/E values in 2022 use a lookback window that starts in the analysis period",
               signal="relative_pe", n=len(rel))

    # Flag tallies ------------------------------------------------------------
    _flag_tally(quarterly, "signal_flags", "fiscal_period_end", "signal", issues, "quarterly")
    _flag_tally(monthly, "signal_flags", "month_end", None, issues, "monthly")

    # Sanity: total return vs price return for USD-listed companies ----------
    usd = monthly["ric"].str.endswith(".O")
    for k in config.MOMENTUM_WINDOWS_MONTHS:
        d = (monthly.loc[usd, f"total_return_usd_{k}m"] - monthly.loc[usd, f"price_return_usd_{k}m"]).dropna()
        issues.add("info", "momentum_total_vs_price", f"USD listings, {k}m window: median(total - price return) = "
                   f"{d.median():.5f}, share >= -1e-6: {(d >= -1e-6).mean():.3f} (dividends make total >= price)",
                   signal=f"total_return_usd_{k}m", n=len(d))

    # Unresolved parameters ---------------------------------------------------
    for code, (param, value, msg) in config.UNRESOLVED_PARAMETERS.items():
        issues.add("warning", "unresolved_parameter", f"{code} {param} = {value}: {msg}")
