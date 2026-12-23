"""Cross-dataset validation checks run after the panels are built.

Each check appends rows to the point-in-time / date-alignment reports and
registers issues on the run context (critical => pipeline fails).
"""
from __future__ import annotations

import pandas as pd

from preprocessing import config
from preprocessing.common import RunContext, assign_period


def _record(rows: list, check: str, dataset: str, n_checked: int, n_failed: int, severity: str, detail: str = ""):
    rows.append({"check": check, "dataset": dataset, "n_checked": n_checked, "n_failed": n_failed,
                 "status": "pass" if n_failed == 0 else severity, "detail": detail})


def point_in_time_checks(ctx: RunContext, monthly: pd.DataFrame, quarterly: pd.DataFrame,
                         daily: pd.DataFrame, expectations: pd.DataFrame, fundamentals: pd.DataFrame,
                         companies: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    m = monthly
    # 1. No availability date after the panel observation date.
    for col in ["market_date", "pe_available_date", "is_available_date", "bscf_available_date",
                "expectations_as_of_date", "fx_date"]:
        bad = m[col].notna() & (m[col] > m["month_end"])
        _record(rows, f"{col}<=month_end", "monthly_company_panel", int(m[col].notna().sum()), int(bad.sum()), "critical")
        if bad.any():
            ctx.issue("critical", "monthly_company_panel", "future_information", f"{col}: {int(bad.sum())} rows")
    # 2. Fiscal period must end before its information is available.
    for fpe, av in [("is_fiscal_period_end", "is_available_date"), ("bscf_fiscal_period_end", "bscf_available_date")]:
        bad = m[fpe].notna() & (m[fpe] >= m[av])
        _record(rows, f"{fpe}<{av}", "monthly_company_panel", int(m[fpe].notna().sum()), int(bad.sum()), "critical")
        if bad.any():
            ctx.issue("critical", "monthly_company_panel", "availability_before_period_end", f"{fpe}: {int(bad.sum())}")
    # 3. Announcement strictly before availability (next-session convention).
    bad = m["is_announcement_date"].notna() & (m["is_announcement_date"] >= m["is_available_date"])
    _record(rows, "announcement<available", "monthly_company_panel", int(m["is_announcement_date"].notna().sum()),
            int(bad.sum()), "critical")
    # 4. Fundamentals block never moves backwards in fiscal time.
    back = m.groupby("ric")["is_fiscal_period_end"].diff().dt.days < 0
    _record(rows, "fiscal_period_monotonic", "monthly_company_panel", len(m), int(back.sum()), "critical")
    if back.any():
        ctx.issue("critical", "monthly_company_panel", "fiscal_period_regression", f"{int(back.sum())} rows")
    # 5. Expectations targets must not be reported before the panel date when used.
    if "expectations_post_announcement_n" in m:
        n = int((m["expectations_post_announcement_n"] > 0).sum())
        _record(rows, "expectations_snapshot_contains_post_announcement_values", "monthly_company_panel",
                int(m["expectations_as_of_date"].notna().sum()), n, "warning",
                "snapshot includes estimates whose target result was already published; see expectations.post_announcement_flag")
    # 6. No observations before listing.
    first = companies.set_index("ric")["first_price_date"]
    pre = m["month_end"] < m["ric"].map(first)
    _record(rows, "no_rows_before_listing", "monthly_company_panel", len(m), int(pre.sum()), "critical")
    pre_d = daily["is_trading_observation"] & (daily["date"] < daily["ric"].map(first))
    _record(rows, "no_trades_before_listing", "daily_market_panel", len(daily), int(pre_d.sum()), "critical")
    # 7. Period assignment matches observation date.
    for name, df, col in [("monthly_company_panel", m, "month_end"), ("daily_market_panel", daily, "date")]:
        wrong = assign_period(df[col]).fillna("none") != df["period"].fillna("none")
        _record(rows, "period_assignment", name, len(df), int(wrong.sum()), "critical")
        if wrong.any():
            ctx.issue("critical", name, "incorrect_period_assignment", f"{int(wrong.sum())} rows")
    q = quarterly
    wrong = assign_period(q["is_available_date"]).fillna("none") != q["period_by_availability"].fillna("none")
    _record(rows, "period_by_availability", "quarterly_fundamentals_panel", len(q), int(wrong.sum()), "critical")
    crossing = (q["period_by_fiscal_end"] != q["period_by_availability"]) & q["period_by_availability"].notna()
    _record(rows, "fiscal_vs_availability_period_differs", "quarterly_fundamentals_panel", len(q), int(crossing.sum()),
            "info", "fiscal periods ending in one research period but published in the next (correctly assigned by availability)")
    # 8. Fundamentals with no reliable availability date excluded from the monthly panel.
    inel = fundamentals.loc[~fundamentals["pit_eligible"], ["ric", "fiscal_period_end"]]
    used = m[["ric", "is_fiscal_period_end"]].rename(columns={"is_fiscal_period_end": "fiscal_period_end"}).drop_duplicates()
    leak = inel.merge(used, on=["ric", "fiscal_period_end"], how="inner")
    _record(rows, "ineligible_fundamentals_excluded", "monthly_company_panel", len(inel), len(leak), "critical")
    if len(leak):
        ctx.issue("critical", "monthly_company_panel", "ineligible_fundamentals_used", f"{len(leak)} periods")
    # 9. Expectations observed date vs target.
    e = expectations
    _record(rows, "expectations_as_of_after_target_report", "expectations", len(e),
            int(e["post_announcement_flag"].sum()), "warning")
    # 10. Staleness.
    for blk in ["is", "bscf"]:
        n = int(m[f"{blk}_stale_flag"].sum())
        _record(rows, f"{blk}_fundamentals_stale(>{config.FUNDAMENTALS_STALE_DAYS}d)", "monthly_company_panel",
                int(m[f"{blk}_info_age_days"].notna().sum()), n, "info")
    return pd.DataFrame(rows)


def date_alignment_issues(fundamentals: pd.DataFrame, market: pd.DataFrame, pe: pd.DataFrame,
                          ibes: pd.DataFrame, quarterly: pd.DataFrame) -> pd.DataFrame:
    out = []
    f = fundamentals
    for flag, issue in [("missing_announcement_flag", "missing_announcement_date"),
                        ("severely_delayed_announcement_flag", "announcement_delay_over_180d"),
                        ("late_announcement_flag", "announcement_delay_over_90d"),
                        ("announced_before_listing_flag", "announced_before_listing"),
                        ("sequence_gap_flag", "fiscal_sequence_gap_over_120d"),
                        ("calc_date_equals_period_end_flag", "calc_date_equals_period_end")]:
        for _, r in f.loc[f[flag]].iterrows():
            out.append({"dataset": "fundamentals", "ric": r["ric"], "date": r["fiscal_period_end"], "issue": issue,
                        "detail": f"announced={r['income_statement_announcement_date']} lag={r['announcement_lag_days']}"})
    gaps = market.loc[market["trading_gap_flag"].fillna(False)]
    for _, r in gaps.iterrows():
        out.append({"dataset": "market_data", "ric": r["ric"], "date": r["date"], "issue": "trading_gap",
                    "detail": f"{int(r['days_since_prev_price'])} calendar days since {r['prev_price_date'].date()}"})
    for flag in ["market_cap_without_price_flag", "price_without_market_cap_flag", "price_without_return_flag"]:
        for (ric), g in market.loc[market[flag]].groupby("ric"):
            out.append({"dataset": "market_data", "ric": ric, "date": g["date"].min(), "issue": flag.replace("_flag", ""),
                        "detail": f"{len(g)} dates, {g['date'].min().date()}..{g['date'].max().date()}"})
    off = pe.loc[~pe["on_trading_date"]]
    for _, r in off.iterrows():
        out.append({"dataset": "historical_pe", "ric": r["ric"], "date": r["date"], "issue": "pe_on_non_trading_date", "detail": ""})
    early = ibes.loc[ibes["report_lag_days"] < 0]
    for _, r in early.iterrows():
        out.append({"dataset": "ibes_actuals", "ric": r["ric"], "date": r["target_period_end"],
                    "issue": "report_before_standardized_period_end", "detail": f"report={r['report_date'].date()}"})
    mis = quarterly.loc[quarterly["ibes_revenue_match_status"] == "definition_or_scale_mismatch"]
    for _, r in mis.iterrows():
        out.append({"dataset": "quarterly_fundamentals_panel", "ric": r["ric"], "date": r["fiscal_period_end"],
                    "issue": "ibes_revenue_differs_from_fundamentals",
                    "detail": f"ratio={r['ibes_revenue_vs_fundamentals_ratio']:.3f}"})
    return pd.DataFrame(out, columns=["dataset", "ric", "date", "issue", "detail"])
