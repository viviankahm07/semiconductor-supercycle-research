"""Diagnostic tables: missing values, coverage, duplicates and schema."""
from __future__ import annotations

import pandas as pd

from preprocessing import config

DESCRIPTIONS = {
    "ric": "Refinitiv instrument code (selected listing)",
    "company": "Company name", "subsector": "Supply-chain subsector",
    "period": "Research period of the observation/availability date",
    "date": "Observation date (company's own trading calendar)",
    "month_end": "Calendar month-end of the monthly panel row",
    "fiscal_period_end": "Fiscal period end date as reported by the provider",
    "nominal_period_end": "Nearest calendar month end to fiscal_period_end (I/B/E/S crosswalk key)",
    "fiscal_year": "Fiscal year label (calendar year in which the fiscal year ends)",
    "fiscal_quarter": "Fiscal quarter 1-4 from fiscal_year_end_month",
    "income_statement_announcement_date": "Original income-statement announcement date (TR.ISOriginalAnnouncementDate)",
    "is_available_date": "First trading session strictly after the income-statement announcement",
    "bs_cf_available_date": "Conservative availability of balance-sheet/cash-flow items",
    "pit_eligible": "Has a reliable availability date; eligible for point-in-time panels",
    "period_by_fiscal_end": "Research period of the fiscal period end",
    "period_by_availability": "Research period of the information availability date",
    "capex_usd": "Raw TR.CapitalExpenditures (fiscal YTD cumulative, negative = cash outflow)",
    "capex_ytd_outflow_usd": "Fiscal-YTD CAPEX with sign normalized (positive = investment)",
    "capex_period_usd": "Derived standalone-period CAPEX (YTD difference; not filled)",
    "capex_period_months": "Months covered by capex_period_usd (3 quarterly, 6 semiannual)",
    "close_price_local": "TR.PriceClose in trading currency", "total_return_pct": "TR.TotalReturn1D (percent)",
    "total_return_decimal": "total_return_pct / 100",
    "market_cap_usd": "TR.CompanyMarketCap requested in USD",
    "prev_price_date": "Previous priced observation (start of the return interval)",
    "fx_local_per_usd": "Local currency units per USD (latest valid midpoint on/before date)",
    "close_price_usd": "close_price_local / fx_local_per_usd",
    "total_return_usd_decimal": "(1 + local return) * (1 + FX return) - 1",
    "historical_pe": "TR.PE monthly trailing P/E; missing when not meaningful (never zero-filled)",
    "as_of_date": "Date the consensus estimate was observed (calc date)",
    "target_period_end": "Fiscal period being forecast / reported (I/B/E/S standardized month end)",
    "available_date": "Date the information is usable under the pipeline's conventions",
    "value": "Value in native provider units (see units/currency)",
    "value_raw": "Value as shown in the export", "value_standardized": "Value in full units (scale applied)",
    "reporting_basis": "Vintage of the value (exports are latest vintage, possibly restated)",
    "quality_flag": "Semicolon-separated quality/known-issue flags",
    "is_info_age_days": "Days between availability of the income-statement block and month_end",
    "bscf_info_age_days": "Days between availability of the BS/CF block and month_end",
    "eligible_for_market_analysis": "Listed and has a priced observation within the max age",
    "eligible_for_fundamental_analysis": "Has a point-in-time income-statement block that is not stale",
}


def missing_values(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in datasets.items():
        if df is None or df.empty:
            rows.append({"dataset": name, "ric": "ALL", "column": "(dataset empty)", "rows": 0, "missing": 0, "pct_missing": None})
            continue
        n = len(df)
        for c in df.columns:
            k = int(df[c].isna().sum())
            rows.append({"dataset": name, "ric": "ALL", "column": c, "rows": n, "missing": k,
                         "pct_missing": round(100 * k / n, 3) if n else None})
        if "ric" in df and name in {"fundamentals", "monthly_company_panel", "market_data"}:
            for ric, g in df.groupby("ric"):
                for c in df.columns:
                    k = int(g[c].isna().sum())
                    if k:
                        rows.append({"dataset": name, "ric": ric, "column": c, "rows": len(g), "missing": k,
                                     "pct_missing": round(100 * k / len(g), 3)})
    return pd.DataFrame(rows)


def coverage_summary(companies, daily, quarterly, monthly, expectations, ibes, pe) -> pd.DataFrame:
    rows = []
    periods = config.PERIOD_NAMES
    for _, c in companies.iterrows():
        ric = c["ric"]
        for p in periods + ["ALL"]:
            sel = (lambda df, col: df.loc[(df["ric"] == ric) & ((df[col] == p) if p != "ALL" else True)])
            d = sel(daily, "period")
            m = sel(monthly, "period")
            q = sel(quarterly, "period_by_availability")
            e = sel(expectations, "period")
            a = sel(ibes, "period_by_availability")
            v = sel(pe, "period")
            rows.append({
                "ric": ric, "company": c["company"], "subsector": c["subsector"], "period": p,
                "trading_days": int(d["is_trading_observation"].sum()),
                "daily_rows": len(d), "monthly_rows": len(m),
                "monthly_eligible_market": int(m["eligible_for_market_analysis"].sum()),
                "monthly_with_pit_fundamentals": int(m["has_pit_fundamentals"].sum()),
                "monthly_with_expectations": int(m["expectations_as_of_date"].notna().sum()),
                "monthly_with_pe": int(m["historical_pe"].notna().sum()),
                "fiscal_periods_available": len(q),
                "expectation_rows": len(e), "ibes_actual_rows": len(a), "pe_rows": len(v),
                "first_date": d["date"].min(), "last_date": d["date"].max(),
            })
    df = pd.DataFrame(rows)
    sub = df.groupby(["subsector", "period"], as_index=False).agg(
        companies=("ric", lambda s: int((df.loc[s.index, "monthly_rows"] > 0).sum())),
        **{k: (k, "sum") for k in ["trading_days", "daily_rows", "monthly_rows", "monthly_eligible_market",
                                   "monthly_with_pit_fundamentals", "monthly_with_expectations", "monthly_with_pe",
                                   "fiscal_periods_available", "expectation_rows", "ibes_actual_rows", "pe_rows"]})
    sub["ric"] = "SUBSECTOR_TOTAL"
    df["companies"] = (df["monthly_rows"] > 0).astype(int)
    return pd.concat([df, sub], ignore_index=True)


def duplicate_report(datasets: dict[str, pd.DataFrame], extra: list[dict]) -> pd.DataFrame:
    rows = []
    for name, df in datasets.items():
        key = config.PRIMARY_KEYS.get(name)
        if df is None or df.empty or key is None:
            rows.append({"dataset": name, "primary_key": str(key), "rows": 0 if df is None else len(df),
                         "duplicate_key_rows": 0, "null_key_rows": 0, "note": "empty or no key"})
            continue
        rows.append({"dataset": name, "primary_key": ", ".join(key), "rows": len(df),
                     "duplicate_key_rows": int(df.duplicated(key, keep=False).sum()),
                     "null_key_rows": int(df[key].isna().any(axis=1).sum()), "note": ""})
    rows.extend(extra)
    return pd.DataFrame(rows)


def schema_table(outputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in outputs.items():
        key = config.PRIMARY_KEYS.get(name, [])
        for i, c in enumerate(df.columns):
            rows.append({"dataset": name, "position": i + 1, "column": c, "dtype": str(df[c].dtype),
                         "primary_key": c in key, "non_null": int(df[c].notna().sum()), "rows": len(df),
                         "description": DESCRIPTIONS.get(c, "")})
    return pd.DataFrame(rows)
