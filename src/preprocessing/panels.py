"""Integrated panels built from the cleaned native-frequency datasets.

A. daily_market_panel            one row per company per market observation date
B. quarterly_fundamentals_panel  one row per company per fiscal period
C. monthly_company_panel         one row per listed company per calendar month-end

Quarterly financials are never joined to daily/monthly data with an ordinary
date join: the monthly panel uses backward as-of joins on information
availability dates, with explicit maximum ages.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing import config
from preprocessing.common import (PipelineError, RunContext, asof_join, assert_unique, assign_period, log,
                                  safe_merge)
from preprocessing.fx import period_average, spot_asof

META_COLS = ["ric", "company", "subsector", "exchange_country", "trading_currency", "reporting_currency"]


# --------------------------------------------------------------------------- #
# A. Daily market panel
# --------------------------------------------------------------------------- #
def build_daily_panel(ctx: RunContext, market: pd.DataFrame, fx: pd.DataFrame, companies: pd.DataFrame) -> pd.DataFrame:
    log.info("Building daily market panel")
    meta = companies[META_COLS]
    df = safe_merge(market.drop(columns=["company", "subsector"]), meta, on="ric", how="left",
                    validate="many_to_one", name="daily<-companies", ctx=ctx)
    if (df["trading_currency_x"] != df["trading_currency_y"]).any():
        raise PipelineError("daily panel: trading currency disagrees with company metadata")
    df = df.drop(columns="trading_currency_y").rename(columns={"trading_currency_x": "trading_currency"})

    end = spot_asof(fx, df, "date", "trading_currency", config.DAILY_FX_MAX_AGE_DAYS)
    df["fx_local_per_usd"] = end["fx_local_per_usd"].values
    df["fx_date"] = pd.to_datetime(end["fx_date"].values)
    df["fx_age_days"] = (df["date"] - df["fx_date"]).dt.days
    start = spot_asof(fx, df.assign(_d=df["prev_price_date"]), "_d", "trading_currency", config.DAILY_FX_MAX_AGE_DAYS)
    fx_start = start["fx_local_per_usd"].values
    nonusd = df["trading_currency"] != "USD"
    miss_fx = nonusd & df["has_price"] & df["fx_local_per_usd"].isna()
    if miss_fx.any():
        ctx.issue("warning", "daily_market_panel", "missing_fx",
                  f"{int(miss_fx.sum())} non-USD price observations without FX within {config.DAILY_FX_MAX_AGE_DAYS} days",
                  int(miss_fx.sum()))
    df["close_price_usd"] = df["close_price_local"] / df["fx_local_per_usd"]
    # R_usd = (1 + R_local) * (1 + R_fx) - 1, R_fx = usd_per_local_end / usd_per_local_start - 1
    r_fx = pd.Series(fx_start, index=df.index) / df["fx_local_per_usd"] - 1
    df["fx_return_decimal"] = np.where(nonusd, r_fx, 0.0)
    df.loc[df["total_return_decimal"].isna(), "fx_return_decimal"] = np.nan
    df["total_return_usd_decimal"] = (1 + df["total_return_decimal"]) * (1 + df["fx_return_decimal"]) - 1
    df["fx_timing_note"] = np.where(nonusd, "FX daily midpoint dated on/before equity date; close-time alignment pending (X04)", None)
    df["is_trading_observation"] = df["has_price"]
    df = df.sort_values(["ric", "date"], kind="mergesort").reset_index(drop=True)
    assert_unique(ctx, df, config.PRIMARY_KEYS["daily_market_panel"], "daily_market_panel")
    lead = ["ric", "company", "subsector", "exchange_country", "trading_currency", "reporting_currency",
            "date", "period", "is_trading_observation"]
    df = df[lead + [c for c in df.columns if c not in lead]]
    ctx.count("build", "daily_market_panel", len(market), len(df))
    return df


# --------------------------------------------------------------------------- #
# B. Quarterly fundamentals panel
# --------------------------------------------------------------------------- #
def build_quarterly_panel(ctx: RunContext, fundamentals: pd.DataFrame, ibes: pd.DataFrame, fx: pd.DataFrame,
                          companies: pd.DataFrame) -> pd.DataFrame:
    log.info("Building quarterly fundamentals panel")
    df = fundamentals.copy()
    meta = companies[["ric", "exchange_country", "trading_currency", "reporting_currency"]]
    df = safe_merge(df, meta, on="ric", how="left", validate="many_to_one", name="quarterly<-companies", ctx=ctx)

    # Reporting-currency FX for the fiscal period (flow: period average; stock: period-end spot).
    starts = df["fiscal_period_end"] - pd.DateOffset(months=3) + pd.Timedelta(days=1)
    avg, nobs = zip(*[period_average(fx, c, s, e) if isinstance(c, str) else (np.nan, 0)
                      for c, s, e in zip(df["reporting_currency"], starts, df["fiscal_period_end"])])
    df["fx_reporting_period_avg_local_per_usd"] = avg
    df["fx_reporting_period_avg_obs"] = nobs
    spot = spot_asof(fx, df, "fiscal_period_end", "reporting_currency", config.MAX_AGE_DAYS["fx"])
    df["fx_reporting_period_end_local_per_usd"] = spot["fx_local_per_usd"].values
    no_fx = df["reporting_currency"].notna() & ~df["reporting_currency"].isin(config.FX_CURRENCIES + ["USD"])
    if no_fx.any():
        ctx.issue("info", "quarterly_fundamentals_panel", "reporting_currency_fx_unavailable",
                  f"no FX series for {sorted(df.loc[no_fx, 'reporting_currency'].unique())} "
                  f"({sorted(df.loc[no_fx, 'ric'].unique())}); I/B/E/S values stay in native currency", int(no_fx.sum()))

    # I/B/E/S actuals: standardized month-end period = fundamentals nominal period end.
    for metric, prefix in [("revenue_actual", "ibes_revenue"), ("eps_actual", "ibes_eps")]:
        a = ibes.loc[ibes["metric"] == metric, ["ric", "target_period_end", "value", "currency", "currency_inferred",
                                                 "report_datetime", "available_date"]].copy()
        a["currency"] = a["currency"].fillna(a["currency_inferred"])
        a["_cur_inferred"] = ibes.loc[ibes["metric"] == metric, "currency"].isna().values
        a = a.drop(columns="currency_inferred").rename(columns={
            "target_period_end": "nominal_period_end", "value": f"{prefix}_actual", "currency": f"{prefix}_currency",
            "_cur_inferred": f"{prefix}_currency_inferred_flag", "report_datetime": f"{prefix}_report_datetime",
            "available_date": f"{prefix}_available_date"})
        a[f"{prefix}_target_period_end"] = a["nominal_period_end"]
        df = safe_merge(df, a, on=["ric", "nominal_period_end"], how="left", validate="one_to_one",
                        name=f"quarterly<-ibes_{metric}", ctx=ctx)
    matched = df["ibes_revenue_actual"].notna()
    ctx.issue("info", "quarterly_fundamentals_panel", "ibes_period_match",
              f"{int(matched.sum())}/{len(df)} fiscal periods matched to I/B/E/S revenue actuals by nominal month end")

    # Units/definition check: I/B/E/S revenue (native) vs fundamentals revenue (USD).
    implied_usd = df["ibes_revenue_actual"] / df["fx_reporting_period_avg_local_per_usd"]
    ratio = implied_usd / df["revenue_usd"]
    df["ibes_revenue_vs_fundamentals_ratio"] = ratio
    ok = ratio.between(0.95, 1.05)
    df["ibes_revenue_match_status"] = np.select(
        [~matched, df["fx_reporting_period_avg_local_per_usd"].isna(), df["revenue_usd"].isna(), ok],
        ["no_ibes_actual", "unverifiable_no_fx", "unverifiable_missing_fundamentals_revenue", "verified_within_5pct"],
        "definition_or_scale_mismatch")
    n_mis = int((df["ibes_revenue_match_status"] == "definition_or_scale_mismatch").sum())
    ctx.issue("warning" if n_mis else "info", "quarterly_fundamentals_panel", "ibes_revenue_consistency",
              f"{int(ok.sum())} matched periods agree within 5% after FX; {n_mis} disagree "
              "(I/B/E/S value kept only in cleaned/ibes_actuals.csv for those rows)", n_mis)
    # Keep the I/B/E/S revenue in the panel only where it reconciles.
    df.loc[~ok, "ibes_revenue_actual"] = np.nan
    df["ibes_eps_basis"] = np.where(df["ibes_eps_actual"].notna(),
                                    "I/B/E/S comparable EPS; definition vs GAAP unverified (E09)", None)
    df["period_by_availability"] = assign_period(df["is_available_date"])
    df = df.sort_values(["ric", "fiscal_period_end"], kind="mergesort").reset_index(drop=True)
    assert_unique(ctx, df, config.PRIMARY_KEYS["quarterly_fundamentals_panel"], "quarterly_fundamentals_panel")
    if len(df) != len(fundamentals):
        raise PipelineError("quarterly panel row count differs from cleaned fundamentals")
    ctx.count("build", "quarterly_fundamentals_panel", len(fundamentals), len(df))
    return df


# --------------------------------------------------------------------------- #
# C. Monthly integrated company panel
# --------------------------------------------------------------------------- #
def latest_known_state(f: pd.DataFrame, avail_col: str) -> pd.DataFrame:
    """Rows that become the newest known fiscal period on their availability date.

    A late-announced OLDER period (e.g. a 2017 quarter first published in 2019)
    never replaces a newer period that was already public. When several
    periods are released on the same day, the newest one is kept."""
    r = f.loc[f[avail_col].notna()].sort_values(["ric", avail_col, "fiscal_period_end"], kind="mergesort")
    r = r.copy()
    r["_cummax"] = r.groupby("ric")["fiscal_period_end"].cummax()
    r = r.loc[r["fiscal_period_end"] == r["_cummax"]]
    r = r.drop_duplicates(["ric", avail_col], keep="last").drop(columns="_cummax")
    return r


def monthly_grid(companies: pd.DataFrame, last_month_end: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    months = pd.date_range(config.PANEL_START, last_month_end, freq="ME")
    grid = pd.MultiIndex.from_product([companies["ric"], months], names=["ric", "month_end"]).to_frame(index=False)
    full = len(grid)
    first = companies.set_index("ric")["first_price_date"]
    grid = grid.loc[grid["month_end"] >= grid["ric"].map(first)].reset_index(drop=True)
    return grid, full


def build_monthly_panel(ctx: RunContext, companies: pd.DataFrame, market: pd.DataFrame, fx: pd.DataFrame,
                        pe: pd.DataFrame, fundamentals: pd.DataFrame, expectations: pd.DataFrame,
                        industry: pd.DataFrame, last_month_end: pd.Timestamp) -> pd.DataFrame:
    log.info("Building monthly company panel (through %s)", last_month_end.date())
    grid, full = monthly_grid(companies, last_month_end)
    ctx.count("grid", "monthly_company_panel", full, len(grid), "removed months before first verified trading date")
    df = safe_merge(grid, companies[META_COLS + ["first_price_date"]], on="ric", how="left",
                    validate="many_to_one", name="monthly<-companies", ctx=ctx)

    # Market: latest priced observation on or before month end.
    mk = market.loc[market["has_price"], ["ric", "date", "close_price_local", "market_cap_usd", "total_return_pct"]]
    mk = mk.rename(columns={"date": "market_date", "total_return_pct": "market_date_total_return_pct"})
    df = asof_join(df, mk, left_on="month_end", right_on="market_date", by="ric",
                   max_age_days=config.MAX_AGE_DAYS["market"], name="monthly<-market", ctx=ctx)
    df["market_obs_age_days"] = (df["month_end"] - df["market_date"]).dt.days

    fxj = spot_asof(fx, df, "month_end", "trading_currency", config.MAX_AGE_DAYS["fx"])
    df["fx_local_per_usd"] = fxj["fx_local_per_usd"].values
    df["fx_date"] = pd.to_datetime(fxj["fx_date"].values)
    df["close_price_usd"] = df["close_price_local"] / df["fx_local_per_usd"]

    p = pe[["ric", "available_date", "historical_pe", "date"]].rename(
        columns={"available_date": "pe_available_date", "date": "pe_date"})
    df = asof_join(df, p, left_on="month_end", right_on="pe_available_date", by="ric",
                   max_age_days=config.MAX_AGE_DAYS["historical_pe"], name="monthly<-historical_pe", ctx=ctx)
    df["pe_age_days"] = (df["month_end"] - df["pe_available_date"]).dt.days

    # Fundamentals: income-statement block and balance-sheet/cash-flow block.
    f = fundamentals.loc[fundamentals["pit_eligible"]]
    is_cols = {"fiscal_period_end": "is_fiscal_period_end", "fiscal_year": "is_fiscal_year",
               "fiscal_quarter": "is_fiscal_quarter", "income_statement_announcement_date": "is_announcement_date",
               "is_available_date": "is_available_date", "revenue_usd": "revenue_usd", "cogs_usd": "cogs_usd",
               "gross_profit_usd": "gross_profit_usd", "gross_margin_pct": "gross_margin_pct"}
    state = latest_known_state(f, "is_available_date")
    ctx.count("latest_known_state", "fundamentals(IS)", len(f), len(state), "periods that become newest-known")
    df = asof_join(df, state[["ric", *[c for c in is_cols if c != "ric"]]].rename(columns=is_cols),
                   left_on="month_end", right_on="is_available_date", by="ric",
                   max_age_days=config.MAX_AGE_DAYS["fundamentals"], name="monthly<-fundamentals_IS", ctx=ctx)
    bs_cols = {"fiscal_period_end": "bscf_fiscal_period_end", "fiscal_year": "bscf_fiscal_year",
               "fiscal_quarter": "bscf_fiscal_quarter", "bs_cf_available_date": "bscf_available_date",
               "bs_cf_availability_basis": "bscf_availability_basis", "inventory_usd": "inventory_usd",
               "ppe_net_usd": "ppe_net_usd", "capex_usd": "capex_ytd_reported_usd",
               "capex_ytd_outflow_usd": "capex_ytd_outflow_usd", "capex_period_usd": "capex_period_usd",
               "capex_period_months": "capex_period_months", "capex_derivation": "capex_derivation"}
    state_b = latest_known_state(f, "bs_cf_available_date")
    ctx.count("latest_known_state", "fundamentals(BS/CF)", len(f), len(state_b))
    df = asof_join(df, state_b[["ric", *bs_cols]].rename(columns=bs_cols), left_on="month_end",
                   right_on="bscf_available_date", by="ric", max_age_days=config.MAX_AGE_DAYS["fundamentals"],
                   name="monthly<-fundamentals_BSCF", ctx=ctx)
    for blk, av, fpe in [("is", "is_available_date", "is_fiscal_period_end"),
                         ("bscf", "bscf_available_date", "bscf_fiscal_period_end")]:
        df[f"{blk}_info_age_days"] = (df["month_end"] - df[av]).dt.days
        df[f"{blk}_period_age_days"] = (df["month_end"] - df[fpe]).dt.days
        df[f"{blk}_stale_flag"] = df[f"{blk}_info_age_days"] > config.FUNDAMENTALS_STALE_DAYS

    # Expectations: pivot each monthly snapshot (no cross-target combination).
    e = expectations.copy()
    e["col"] = e["metric"] + "_" + e["horizon"].str.lower()
    if e.duplicated(["ric", "as_of_date", "col"]).any():
        raise PipelineError("expectations: more than one target per company/snapshot/metric/horizon")
    vals = e.pivot(index=["ric", "as_of_date"], columns="col", values="value")
    cons = e.loc[e["metric"].str.endswith("_consensus")]
    tgts = cons.pivot(index=["ric", "as_of_date"], columns="col", values="target_period_end").add_suffix("_target")
    post = e.groupby(["ric", "as_of_date"])["post_announcement_flag"].sum().rename("expectations_post_announcement_n")
    cur = e.loc[e["currency"].notna()].groupby(["ric", "as_of_date"])["currency"].first().rename("estimate_currency")
    snap = pd.concat([vals, tgts, post, cur], axis=1).reset_index().rename(columns={"as_of_date": "expectations_as_of_date"})
    ctx.count("pivot", "expectations(snapshots)", len(e), len(snap))
    df = asof_join(df, snap, left_on="month_end", right_on="expectations_as_of_date", by="ric",
                   max_age_days=config.MAX_AGE_DAYS["expectations"], name="monthly<-expectations", ctx=ctx)
    df["expectations_age_days"] = (df["month_end"] - df["expectations_as_of_date"]).dt.days

    if len(industry):
        ctx.issue("warning", "monthly_company_panel", "industry_not_joined",
                  "industry data present but no alignment rules defined yet; not joined")
    else:
        ctx.issue("info", "monthly_company_panel", "industry_not_available",
                  "no industry series available; panel carries no industry columns")

    # Eligibility (transparent rules; nothing is dropped beyond pre-listing months).
    df["is_listed"] = df["month_end"] >= df["first_price_date"]
    df["has_current_price"] = df["market_date"].notna()
    df["has_pit_fundamentals"] = df["is_available_date"].notna()
    df["eligible_for_market_analysis"] = df["is_listed"] & df["has_current_price"]
    df["eligible_for_fundamental_analysis"] = df["has_pit_fundamentals"] & ~df["is_stale_flag"]
    df["period"] = assign_period(df["month_end"])
    df = df.sort_values(["ric", "month_end"], kind="mergesort").reset_index(drop=True)
    assert_unique(ctx, df, config.PRIMARY_KEYS["monthly_company_panel"], "monthly_company_panel")
    if len(df) != len(grid):
        raise PipelineError("monthly panel row count changed during joins")
    lead = META_COLS + ["month_end", "period", "is_listed", "eligible_for_market_analysis",
                        "eligible_for_fundamental_analysis"]
    df = df[lead + [c for c in df.columns if c not in lead]]
    ctx.count("build", "monthly_company_panel", len(grid), len(df))
    return df
