"""Clean historical I/B/E/S consensus expectations and I/B/E/S actuals.

Both stay in long format. No revisions or surprises are calculated. The date
an estimate was observed (as_of_date) is kept separate from the fiscal period
it forecasts (target_period_end). I/B/E/S period ends are standardized month
ends and are mapped to fundamentals' fiscal period ends only in the panels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing import config
from preprocessing.common import (RunContext, assert_unique, assign_period, log, next_session,
                                  read_raw_csv)

UNITS = {
    "revenue_consensus": "currency_units", "capex_consensus": "currency_units",
    "revenue_stddev": "currency_units", "eps_consensus": "currency_per_share",
    "eps_stddev": "currency_per_share", "revenue_analyst_count": "analysts",
    "eps_analyst_count": "analysts", "revenue_actual": "currency_units",
    "eps_actual": "currency_per_share",
}
BASE_METRIC = {  # which consensus a dispersion/count series describes
    "revenue_stddev": "revenue_consensus", "revenue_analyst_count": "revenue_consensus",
    "eps_stddev": "eps_consensus", "eps_analyst_count": "eps_consensus",
}


def _infer_currency_by_series(df: pd.DataFrame, value_col: str = "currency") -> pd.Series:
    """For rows lacking currency metadata: the unique currency observed for the
    same company and metric family elsewhere. NaN when ambiguous."""
    fam = df["metric"].str.split("_").str[0]
    known = df.loc[df[value_col].notna()].assign(_fam=fam)
    uniq = known.groupby(["ric", "_fam"])[value_col].agg(lambda s: s.unique()[0] if s.nunique() == 1 else np.nan)
    return pd.Series([uniq.get((r, f), np.nan) for r, f in zip(df["ric"], fam)], index=df.index)


def clean_expectations(ctx: RunContext, actual_report_dates: pd.DataFrame | None) -> pd.DataFrame:
    log.info("Cleaning historical expectations")
    ds = "expectations"
    raw = read_raw_csv(config.RAW_FILES["expectations"], dtype={"ric": str})
    ctx.count("load", ds, None, len(raw), "expectations_master.csv")
    df = raw.copy()
    df["as_of_date"] = pd.to_datetime(df["as_of_date"], format="%Y-%m-%d", errors="coerce")
    df["target_period_end"] = pd.to_datetime(df["target_period_end"], format="%Y-%m-%d", errors="coerce")
    df["estimate"] = pd.to_numeric(df["estimate"], errors="coerce")
    for c in ["as_of_date", "target_period_end", "estimate"]:
        n = int(df[c].isna().sum())
        if n:
            ctx.issue("critical" if c != "estimate" else "warning", ds, f"missing_{c}", f"{n} rows", n)
    unknown = sorted(set(df["ric"]) - set(config.UNIVERSE))
    if unknown:
        ctx.issue("critical", ds, "unexpected_company", f"{unknown}")
    df = df.rename(columns={"field": "source_field", "estimate": "value"})
    df["horizon_type"] = np.where(df["horizon"].str.startswith("FY"), "fiscal_year", "fiscal_quarter")
    df["units"] = df["metric"].map(UNITS)
    if df["units"].isna().any():
        ctx.issue("critical", ds, "unknown_metric", f"{sorted(df.loc[df['units'].isna(), 'metric'].unique())}")
    df = df.sort_values(config.PRIMARY_KEYS["expectations"], kind="mergesort").reset_index(drop=True)
    assert_unique(ctx, df, config.PRIMARY_KEYS["expectations"], ds)

    # Currency.
    is_count = df["units"] == "analysts"
    df["currency_status"] = np.select(
        [is_count, df["currency"].notna()], ["not_applicable", "provider_metadata"], "missing")
    inferred = _infer_currency_by_series(df.loc[~is_count])
    df["currency_inferred"] = pd.Series(np.nan, index=df.index, dtype="object")
    miss = (df["currency_status"] == "missing")
    df.loc[miss, "currency_inferred"] = inferred.reindex(df.index)[miss]
    df["currency_inferred_method"] = np.where(
        miss & df["currency_inferred"].notna(),
        "unique currency of same company/metric family; NOT provider-verified (E14)", None)
    if miss.any():
        ctx.issue("warning", ds, "missing_currency_metadata",
                  f"{int(miss.sum())} monetary estimates lack currency metadata "
                  f"(metrics: {sorted(df.loc[miss, 'metric'].unique())}); raw currency left blank, "
                  "candidate stored in currency_inferred", int(miss.sum()))
    multi = df.loc[df["currency"].notna()].groupby("ric")["currency"].nunique()
    for ric in multi[multi > 1].index:
        ctx.issue("critical", ds, "currency_inconsistency", "more than one estimate currency", ric=ric)
    listing_mismatch = df["currency"].notna() & (df["currency"] != df["listing_currency"])
    for ric in df.loc[listing_mismatch, "ric"].unique():
        ctx.issue("info", ds, "estimate_currency_differs_from_listing",
                  f"estimates in {df.loc[df.ric == ric, 'currency'].dropna().iloc[0]} vs listing "
                  f"{df.loc[df.ric == ric, 'listing_currency'].iloc[0]}", ric=ric)

    # Analyst coverage and dispersion reliability.
    key = ["ric", "horizon", "as_of_date", "target_period_end"]
    for base in ["revenue", "eps"]:
        cons = df.loc[df["metric"] == f"{base}_consensus", key].assign(_c=True)
        cnt = df.loc[df["metric"] == f"{base}_analyst_count", key + ["value"]].rename(columns={"value": "_n"})
        sd = df.loc[df["metric"] == f"{base}_stddev", key].assign(_s=True)
        m = cons.merge(cnt, on=key, how="left", validate="one_to_one").merge(sd, on=key, how="left", validate="one_to_one")
        no_cnt = int(m["_n"].isna().sum())
        if no_cnt:
            ctx.issue("warning", ds, "missing_analyst_count", f"{base}: {no_cnt} consensus rows without analyst count", no_cnt)
        single = int((m["_n"] == 1).sum())
        ctx.issue("info", ds, "single_analyst_consensus", f"{base}: {single} consensus values based on one analyst", single)
        no_sd = int(m["_s"].isna().sum())
        if no_sd:
            ctx.issue("info", ds, "missing_stddev", f"{base}: {no_sd} consensus rows without std dev", no_sd)
    cnt_all = df.loc[is_count, key + ["metric", "value"]].copy()
    cnt_all["metric"] = cnt_all["metric"].str.replace("_analyst_count", "_stddev")
    df = df.merge(cnt_all.rename(columns={"value": "_n_for_sd"}), on=key + ["metric"], how="left", validate="many_to_one")
    df["stddev_unreliable_flag"] = df["metric"].str.endswith("_stddev") & (df["_n_for_sd"].isna() | (df["_n_for_sd"] < 3))
    df = df.drop(columns="_n_for_sd")

    # Unexpected values.
    nonpos = df["metric"].isin(["revenue_consensus", "capex_consensus", "revenue_stddev", "eps_stddev"]) & (df["value"] < 0)
    df["unexpected_value_flag"] = nonpos | (is_count & ((df["value"] < 1) | (df["value"] % 1 != 0)))
    zero_rev = (df["metric"] == "revenue_consensus") & (df["value"] == 0)
    df.loc[zero_rev, "unexpected_value_flag"] = True
    if df["unexpected_value_flag"].any():
        ctx.issue("warning", ds, "unexpected_value", f"{int(df['unexpected_value_flag'].sum())} rows", int(df["unexpected_value_flag"].sum()))
    # Abrupt scale changes for the same target (possible unit errors), revenue/capex only.
    s = df["metric"].isin(["revenue_consensus", "capex_consensus"])
    grp = df.loc[s].groupby(["ric", "metric", "horizon", "target_period_end"])["value"]
    ratio = (df.loc[s, "value"] / grp.shift(1)).abs()
    df["abrupt_scale_change_flag"] = False
    df.loc[ratio.index, "abrupt_scale_change_flag"] = (ratio > 5) | (ratio < 0.2)
    n_abrupt = int(df["abrupt_scale_change_flag"].sum())
    if n_abrupt:
        ctx.issue("warning", ds, "abrupt_scale_change", f"{n_abrupt} same-target estimates changed by >5x month on month", n_abrupt)

    # Target-period consistency.
    tgt = df.groupby(["ric", "metric", "horizon"])["target_period_end"].diff().dt.days
    df["target_regression_flag"] = tgt < 0
    n_reg = int(df["target_regression_flag"].sum())
    if n_reg:
        ctx.issue("warning", ds, "target_period_regression",
                  f"{n_reg} rows where the target period moves backwards as as_of_date advances", n_reg)
    wide = df.loc[df["metric"].isin(["revenue_consensus"])].pivot_table(
        index=["ric", "as_of_date"], columns="horizon", values="target_period_end", aggfunc="first")
    if {"FQ1", "FQ2"} <= set(wide.columns):
        bad = (wide["FQ2"] <= wide["FQ1"]).sum()
        if bad:
            ctx.issue("warning", ds, "inconsistent_forecast_targets", f"{int(bad)} snapshots with FQ2 target <= FQ1 target", int(bad))
    if {"FQ1", "FY1"} <= set(wide.columns):
        bad = (wide["FY1"] < wide["FQ1"]).sum()
        if bad:
            ctx.issue("info", ds, "fy1_before_fq1",
                      f"{int(bad)} snapshots where FY1 target precedes FQ1 target (FY ended, FQ1 already next year)", int(bad))
    # Consensus companions should share the consensus target period.
    for comp, base in BASE_METRIC.items():
        a = df.loc[df["metric"] == comp, ["ric", "horizon", "as_of_date", "target_period_end"]]
        b = df.loc[df["metric"] == base, ["ric", "horizon", "as_of_date", "target_period_end"]].assign(_ok=True)
        m = a.merge(b, on=["ric", "horizon", "as_of_date", "target_period_end"], how="left", validate="one_to_one")
        n = int(m["_ok"].isna().sum())
        if n:
            ctx.issue("warning", ds, "companion_target_mismatch", f"{comp}: {n} rows whose target differs from {base}", n)

    # Target period ended but not yet reported vs. estimate after the result was published.
    df["target_period_ended_flag"] = df["target_period_end"] < df["as_of_date"]
    df["post_announcement_flag"] = False
    df["target_report_date"] = pd.NaT
    if actual_report_dates is not None and len(actual_report_dates):
        rep = actual_report_dates.rename(columns={"report_date": "target_report_date"})
        df = df.drop(columns="target_report_date").merge(
            rep, on=["ric", "target_period_end"], how="left", validate="many_to_one")
        df["post_announcement_flag"] = df["target_report_date"].notna() & (df["as_of_date"] > df["target_report_date"])
        n_post = int(df["post_announcement_flag"].sum())
        if n_post:
            by = df.loc[df["post_announcement_flag"]].groupby("horizon").size().to_dict()
            ctx.issue("warning", ds, "forecast_after_target_reported",
                      f"{n_post} estimates observed after the I/B/E/S report date of their target period {by}; "
                      "retained and flagged (exclude from strict pre-announcement use)", n_post)

    df["available_date"] = df["as_of_date"]
    df["availability_basis"] = "consensus calculation date (monthly snapshot)"
    df["period"] = assign_period(df["as_of_date"])
    df["target_period"] = assign_period(df["target_period_end"])
    df["source_file"] = config.RAW_FILES["expectations"].name
    cols = ["ric", "company", "subsector", "metric", "horizon", "horizon_type", "as_of_date",
            "available_date", "target_period_end", "value", "units", "currency", "currency_status",
            "currency_inferred", "currency_inferred_method", "listing_currency", "source_field",
            "period", "target_period", "target_period_ended_flag", "target_report_date",
            "post_announcement_flag", "stddev_unreliable_flag", "unexpected_value_flag",
            "abrupt_scale_change_flag", "target_regression_flag", "availability_basis", "source_file"]
    df = df[cols].sort_values(config.PRIMARY_KEYS["expectations"], kind="mergesort").reset_index(drop=True)
    ctx.count("clean", ds, len(raw), len(df))
    if len(df) != len(raw):
        raise RuntimeError("expectations row count changed during cleaning")
    return df


def clean_ibes_actuals(ctx: RunContext, calendars: dict) -> pd.DataFrame:
    log.info("Cleaning I/B/E/S actuals")
    ds = "ibes_actuals"
    raw = read_raw_csv(config.RAW_FILES["ibes_actuals"], dtype={"ric": str, "report_timestamp": str})
    ctx.count("load", ds, None, len(raw), "ibes_actuals_master.csv")
    df = raw.copy()
    df["target_period_end"] = pd.to_datetime(df["target_period_end"], format="%Y-%m-%d", errors="coerce")
    df["report_timestamp_raw"] = df["report_timestamp"]
    df["report_datetime"] = pd.to_datetime(df["report_timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    if df["report_datetime"].isna().any():
        ctx.issue("critical", ds, "invalid_report_timestamp", f"{int(df['report_datetime'].isna().sum())} rows")
    df["report_date"] = df["report_datetime"].dt.normalize()
    df["actual"] = pd.to_numeric(df["actual"], errors="coerce")
    df = df.rename(columns={"field": "source_field", "actual": "value"})
    df["units"] = df["metric"].map(UNITS)
    df = df.sort_values(config.PRIMARY_KEYS["ibes_actuals"], kind="mergesort").reset_index(drop=True)
    assert_unique(ctx, df, config.PRIMARY_KEYS["ibes_actuals"], ds)

    df["currency_status"] = np.where(df["currency"].notna(), "provider_metadata", "missing")
    inferred = _infer_currency_by_series(df)
    df["currency_inferred"] = np.where(df["currency"].isna(), inferred, None)
    df["currency_inferred_method"] = np.where(
        df["currency"].isna() & pd.notna(df["currency_inferred"]),
        "unique currency of same company/metric family; NOT provider-verified", None)
    n_miss = int(df["currency"].isna().sum())
    if n_miss:
        ctx.issue("warning", ds, "missing_currency_metadata",
                  f"{n_miss} actuals lack currency metadata (one timed-out EPS currency request); "
                  "candidate in currency_inferred", n_miss)
    multi = df.loc[df["currency"].notna()].groupby("ric")["currency"].nunique()
    for ric in multi[multi > 1].index:
        ctx.issue("critical", ds, "currency_inconsistency", "more than one actual currency", ric=ric)

    df["report_lag_days"] = (df["report_date"] - df["target_period_end"]).dt.days
    early = df["report_lag_days"] < 0
    if early.any():
        ctx.issue("warning", ds, "report_before_period_end",
                  f"{int(early.sum())} actuals reported before the standardized period end "
                  "(I/B/E/S month-end vs 52/53-week fiscal calendar)", int(early.sum()))
    df["late_report_flag"] = df["report_lag_days"] > config.LATE_ANNOUNCEMENT_DAYS
    # Timestamps have no explicit timezone (E10): usable from the next session
    # strictly after the report calendar date.
    df["available_date"], df["availability_basis"] = next_session(df["report_date"], df["ric"], calendars)
    df["accounting_basis"] = "I/B/E/S actual (analyst-comparable basis; GAAP vs adjusted not verified, E09)"
    df["period_by_fiscal_end"] = assign_period(df["target_period_end"])
    df["period_by_availability"] = assign_period(df["available_date"])
    df["source_file"] = config.RAW_FILES["ibes_actuals"].name
    cols = ["ric", "company", "subsector", "metric", "target_period_end", "report_timestamp_raw",
            "report_datetime", "report_date", "available_date", "availability_basis", "value", "units",
            "currency", "currency_status", "currency_inferred", "currency_inferred_method",
            "listing_currency", "source_field", "accounting_basis", "report_lag_days",
            "late_report_flag", "period_by_fiscal_end", "period_by_availability", "source_file"]
    df = df[cols]
    ctx.count("clean", ds, len(raw), len(df))
    return df


def actual_report_dates(ibes: pd.DataFrame) -> pd.DataFrame:
    """Earliest I/B/E/S report date per company and standardized target period."""
    return (ibes.groupby(["ric", "target_period_end"], as_index=False)["report_date"].min())


def fiscal_year_end_months(expectations: pd.DataFrame) -> pd.DataFrame:
    """Fiscal year-end month per company from I/B/E/S FY1 target periods."""
    fy = expectations.loc[expectations["horizon"] == "FY1", ["ric", "target_period_end"]].drop_duplicates()
    fy["m"] = fy["target_period_end"].dt.month
    out = fy.groupby("ric")["m"].agg(lambda s: int(s.mode().iloc[0])).rename("fiscal_year_end_month")
    share = fy.groupby("ric")["m"].agg(lambda s: float((s == s.mode().iloc[0]).mean())).rename("fye_month_consistency")
    return pd.concat([out, share], axis=1).reset_index()
