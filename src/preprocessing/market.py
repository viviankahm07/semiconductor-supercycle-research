"""Clean daily market data and monthly historical P/E.

Market data is kept at each company's own trading calendar. No prices or
returns are interpolated, forward-filled or synthesized. P/E remains monthly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing import config
from preprocessing.common import RunContext, assert_unique, assign_period, log, read_raw_csv

DATASET = "market_data"
MARKET_VALUE_COLS = ["close_price_local", "total_return_pct", "market_cap_usd"]


def _check_universe(ctx: RunContext, df: pd.DataFrame, dataset: str) -> None:
    unknown = sorted(set(df["ric"]) - set(config.UNIVERSE))
    if unknown:
        ctx.issue("critical", dataset, "unexpected_company", f"RICs outside universe: {unknown}")
    missing = sorted(set(config.UNIVERSE) - set(df["ric"]))
    if missing:
        ctx.issue("warning", dataset, "missing_company", f"universe RICs absent: {missing}")
    if "subsector" in df:
        wrong = df.loc[df["subsector"] != df["ric"].map(config.RIC_TO_SUBSECTOR), "ric"].unique()
        if len(wrong):
            ctx.issue("critical", dataset, "unexpected_subsector",
                      f"subsector differs from configured mapping for {sorted(wrong)}")


def clean_market(ctx: RunContext) -> pd.DataFrame:
    log.info("Cleaning market data")
    raw = read_raw_csv(config.RAW_FILES["market"], dtype={"ric": str})
    ctx.count("load", DATASET, None, len(raw), "market_data_master.csv")
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df["ric"] = df["ric"].str.strip()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    if df["date"].isna().any():
        ctx.issue("critical", DATASET, "invalid_date", f"{int(df['date'].isna().sum())} unparseable dates")
    for c in MARKET_VALUE_COLS + ["historical_pe"]:
        before = df[c].notna().sum()
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].notna().sum() != before:
            ctx.issue("critical", DATASET, "numeric_parse_failure", f"{c}: values lost when parsing")
    _check_universe(ctx, df, DATASET)

    # Historical P/E was merged into the market master by collect_historical_pe.py
    # --merge-only. It is kept once, in the standalone monthly P/E dataset.
    # Rows that carried only P/E (non-trading dates) are removed here, after
    # verifying they are fully represented in historical_pe_master.csv.
    pe = read_raw_csv(config.RAW_FILES["historical_pe"], dtype={"ric": str})
    pe["date"] = pd.to_datetime(pe["date"])
    in_mkt = df.loc[df["historical_pe"].notna(), ["ric", "date", "historical_pe"]]
    chk = in_mkt.merge(pe[["ric", "date", "historical_pe"]], on=["ric", "date"], how="outer",
                       suffixes=("_mkt", "_pe"), indicator=True, validate="one_to_one")
    mismatch = (chk["_merge"] != "both") | ~np.isclose(chk["historical_pe_mkt"], chk["historical_pe_pe"])
    if mismatch.any():
        ctx.issue("critical", DATASET, "pe_duplicate_mismatch",
                  f"{int(mismatch.sum())} P/E values differ between market master and P/E master")
    else:
        ctx.issue("info", DATASET, "pe_already_merged",
                  f"market master P/E identical to historical_pe_master.csv ({len(chk)} rows); "
                  "dropped from cleaned market data to avoid a second merge")
    pe_only = df[MARKET_VALUE_COLS].isna().all(axis=1)
    n0 = len(df)
    df = df.loc[~pe_only].drop(columns=["historical_pe"]).copy()
    ctx.count("drop_pe_only_rows", DATASET, n0, len(df), f"{int(pe_only.sum())} P/E-only non-trading rows")

    df = df.rename(columns={"currency": "trading_currency"})
    df = df.sort_values(["ric", "date"], kind="mergesort").reset_index(drop=True)
    assert_unique(ctx, df, config.PRIMARY_KEYS["market_data"], DATASET)

    # Return units: TR.TotalReturn1D is a daily percentage return.
    df["total_return_decimal"] = df["total_return_pct"] / 100.0
    df["has_price"] = df["close_price_local"].notna()
    df["has_total_return"] = df["total_return_pct"].notna()
    df["has_market_cap"] = df["market_cap_usd"].notna()

    g = df.groupby("ric", sort=False)
    priced = df.loc[df["has_price"], ["ric", "date"]]
    first_price = priced.groupby("ric")["date"].min()
    df["first_price_date"] = df["ric"].map(first_price)
    df["is_first_listing_day"] = df["date"].eq(df["first_price_date"]) & df["has_price"]
    df["before_first_price"] = df["date"] < df["first_price_date"]

    # Interval covered by each daily return = previous priced observation -> date.
    prev_priced = (df["date"].where(df["has_price"]).groupby(df["ric"]).shift(1))
    prev_priced = prev_priced.groupby(df["ric"]).ffill()  # bookkeeping of dates only
    df["prev_price_date"] = prev_priced
    df["days_since_prev_price"] = (df["date"] - df["prev_price_date"]).dt.days
    df["trading_gap_flag"] = df["days_since_prev_price"] > config.MARKET_GAP_FLAG_DAYS
    df["extreme_return_flag"] = df["total_return_pct"].abs() > config.EXTREME_DAILY_RETURN_PCT
    df["price_without_return_flag"] = df["has_price"] & ~df["has_total_return"]
    df["market_cap_without_price_flag"] = df["has_market_cap"] & ~df["has_price"]
    df["price_without_market_cap_flag"] = df["has_price"] & ~df["has_market_cap"]
    df["nonpositive_value_flag"] = (df["close_price_local"] <= 0) | (df["market_cap_usd"] <= 0)

    # Unit verification: daily total return vs close-to-close price change.
    pchg = df.loc[df["has_price"]].groupby("ric")["close_price_local"].pct_change() * 100
    diff = (df.loc[pchg.index, "total_return_pct"] - pchg).abs()
    share_match = float((diff < 0.05).mean())
    ctx.issue("info", DATASET, "total_return_units",
              f"total_return_pct matches close-to-close % price change within 0.05pp for "
              f"{share_match:.1%} of observations => percent units; differences are dividend/"
              "corporate-action days")
    if share_match < 0.9:
        ctx.issue("critical", DATASET, "total_return_units",
                  "total return does not behave like a daily percent return")

    for flag, sev in [("trading_gap_flag", "info"), ("extreme_return_flag", "info"),
                      ("price_without_return_flag", "info"),
                      ("market_cap_without_price_flag", "info"),
                      ("price_without_market_cap_flag", "info"),
                      ("nonpositive_value_flag", "critical")]:
        for ric, n in df.loc[df[flag].fillna(False)].groupby("ric").size().items():
            ctx.issue(sev, DATASET, flag, f"{n} rows flagged", n, ric)

    df["period"] = assign_period(df["date"])
    out_of_range = df["period"].isna()
    if out_of_range.any():
        ctx.issue("warning", DATASET, "date_outside_periods", f"{int(out_of_range.sum())} rows", int(out_of_range.sum()))
    df["source_file"] = config.RAW_FILES["market"].name
    df = df.drop(columns=["first_price_date"])
    cols = ["ric", "company", "subsector", "date", "period", "trading_currency",
            "close_price_local", "total_return_pct", "total_return_decimal", "market_cap_usd",
            "has_price", "has_total_return", "has_market_cap", "is_first_listing_day",
            "before_first_price", "prev_price_date", "days_since_prev_price", "trading_gap_flag",
            "extreme_return_flag", "price_without_return_flag", "market_cap_without_price_flag",
            "price_without_market_cap_flag", "nonpositive_value_flag", "source_file"]
    df = df[cols]
    ctx.count("clean", DATASET, len(raw), len(df))
    return df


def trading_calendars(market: pd.DataFrame) -> dict[str, np.ndarray]:
    """Observed trading dates per company (dates with a price)."""
    cal = {}
    for ric, g in market.loc[market["has_price"]].groupby("ric"):
        cal[ric] = np.sort(g["date"].values.astype("datetime64[ns]"))
    return cal


def clean_historical_pe(ctx: RunContext, market: pd.DataFrame) -> pd.DataFrame:
    log.info("Cleaning historical P/E")
    ds = "historical_pe"
    raw = read_raw_csv(config.RAW_FILES["historical_pe"], dtype={"ric": str})
    ctx.count("load", ds, None, len(raw), "historical_pe_master.csv")
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    df["historical_pe"] = pd.to_numeric(df["historical_pe"], errors="coerce")
    if df["historical_pe"].isna().any():
        ctx.issue("warning", ds, "missing_value", "rows with missing P/E present in source")
    _check_universe(ctx, df, ds)
    df = df.rename(columns={"currency": "trading_currency"})
    df = df.sort_values(["ric", "date"], kind="mergesort").reset_index(drop=True)
    assert_unique(ctx, df, config.PRIMARY_KEYS["historical_pe"], ds)
    month = df["date"].dt.to_period("M")
    if df.assign(m=month).duplicated(["ric", "m"]).any():
        ctx.issue("critical", ds, "frequency", "more than one P/E observation in a month")

    zero_or_neg = df["historical_pe"] <= 0
    if zero_or_neg.any():
        ctx.issue("critical", ds, "nonpositive_pe", f"{int(zero_or_neg.sum())} nonpositive P/E values")
    df["pe_month"] = month.dt.to_timestamp("M")
    # Missing months are recorded by the coverage diagnostics; they are not filled.
    trade_dates = market.loc[market["has_price"], ["ric", "date"]].assign(_t=True)
    df = df.merge(trade_dates, on=["ric", "date"], how="left", validate="one_to_one")
    df["on_trading_date"] = df.pop("_t").notna()
    # Vendor values repeated unchanged for consecutive months (e.g. JCET during
    # its 2015-16 suspension) are kept but flagged as possibly stale.
    df["repeated_value_flag"] = df.groupby("ric")["historical_pe"].diff().eq(0)
    df["extreme_pe_flag"] = df["historical_pe"] > 200
    for flag in ["repeated_value_flag", "extreme_pe_flag"]:
        for ric, n in df.loc[df[flag]].groupby("ric").size().items():
            ctx.issue("info", ds, flag, f"{n} monthly P/E values flagged", n, ric)
    n_off = int((~df["on_trading_date"]).sum())
    ctx.issue("info", ds, "pe_on_non_trading_date",
              f"{n_off} P/E observations dated on a non-trading day of the company's exchange "
              "(month-end vendor date); kept at their original date", n_off)
    # Market-derived ratio observed at that date's close.
    df["available_date"] = df["date"]
    df["period"] = assign_period(df["date"])
    df["pe_definition"] = "TR.PE (LSEG trailing P/E; denominator definition unverified, see V06)"
    df["source_file"] = config.RAW_FILES["historical_pe"].name
    cols = ["ric", "company", "subsector", "date", "pe_month", "period", "trading_currency",
            "historical_pe", "available_date", "on_trading_date", "repeated_value_flag",
            "extreme_pe_flag", "pe_definition", "source_file"]
    df = df[cols]
    ctx.count("clean", ds, len(raw), len(df))
    return df
