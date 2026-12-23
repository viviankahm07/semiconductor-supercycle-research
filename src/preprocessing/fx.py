"""Clean FX rates and provide USD conversion helpers.

Quotation convention (verified from the collector and the data ranges):
    local_per_usd = units of local currency per 1 USD (e.g. USD/KRW ~ 1,300)
    usd_per_local = 1 / local_per_usd

Conversion methodology (documented in project-notes/preprocessing.md):
    * Values already in USD are never converted (fundamentals, market cap).
    * Stock variables (balance sheet, prices at a date): spot rate at the
      observation date (latest quote on or before that date).
    * Flow variables (quarterly revenue, EPS): average of daily midpoints over
      the fiscal period being measured.
    * Forecast snapshots: spot rate at the forecast observation date.
    USD = local_value / local_per_usd.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing import config
from preprocessing.common import RunContext, assert_unique, assign_period, log, read_raw_csv

DATASET = "fx_data"


def clean_fx(ctx: RunContext) -> pd.DataFrame:
    log.info("Cleaning FX data")
    raw = read_raw_csv(config.RAW_FILES["fx"])
    ctx.count("load", DATASET, None, len(raw), "fx_rates_master.csv")
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    for c in ["bid", "ask", "local_per_usd", "usd_per_local"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.rename(columns={"ric": "fx_ric", "pair": "pair_raw"})
    df["currency"] = df["currency"].str.upper().str.strip()
    unknown = sorted(set(df["currency"]) - set(config.FX_CURRENCIES))
    if unknown:
        ctx.issue("critical", DATASET, "unexpected_currency", f"{unknown}")
    df["base_currency"] = "USD"
    df["quote_currency"] = df["currency"]
    df["pair_id"] = "USD" + df["currency"]
    df["quotation"] = "local_per_usd"
    assert_unique(ctx, df, config.PRIMARY_KEYS["fx_data"], DATASET)

    valid = np.isfinite(df["bid"]) & np.isfinite(df["ask"]) & (df["bid"] > 0) & (df["ask"] >= df["bid"])
    df["valid_quote"] = valid
    mid = (df["bid"] + df["ask"]) / 2
    recomputed = mid.where(valid)
    bad = ~np.isclose(recomputed, df["local_per_usd"], equal_nan=True)
    if bad.any():
        ctx.issue("critical", DATASET, "midpoint_mismatch", f"{int(bad.sum())} midpoints differ from (bid+ask)/2")
    inv = ~np.isclose(df["usd_per_local"] * df["local_per_usd"], 1.0) & df["local_per_usd"].notna()
    if inv.any():
        ctx.issue("critical", DATASET, "inverse_mismatch", f"{int(inv.sum())} inverse rates inconsistent")
    # Direction sanity check: every rate must sit in its currency's plausible
    # local-per-USD band (an inverted quote would be far outside it).
    for cur, g in df.groupby("currency"):
        band = config.FX_PLAUSIBLE_LOCAL_PER_USD.get(cur)
        if band is None:
            ctx.issue("critical", DATASET, "quote_direction", f"{cur}: no plausibility band configured")
            continue
        out = g["local_per_usd"].notna() & ~g["local_per_usd"].between(*band)
        if out.any():
            ctx.issue("critical", DATASET, "quote_direction",
                      f"{cur}: {int(out.sum())} rates outside {band[0]}-{band[1]} local per USD; "
                      "quotation direction suspect")
    if "EUR" in set(df["currency"]):
        ctx.issue("info", DATASET, "eur_inverted_quote",
                  "EUR= is quoted by LSEG as USD per EUR; stored inverted as EUR per USD by the collector "
                  "(raw quotes in data/raw/fx_rates_eur_raw_quotes.csv)")
    df["spread_bps"] = (df["ask"] - df["bid"]) / mid * 1e4
    df = df.sort_values(["currency", "date"], kind="mergesort").reset_index(drop=True)
    df["daily_change_pct"] = df.groupby("currency")["local_per_usd"].pct_change() * 100
    df["large_move_flag"] = df["daily_change_pct"].abs() > 3
    for cur, n in df.loc[df["large_move_flag"]].groupby("currency").size().items():
        ctx.issue("info", DATASET, "large_fx_move", f"{cur}: {n} daily moves >3% (retained)", n)
    weekend = df["date"].dt.dayofweek >= 5
    if weekend.any():
        ctx.issue("info", DATASET, "weekend_quotes",
                  f"{int(weekend.sum())} weekend-dated quotes retained (CNY Sunday / TWD Saturday "
                  "make-up trading days)", int(weekend.sum()))
    df["period"] = assign_period(df["date"])
    df["source_file"] = config.RAW_FILES["fx"].name
    df = df.drop(columns=["daily_change_pct"])
    cols = ["currency", "date", "period", "pair_id", "base_currency", "quote_currency", "quotation",
            "fx_ric", "pair_raw", "bid", "ask", "local_per_usd", "usd_per_local", "valid_quote",
            "spread_bps", "large_move_flag", "source_file"]
    df = df[cols]
    ctx.count("clean", DATASET, len(raw), len(df))
    return df


def usd_rate_table(fx: pd.DataFrame) -> pd.DataFrame:
    """Valid daily midpoints plus a USD row (rate 1.0) is NOT added here;
    callers treat USD explicitly."""
    return fx.loc[fx["valid_quote"], ["currency", "date", "local_per_usd"]].copy()


def spot_asof(fx: pd.DataFrame, keys: pd.DataFrame, date_col: str, currency_col: str,
              max_age_days: int) -> pd.DataFrame:
    """Latest valid FX midpoint on or before each row's date.

    Returns a frame aligned with `keys` with columns fx_local_per_usd and
    fx_date. USD rows get 1.0; currencies without FX data (e.g. EUR) get NaN."""
    rates = usd_rate_table(fx).rename(columns={"date": "fx_date", "currency": currency_col})
    k = keys[[currency_col, date_col]].reset_index(drop=True).copy()
    k["_order"] = np.arange(len(k))
    k[date_col] = pd.to_datetime(k[date_col])
    out = pd.DataFrame({"_order": k["_order"]})
    out["fx_local_per_usd"] = np.nan
    out["fx_date"] = pd.NaT
    mask = k[currency_col].isin(config.FX_CURRENCIES) & k[date_col].notna()
    if mask.any():
        sub = k.loc[mask].sort_values(date_col, kind="mergesort")
        joined = pd.merge_asof(sub, rates.sort_values("fx_date"), left_on=date_col,
                               right_on="fx_date", by=currency_col, direction="backward",
                               tolerance=pd.Timedelta(days=max_age_days))
        joined = joined.set_index("_order")
        out.loc[joined.index, "fx_local_per_usd"] = joined["local_per_usd"].values
        out.loc[joined.index, "fx_date"] = joined["fx_date"].values
    usd = (k[currency_col] == "USD") & k[date_col].notna()
    out.loc[usd, "fx_local_per_usd"] = 1.0
    out.loc[usd, "fx_date"] = k.loc[usd, date_col].values
    return out.drop(columns="_order")


def period_average(fx: pd.DataFrame, currency: str, start: pd.Timestamp, end: pd.Timestamp) -> tuple[float, int]:
    """Mean of valid daily local_per_usd midpoints in [start, end]."""
    if currency == "USD":
        return 1.0, 0
    sub = fx.loc[(fx["currency"] == currency) & fx["valid_quote"] &
                 (fx["date"] >= start) & (fx["date"] <= end), "local_per_usd"]
    return (float(sub.mean()) if len(sub) else np.nan), int(len(sub))
