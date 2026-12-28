"""Section 1.7 Valuation (monthly).

    PE_m          = Price_m / TrailingEPS_m       -> provider TR.PE (historical_pe), not recomputed
    EY_m          = 1 / PE_m
    RelativePE_m  = PE_m / Median(PE_{m-L}, ..., PE_{m-1})
    z^PE_m        = (PE_m - mu_{m-1}) / sigma_{m-1}  (mu, sigma over the same window m-L ... m-1)
    SY_m          = Revenue^TTM_m / MarketCap_m   (optional signal)

* The window excludes month m and counts calendar months, so a missing month
  is a missing observation, not a skipped row. Only DISTINCT vendor P/E
  observations enter the window: a value the monthly panel carried forward
  from the previous month (same ``pe_date``) is not a new observation, and
  values with ``repeated_value_flag`` (JCET suspension) are excluded.
* L and the minimum observation count are unresolved (U01/U02).
* Revenue^TTM is the sum of the last four fiscal quarters of revenue_usd
  (consecutive by fiscal identifier), available on the latest of the four
  income-statement availability dates, aligned to month-ends like every other
  quarterly signal. Market capitalisation is USD (TR.CompanyMarketCap), so
  both sides are USD.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering import config
from signal_engineering.common import Issues, QFrame, add_flag, empty_flags, merge_flags, safe_div, tag_flags
from signal_engineering.quarterly_base import availability

SECTION = "1.7"


def add_ttm_revenue(qf: QFrame) -> None:
    parts = [qf.lag("revenue_usd", k) for k in range(4)]
    ttm = sum(parts)
    av = availability(qf, [("revenue", k) for k in range(4)])
    f = empty_flags(qf.index)
    for k in range(1, 4):
        f = add_flag(f, ~qf.exists(k), "lag_period_absent")
    qf.add_signal("revenue_ttm_usd", ttm, av, f, [0, 1, 2, 3], SECTION)


def valuation_signals(monthly: pd.DataFrame, pe_clean: pd.DataFrame, ttm: pd.Series, issues: Issues,
                      lookback: int = config.VALUATION_LOOKBACK_MONTHS,
                      min_obs: int = config.VALUATION_MIN_OBS) -> pd.DataFrame:
    m = monthly[["ric", "month_end", "historical_pe", "pe_date", "market_cap_usd"]].copy()
    m["_order"] = np.arange(len(m))
    fl = pe_clean[["ric", "date", "repeated_value_flag", "extreme_pe_flag"]].rename(columns={"date": "pe_date"})
    m = m.merge(fl, on=["ric", "pe_date"], how="left", validate="many_to_one")
    m = m.sort_values(["ric", "month_end"], kind="mergesort").reset_index(drop=True)
    if (m.groupby("ric")["month_end"].diff().dt.days > 31).any():
        raise ValueError("monthly panel is not contiguous by company; rolling windows would skip months")

    repeated = m["repeated_value_flag"].eq(True)
    carried = m["pe_date"].notna() & (m["pe_date"] == m.groupby("ric")["pe_date"].shift(1))
    pe = m["historical_pe"].mask(repeated)
    flags = empty_flags(m.index)
    flags = add_flag(flags, repeated, "pe_ratio:pe_repeated_value_flag_excluded")
    flags = add_flag(flags, carried & ~repeated, "pe_ratio:pe_carried_forward_from_previous_month")
    flags = add_flag(flags, m["extreme_pe_flag"].eq(True), "pe_ratio:extreme_pe_flag")

    out = pd.DataFrame({"ric": m["ric"], "month_end": m["month_end"]})
    out["pe_ratio"] = pe.mask(pe <= 0)
    flags = add_flag(flags, pe <= 0, "pe_ratio:nonpositive_pe")
    ey, f = safe_div(pd.Series(1.0, index=m.index).where(pe.notna()), pe)
    out["earnings_yield"] = ey
    flags = merge_flags(flags, tag_flags(f, "earnings_yield"))

    hist = pe.where(~carried)                         # distinct vendor observations only
    g = hist.groupby(m["ric"])
    prior = g.shift(1)                                 # window m-L ... m-1 (excludes m)
    roll = prior.groupby(m["ric"]).rolling(lookback, min_periods=min_obs)
    med = roll.median().reset_index(level=0, drop=True)
    mu = roll.mean().reset_index(level=0, drop=True)
    sd = roll.std(ddof=1).reset_index(level=0, drop=True)
    n_obs = prior.notna().astype(float).groupby(m["ric"]).rolling(lookback, min_periods=1).sum() \
        .reset_index(level=0, drop=True)
    rel, f1 = safe_div(out["pe_ratio"], med)
    z, f2 = safe_div(out["pe_ratio"] - mu, sd)
    out["relative_pe"] = rel
    out["pe_zscore"] = z
    out["pe_window_obs"] = n_obs
    short = out["pe_ratio"].notna() & med.isna()
    flags = add_flag(flags, short, f"relative_pe:pe_history_below_min_obs_{min_obs}")
    flags = add_flag(flags, short, f"pe_zscore:pe_history_below_min_obs_{min_obs}")
    flags = merge_flags(flags, tag_flags(f1, "relative_pe"), tag_flags(f2, "pe_zscore"))

    # `ttm` is positionally aligned with `monthly`; `_order` maps sorted rows back to it.
    sy_num = pd.Series(np.asarray(ttm, dtype=float)[m["_order"].to_numpy()], index=m.index)
    sy, f3 = safe_div(sy_num, m["market_cap_usd"])
    out["sales_yield"] = sy
    flags = merge_flags(flags, tag_flags(f3, "sales_yield"))
    out["valuation_flags"] = flags
    out["_order"] = m["_order"].values

    issues.add("warning", "valuation_lookback_unresolved",
               f"Relative P/E and P/E z-score use L={lookback} calendar months (m-L..m-1) and >= {min_obs} distinct "
               "P/E observations; L is not defined in the specification (U01/U02) and was not tuned.",
               signal="relative_pe,pe_zscore")
    issues.add("warning", "pe_definition", "PE_m is the provider trailing P/E (TR.PE); Price/TrailingEPS is not "
               "recomputed because trailing EPS is not collected. P/E is missing when not meaningful (negative "
               "trailing earnings), so earnings yield is missing for loss-making months rather than negative (V02/V06).",
               signal="pe_ratio,earnings_yield")
    n_carry = int((carried & ~repeated & pe.notna()).sum())
    issues.add("info", "pe_carried_forward", f"{n_carry} monthly P/E values are the previous month's vendor "
               "observation carried forward (<=45 days); kept as the latest known value, flagged, and not counted "
               "as new observations in rolling windows", signal="pe_ratio", n=n_carry)
    return out.sort_values("_order").drop(columns="_order").reset_index(drop=True)
