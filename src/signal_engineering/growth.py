"""Section 1.1 Growth and Acceleration.

Fundamental growth (native quarterly, lags by fiscal identifier):
    g^QoQ_t = X_t / X_{t-1} - 1          g^YoY_t = X_t / X_{t-4} - 1
    A^QoQ_t = g^QoQ_t - g^QoQ_{t-1}      A^YoY_t = g^YoY_t - g^YoY_{t-1}
for X in revenue_usd, cogs_usd, inventory_usd, capex_period_usd, ppe_net_usd.

Market momentum (monthly):
    R^3M_m = P_m / P_{m-3} - 1, R^12M_m = P_m / P_{m-12} - 1     (USD close prices)
    R_{a:b} = prod_{d=a}^{b} (1 + r_d) - 1                         (daily USD total returns)
USD total returns compounded over the same windows are the primary momentum signals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering import config
from signal_engineering.common import (Issues, QFrame, add_flag, combine_availability, empty_flags, growth,
                                       merge_flags, month_shift, safe_div, tag_flags)
from signal_engineering.quarterly_base import availability, semiannual_mask

SECTION = "1.1"


def _input(qf: QFrame, prefix: str, k: int) -> tuple[pd.Series, pd.Series]:
    col = "capex_input" if prefix == "capex" else config.FUNDAMENTAL_VARIABLES[prefix]
    flags = qf.lag("capex_input_flags", k).fillna("") if prefix == "capex" else empty_flags(qf.index)
    return qf.lag(col, k), flags


def add_fundamental_growth(qf: QFrame, issues: Issues) -> None:
    semi = semiannual_mask(qf)
    months = qf.df["capex_period_months"]
    for prefix in config.FUNDAMENTAL_VARIABLES:
        for kind, k in (("qoq", config.QOQ_LAG), ("yoy", config.YOY_LAG)):
            cur, f0 = _input(qf, prefix, 0)
            base, fk = _input(qf, prefix, k)
            val, flags = growth(cur, base, near_zero=config.NEAR_ZERO_USD_AMOUNT)
            flags = merge_flags(flags, f0, fk)
            if prefix == "capex":
                # Standalone CAPEX periods must cover the same number of months.
                mlag = qf.lag("capex_period_months", k)
                mismatch = months.notna() & mlag.notna() & (months != mlag)
                val = val.mask(mismatch)
                flags = add_flag(flags, mismatch, "capex_period_length_mismatch")
                if kind == "qoq":
                    flags = add_flag(flags, semi, "semiannual_filer_sequential_comparison_undefined")
            flags = add_flag(flags, ~qf.exists(k), "lag_period_absent")
            av = availability(qf, [(prefix, 0), (prefix, k)])
            qf.add_signal(f"{prefix}_growth_{kind}", val, av, flags, [0, k], SECTION)

        for kind, k in (("qoq", config.QOQ_LAG), ("yoy", config.YOY_LAG)):
            g = f"{prefix}_growth_{kind}"
            g0, av0, f0 = qf.lagged_input(g, 0)
            g1, av1, f1 = qf.lagged_input(g, 1)
            val = g0 - g1
            flags = merge_flags(f0, f1)
            if prefix == "capex":
                flags = add_flag(flags, semi, "semiannual_filer_sequential_comparison_undefined")
            av = combine_availability((av0, pd.Series(True, index=qf.index)), (av1, qf.exists(1)))
            lags = [0, 1, 2] if kind == "qoq" else [0, 1, 4, 5]
            qf.add_signal(f"{prefix}_accel_{kind}", val, av, flags, lags, SECTION)

    n_semi = int((semi & qf.df["capex_input"].notna()).sum())
    if n_semi:
        issues.add("warning", "capex_semiannual_sequential_undefined",
                   "Tokyo Electron reports CAPEX semiannually (H1 at fiscal Q2, H2 at fiscal Q4). "
                   "capex_growth_qoq, capex_accel_qoq and capex_accel_yoy require t-1, which is never a "
                   "reported CAPEX period, so they are missing. A half-on-half alternative is not defined in "
                   "the specification and was not invented.", signal="capex_growth_qoq,capex_accel_qoq,capex_accel_yoy",
                   ric=",".join(sorted(qf.df.loc[semi, "ric"].unique())), n=n_semi)


# --------------------------------------------------------------------------- #
# Market momentum
# --------------------------------------------------------------------------- #
def market_momentum(monthly: pd.DataFrame, daily: pd.DataFrame, issues: Issues,
                    windows=config.MOMENTUM_WINDOWS_MONTHS) -> pd.DataFrame:
    """USD price returns and compounded USD total returns over trailing windows.

    Window for month m and length k: daily returns dated in (d_{m-k}, d_m], where
    d_x is the last priced trading day on or before month-end x within the
    10-day market staleness limit (the monthly panel's ``market_date``). Because
    each daily return spans prev_price_date -> date, the product covers exactly
    d_{m-k} -> d_m, including returns that span suspensions."""
    m = monthly[["ric", "month_end", "market_date", "close_price_usd"]].copy()
    d = daily.loc[daily["has_price"], ["ric", "date", "total_return_usd_decimal", "trading_gap_flag"]]
    d = d.sort_values(["ric", "date"], kind="mergesort").copy()
    r = d["total_return_usd_decimal"]
    if (r <= -1).any():
        raise ValueError("daily USD total return <= -100%")
    d["_lidx"] = np.log1p(r.fillna(0.0)).groupby(d["ric"]).cumsum()
    d["_nmiss"] = r.isna().astype(int).groupby(d["ric"]).cumsum()
    d["_ngap"] = d["trading_gap_flag"].astype(int).groupby(d["ric"]).cumsum()
    anchors = m.merge(d[["ric", "date", "_lidx", "_nmiss", "_ngap"]], left_on=["ric", "market_date"],
                      right_on=["ric", "date"], how="left", validate="many_to_one").drop(columns="date")
    missing_anchor = anchors["market_date"].notna() & anchors["_lidx"].isna()
    if missing_anchor.any():
        raise ValueError(f"{int(missing_anchor.sum())} monthly market dates absent from the daily panel")

    out = m[["ric", "month_end"]].copy()
    flags_all = empty_flags(out.index)
    for k in windows:
        start = anchors[["ric", "month_end", "market_date", "close_price_usd", "_lidx", "_nmiss", "_ngap"]].copy()
        start["month_end"] = month_shift(start["month_end"], -k)  # row for m-k keyed at m
        start = start.rename(columns=lambda c: c if c in ("ric", "month_end") else c + "_start")
        j = anchors.merge(start, on=["ric", "month_end"], how="left", validate="one_to_one")
        have = j["market_date"].notna() & j["market_date_start"].notna()
        clean = have & (j["_nmiss"] == j["_nmiss_start"])
        tr = np.expm1(j["_lidx"] - j["_lidx_start"]).where(clean)
        f = empty_flags(out.index)
        f = add_flag(f, j["market_date"].isna() | j["market_date_start"].isna(), "price_anchor_missing")
        f = add_flag(f, have & ~clean, "missing_daily_return_in_window")
        f = add_flag(f, clean & (j["_ngap"] > j["_ngap_start"]), "window_contains_trading_gap")
        pr, pf = safe_div(j["close_price_usd"], j["close_price_usd_start"])
        out[f"total_return_usd_{k}m"] = tr.values
        out[f"price_return_usd_{k}m"] = (pr - 1.0).values
        out[f"total_return_usd_{k}m__window_start"] = j["market_date_start"].values
        out[f"total_return_usd_{k}m__window_end"] = j["market_date"].where(have).values
        flags_all = merge_flags(flags_all, tag_flags(f, f"total_return_usd_{k}m"),
                                tag_flags(pf, f"price_return_usd_{k}m"))
        n_gap = int((have & ~clean).sum())
        if n_gap:
            issues.add("info", "momentum_missing_daily_return", f"{n_gap} {k}-month windows contain a priced "
                       "day without a USD total return; compounded return left missing",
                       signal=f"total_return_usd_{k}m", n=n_gap)
    out["momentum_flags"] = flags_all
    return out
