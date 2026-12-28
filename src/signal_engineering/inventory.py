"""Section 1.2 Inventory Dynamics (native quarterly).

    Inv_bar_t = (Inv_t + Inv_{t-1}) / 2,  D_t = days between fiscal period ends t-1 and t
    g^Inv_t            = Inv_t / Inv_{t-4} - 1                      (= inventory_growth_yoy, Section 1.1)
    S^Absorption_t     = g^Revenue_t - g^Inv_t                      (YoY growth rates)
    S^COGS_t           = g^COGS_t - g^Inv_t                         (YoY growth rates)
    IT_t               = COGS_t / Inv_bar_t
    DIO_t              = Inv_bar_t / COGS_t * D_t
    dDIO^QoQ_t         = DIO_t - DIO_{t-1};   dDIO^YoY_t = DIO_t - DIO_{t-4}
"""
from __future__ import annotations

import pandas as pd

from signal_engineering import config
from signal_engineering.common import Issues, QFrame, add_flag, combine_availability, merge_flags, safe_div
from signal_engineering.quarterly_base import availability

SECTION = "1.2"


def _gap(qf: QFrame, a: str, b: str, name: str) -> None:
    va, ava, fa = qf.lagged_input(a, 0)
    vb, avb, fb = qf.lagged_input(b, 0)
    t = pd.Series(True, index=qf.index)
    qf.add_signal(name, va - vb, combine_availability((ava, t), (avb, t)), merge_flags(fa, fb), [0, 4], SECTION)


def add_inventory_signals(qf: QFrame, issues: Issues) -> None:
    df = qf.df
    _gap(qf, "revenue_growth_yoy", "inventory_growth_yoy", "inventory_absorption_gap")
    _gap(qf, "cogs_growth_yoy", "inventory_growth_yoy", "cogs_inventory_growth_gap")

    inv0 = df["inventory_usd"]
    inv1 = qf.lag("inventory_usd", 1)
    avg_inv = (inv0 + inv1) / 2.0
    cogs = df["cogs_usd"]
    days = df["days_in_period"]
    av = availability(qf, [("cogs", 0), ("inventory", 0), ("inventory", 1)])

    it, f_it = safe_div(cogs, avg_inv, near_zero=config.NEAR_ZERO_USD_AMOUNT)
    f_it = add_flag(f_it, ~qf.exists(1), "lag_period_absent")
    qf.add_signal("inventory_turnover", it, av, f_it, [0, 1], SECTION)

    ratio, f_dio = safe_div(avg_inv, cogs, near_zero=config.NEAR_ZERO_USD_AMOUNT)
    dio = ratio * days
    f_dio = add_flag(f_dio, ~qf.exists(1), "lag_period_absent")
    qf.add_signal("dio_days", dio, av, f_dio, [0, 1], SECTION)

    for kind, k in (("qoq", config.QOQ_LAG), ("yoy", config.YOY_LAG)):
        v0, a0, f0 = qf.lagged_input("dio_days", 0)
        vk, ak, fk = qf.lagged_input("dio_days", k)
        avk = combine_availability((a0, pd.Series(True, index=qf.index)), (ak, qf.exists(k)))
        fl = add_flag(merge_flags(f0, fk), ~qf.exists(k), "lag_period_absent")
        lags = [0, 1, 2] if k == 1 else [0, 1, 4, 5]
        qf.add_signal(f"dio_change_{kind}", v0 - vk, avk, fl, lags, SECTION)

    no_inv = df.groupby("ric")["inventory_usd"].apply(lambda s: s.notna().sum() == 0)
    for ric in no_inv[no_inv].index:
        issues.add("info", "not_applicable_company", "no inventory reported (F03); inventory signals missing "
                   "for every period", signal="inventory_*,dio_*,inventory_turnover", ric=ric)
