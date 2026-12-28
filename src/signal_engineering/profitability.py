"""Section 1.3 Profitability (native quarterly).

    GP_t     = Revenue_t - COGS_t
    GM_t     = GP_t / Revenue_t                       (decimal fraction; 0.01 = 1 percentage point)
    dGM^QoQ  = GM_t - GM_{t-1}
    dGM^YoY  = GM_t - GM_{t-4}
    A^GM_t   = dGM^YoY_t - dGM^YoY_{t-1}
"""
from __future__ import annotations

import pandas as pd

from signal_engineering import config
from signal_engineering.common import Issues, QFrame, add_flag, combine_availability, empty_flags, merge_flags, safe_div
from signal_engineering.quarterly_base import availability

SECTION = "1.3"


def add_profitability_signals(qf: QFrame, issues: Issues) -> None:
    df = qf.df
    av = availability(qf, [("revenue", 0), ("cogs", 0)])
    gp = df["revenue_usd"] - df["cogs_usd"]
    qf.add_signal("gross_profit_usd", gp, av, empty_flags(qf.index), [0], SECTION)

    gm, f = safe_div(gp, df["revenue_usd"], near_zero=config.NEAR_ZERO_USD_AMOUNT)
    qf.add_signal("gross_margin", gm, av, f, [0], SECTION)

    t = pd.Series(True, index=qf.index)
    for kind, k in (("qoq", config.QOQ_LAG), ("yoy", config.YOY_LAG)):
        v0, a0, f0 = qf.lagged_input("gross_margin", 0)
        vk, ak, fk = qf.lagged_input("gross_margin", k)
        fl = add_flag(merge_flags(f0, fk), ~qf.exists(k), "lag_period_absent")
        qf.add_signal(f"gross_margin_change_{kind}", v0 - vk, combine_availability((a0, t), (ak, qf.exists(k))),
                      fl, [0, k], SECTION)
    v0, a0, f0 = qf.lagged_input("gross_margin_change_yoy", 0)
    v1, a1, f1 = qf.lagged_input("gross_margin_change_yoy", 1)
    qf.add_signal("gross_margin_accel", v0 - v1, combine_availability((a0, t), (a1, qf.exists(1))),
                  merge_flags(f0, f1), [0, 1, 4, 5], SECTION)

    # Cross-check against provider gross profit and margin (information only).
    prov = df["gross_profit_usd"]
    both = gp.notna() & prov.notna()
    rel = ((gp - prov).abs() / prov.abs().where(prov != 0)).where(both)
    off = rel > 0.005
    issues.add("info" if not off.any() else "warning", "gross_profit_identity",
               f"computed Revenue-COGS vs provider gross_profit_usd: {int(both.sum())} compared, "
               f"{int(off.sum())} differ by >0.5%", signal="gross_profit_usd", n=int(off.sum()))
    gm_prov = df["gross_margin_pct"] / 100.0
    both = gm.notna() & gm_prov.notna()
    off = ((gm - gm_prov).abs() > 0.005) & both
    issues.add("info" if not off.any() else "warning", "gross_margin_identity",
               f"computed gross_margin vs provider gross_margin_pct/100: {int(both.sum())} compared, "
               f"{int(off.sum())} differ by >0.5 pp", signal="gross_margin", n=int(off.sum()))
