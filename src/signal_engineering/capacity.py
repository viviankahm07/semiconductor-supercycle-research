"""Section 1.4 Capacity Investment (native quarterly, standalone-period CAPEX).

CAPEX growth and acceleration (g^CAPEX,QoQ, g^CAPEX,YoY, A^CAPEX = YoY acceleration)
and PP&E YoY growth are computed once in Section 1.1 (capex_growth_qoq,
capex_growth_yoy, capex_accel_yoy, ppe_growth_yoy).

    CI_t            = CAPEX_t / Revenue_t
    dCI_t           = CI_t - CI_{t-4}
    S^Investment_t  = CAPEX_t / PPE_{t-1}
    S^Capacity_t    = g^Revenue_t - g^PPE_t          (YoY growth rates)

Compatible periods: CAPEX_t covers ``capex_period_months``. For Tokyo Electron
(semiannual: 6 months) Revenue_t in CI is the revenue of the same six months
(fiscal quarters t and t-1); both quarters are required.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering import config
from signal_engineering.common import Issues, QFrame, add_flag, combine_availability, merge_flags, safe_div
from signal_engineering.quarterly_base import availability, semiannual_mask

SECTION = "1.4"


def add_capacity_signals(qf: QFrame, issues: Issues) -> None:
    df = qf.df
    semi = semiannual_mask(qf)
    t = pd.Series(True, index=qf.index)
    capex = df["capex_input"]
    n_q = (df["capex_period_months"] / 3).round()

    # Revenue over the same months as the CAPEX period.
    rev_q = df["revenue_usd"]
    rev_2q = df["revenue_usd"] + qf.lag("revenue_usd", 1)
    rev_matched = rev_q.where(n_q == 1, rev_2q.where(n_q == 2))
    av_q = availability(qf, [("capex", 0), ("revenue", 0)])
    av_2q = availability(qf, [("capex", 0), ("revenue", 0), ("revenue", 1)])
    av = av_q.where(n_q != 2, av_2q)
    ci, f = safe_div(capex, rev_matched, near_zero=config.NEAR_ZERO_USD_AMOUNT)
    f = merge_flags(f, df["capex_input_flags"])
    f = add_flag(f, semi & capex.notna(), "semiannual_capex_matched_to_two_quarter_revenue")
    qf.add_signal("capex_intensity", ci, av, f, [0], SECTION)

    v0, a0, f0 = qf.lagged_input("capex_intensity", 0)
    v4, a4, f4 = qf.lagged_input("capex_intensity", 4)
    fl = add_flag(merge_flags(f0, f4), ~qf.exists(4), "lag_period_absent")
    qf.add_signal("capex_intensity_change_yoy", v0 - v4, combine_availability((a0, t), (a4, qf.exists(4))),
                  fl, [0, 4], SECTION)

    ppe1 = qf.lag("ppe_net_usd", 1)
    s_inv, f = safe_div(capex, ppe1, near_zero=config.NEAR_ZERO_USD_AMOUNT)
    f = merge_flags(f, df["capex_input_flags"])
    f = add_flag(f, ~qf.exists(1), "lag_period_absent")
    f = add_flag(f, semi & capex.notna(), "semiannual_capex_numerator_6m")
    qf.add_signal("capex_to_lagged_ppe", s_inv, availability(qf, [("capex", 0), ("ppe", 1)]), f, [0, 1], SECTION)

    va, ava, fa = qf.lagged_input("revenue_growth_yoy", 0)
    vb, avb, fb = qf.lagged_input("ppe_growth_yoy", 0)
    qf.add_signal("revenue_ppe_growth_gap", va - vb, combine_availability((ava, t), (avb, t)),
                  merge_flags(fa, fb), [0, 4], SECTION)

    if (semi & capex.notna()).any():
        issues.add("warning", "capex_to_ppe_semiannual_numerator",
                   "Tokyo Electron capex_to_lagged_ppe divides 6-month CAPEX by PP&E_{t-1} exactly as specified; "
                   "its level is not comparable with quarterly filers (roughly 2x) and PP&E_{t-1} is not the "
                   "start of the six-month period. Formula kept unchanged; flagged semiannual_capex_numerator_6m.",
                   signal="capex_to_lagged_ppe", ric=",".join(sorted(df.loc[semi, "ric"].unique())))
