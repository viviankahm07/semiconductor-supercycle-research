"""Native quarterly base for fundamental signals.

Availability of each input variable (inherited from preprocessing, never
recomputed):

* revenue, COGS (income statement)  -> ``is_available_date``
* inventory, PP&E (balance sheet)   -> ``bs_cf_available_date``
* standalone CAPEX (cash flow)       -> later of ``bs_cf_available_date`` of the
  period and of the prior YTD period it was differenced against
  (``capex_derivation == ytd_difference``), because the standalone value
  cannot be formed before both YTD figures are public.

Periods that preprocessing marked ``pit_eligible = False`` (no announcement
date: ACMR 2015-09, 2016-06; MRVL 2017-01) get an UNKNOWN availability, which
propagates to every signal that uses them.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering.common import Issues, QFrame, add_flag, combine_availability, empty_flags

AV_COL = {"revenue": "is_av", "cogs": "is_av", "inventory": "bs_av", "ppe": "bs_av", "capex": "capex_av"}


def build_qframe(q: pd.DataFrame, issues: Issues) -> QFrame:
    d = q.copy()
    d["is_av"] = d["is_available_date"].where(d["pit_eligible"])
    d["bs_av"] = d["bs_cf_available_date"].where(d["pit_eligible"])
    d["capex_semiannual"] = d["capex_reporting_cadence"].eq("semiannual")
    qf = QFrame(d)
    df = qf.df

    # Standalone CAPEX: respect the preprocessing negative-period flag (pre-IPO ACMR
    # Q4 FY2015/FY2016 derived values < 0): treated as invalid inputs, not used.
    df["capex_input"] = df["capex_period_usd"].where(~df["capex_period_negative_flag"])
    df["capex_input_flags"] = add_flag(empty_flags(df.index), df["capex_period_negative_flag"],
                                       "input_capex_period_negative_flagged")
    n_neg = int(df["capex_period_negative_flag"].sum())
    if n_neg:
        issues.add("info", "input_quality_flag", f"{n_neg} negative derived standalone CAPEX values "
                   "(capex_period_negative_flag) excluded from all CAPEX signals", signal="capex_*", n=n_neg,
                   ric=",".join(sorted(df.loc[df["capex_period_negative_flag"], "ric"].unique())))

    # CAPEX availability includes the prior-YTD period used in the derivation.
    step = (df["capex_period_months"] / 3).fillna(1).astype(int)
    prior_av = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    prior_exists = pd.Series(False, index=df.index, dtype=bool)
    for s in sorted(step.unique()):
        m = (step == s) & df["capex_derivation"].eq("ytd_difference")
        prior_av = prior_av.where(~m, qf.lag("bs_av", s))
        prior_exists = prior_exists | (m & qf.exists(s))
    df["capex_av"] = combine_availability((df["bs_av"], pd.Series(True, index=df.index)),
                                          (prior_av, prior_exists))
    df["fiscal_label"] = df["fiscal_year"].astype(int).astype(str) + "Q" + df["fiscal_quarter"].astype(int).astype(str)
    df["days_in_period"] = (df["fiscal_period_end"] - qf.lag("fiscal_period_end", 1)).dt.days

    n_unknown = int(df["is_av"].isna().sum())
    issues.add("info", "unknown_availability_inputs",
               f"{n_unknown} fiscal periods have no point-in-time availability (pit_eligible=False); every "
               "signal using them as an input has an unknown availability date and is excluded from the "
               "monthly panel", n=n_unknown,
               ric=",".join(sorted(df.loc[df["is_av"].isna(), "ric"].unique())))
    gaps = df["qi"] - df.groupby("ric")["qi"].shift(1)
    for i, r in df.loc[gaps > 1].iterrows():
        issues.add("info", "fiscal_sequence_gap", f"fiscal quarter(s) absent before {r['fiscal_label']}; "
                   "lags spanning the gap are missing (rows are never shifted across gaps)",
                   ric=r["ric"], first_date=r["fiscal_period_end"], n=int(gaps.loc[i] - 1))
    if (df["days_in_period"].dropna() <= 0).any():
        raise ValueError("non-increasing fiscal period end dates")
    return qf


def availability(qf: QFrame, prefix_lags: list[tuple[str, int]]) -> pd.Series:
    """Combine input availabilities, e.g. [('revenue', 0), ('revenue', 4)]."""
    items = [(qf.lag(AV_COL[p], k), qf.exists(k) if k else pd.Series(True, index=qf.index))
             for p, k in prefix_lags]
    return combine_availability(*items)


def semiannual_mask(qf: QFrame) -> pd.Series:
    return qf.df["capex_semiannual"].astype(bool)
