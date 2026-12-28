"""Quarterly -> monthly alignment.

For every quarterly signal separately (each has its own availability date):

1. keep fiscal periods with a known availability date;
2. latest-known state: a period becomes the company's current value on its
   availability date only if no NEWER fiscal period is already available
   (a late-published older period never replaces a newer one; when several
   periods become available on the same day the newest is used) -- the same
   rule as preprocessing ``latest_known_state``;
3. backward as-of join on month_end with the preprocessing fundamentals
   maximum age (200 days). Older values are not carried forward. A newer
   period whose signal is missing joins as missing: the join never falls back
   to an older non-missing period.

Each monthly row therefore repeats one quarterly observation; the source fiscal
period (``<signal>__source_period_end``) and availability date
(``<signal>__available_date``) identify it, so repeated months are never
mistaken for new quarterly observations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering import config
from signal_engineering.common import QFrame


def latest_known_state(r: pd.DataFrame, avail: str, period: str = "fiscal_period_end") -> pd.DataFrame:
    r = r.loc[r[avail].notna()].sort_values(["ric", avail, period], kind="mergesort").copy()
    r["_cm"] = r.groupby("ric")[period].cummax()
    r = r.loc[r[period] == r["_cm"]].drop_duplicates(["ric", avail], keep="last")
    return r.drop(columns="_cm")


def align_quarterly(qf: QFrame, names: list[str], grid: pd.DataFrame,
                    max_age_days: int = config.MAX_AGE_DAYS["fundamentals"]) -> pd.DataFrame:
    g = grid[["ric", "month_end"]].reset_index(drop=True).copy()
    g["_order"] = np.arange(len(g))
    gs = g.sort_values("month_end", kind="mergesort")
    cols: dict[str, np.ndarray] = {}
    for name in names:
        r = pd.DataFrame({"ric": qf.df["ric"], "fiscal_period_end": qf.df["fiscal_period_end"],
                          name: qf.col(name), "_av": qf.col(name + "__av")})
        r = latest_known_state(r, "_av")
        j = pd.merge_asof(gs, r.sort_values("_av", kind="mergesort"), left_on="month_end", right_on="_av",
                          by="ric", direction="backward", tolerance=pd.Timedelta(days=max_age_days))
        j = j.sort_values("_order")
        if (j["_av"] > j["month_end"]).any():
            raise ValueError(f"{name}: aligned value available after month end")
        cols[name] = j[name].to_numpy()
        cols[name + "__source_period_end"] = j["fiscal_period_end"].to_numpy()
        cols[name + "__available_date"] = j["_av"].to_numpy()
    return pd.DataFrame(cols, index=g.index)
