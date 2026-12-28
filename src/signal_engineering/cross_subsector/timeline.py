"""Temporal alignment: company-level observations as of calendar quarter ends.

Company-level growth rates are taken from quarterly_signals.csv, where they
were computed on native fiscal periods with fiscal-identifier lags. For every
calendar observation date t and company:

1. only fiscal periods whose signal ``available_date`` <= t are eligible;
2. the company's newest known fiscal period is used (``latest_known_state``,
   shared with the company-level monthly alignment: a late-published older
   period never replaces a newer one, and a newer period whose value is
   missing is used as missing, never replaced by an older value);
3. observations older than the fundamentals maximum age (200 days since
   availability) are not carried forward; observations older than the
   staleness threshold (135 days) are marked stale and, by default, excluded
   (preprocessing ``eligible_for_fundamental_analysis``).

Fiscal quarter identifiers are never matched across companies: each company
contributes whatever it had published by t. Original fiscal period ends and
availability dates are kept, with the information age (t - availability) and
the reporting age (t - fiscal period end) of every contribution, and a flag
when a company contributes the same fiscal period as at the previous
observation date (a repeated snapshot, not a new quarterly observation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering.alignment import latest_known_state
from signal_engineering.cross_subsector import config

STATUS_OK = "ok"
STATUS_NONE = "no_observation_within_max_age"
STATUS_STALE = "stale_excluded"
STATUS_MISSING = "missing_value"


def calendar_timeline(data_snapshot: pd.Timestamp, start: pd.Timestamp = config.TIMELINE_START,
                      end: pd.Timestamp | None = config.TIMELINE_END) -> pd.DatetimeIndex:
    if end is None:   # last calendar quarter end on or before the data snapshot
        end = data_snapshot if data_snapshot.is_quarter_end else data_snapshot - pd.offsets.QuarterEnd(1)
    end = min(pd.Timestamp(end), config.PERIODS["testing"][1])
    return pd.date_range(start, end, freq="QE-DEC")


def company_snapshots(records: pd.DataFrame, timeline: pd.DatetimeIndex, companies: pd.DataFrame,
                      value_cols: list[str], avail_col: str = "available_date",
                      key_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    """As-of company observations for every (obs_date, company in the universe).

    ``records``: one row per (ric, fiscal period[, key_cols]) with fiscal_period_end,
    ``avail_col`` and ``value_cols``. Returns one row per obs_date x ric [x key],
    including companies with no eligible observation (status explains why)."""
    universe = companies[["ric", "subsector"]].drop_duplicates()
    grid = pd.MultiIndex.from_product([timeline, universe["ric"]], names=["obs_date", "ric"]).to_frame(index=False)
    grid = grid.merge(universe, on="ric", how="left")
    keys = [()] if not key_cols else records[list(key_cols)].drop_duplicates().itertuples(index=False, name=None)
    out = []
    for key in keys:
        r = records
        g = grid.copy()
        for c, v in zip(key_cols, key):
            r = r[r[c] == v]
            g[c] = v
        state = latest_known_state(r[["ric", "fiscal_period_end", avail_col, *value_cols,
                                      *[c for c in r.columns if c.startswith("_keep_")]]], avail_col)
        state = state.sort_values(avail_col, kind="mergesort")
        g = g.sort_values("obs_date", kind="mergesort")
        j = pd.merge_asof(g, state, left_on="obs_date", right_on=avail_col, by="ric", direction="backward",
                          tolerance=pd.Timedelta(days=config.MAX_AGE_DAYS))
        out.append(j)
    s = pd.concat(out, ignore_index=True).rename(columns={avail_col: "available_date"})
    if (s["available_date"] > s["obs_date"]).any():
        raise ValueError("as-of alignment produced an observation available after its observation date")
    s["info_age_days"] = (s["obs_date"] - s["available_date"]).dt.days
    s["period_age_days"] = (s["obs_date"] - s["fiscal_period_end"]).dt.days
    s["stale"] = s["info_age_days"] > config.STALE_DAYS
    sort = ["ric", *key_cols, "obs_date"]
    s = s.sort_values(sort, kind="mergesort").reset_index(drop=True)
    prev = s.groupby(["ric", *key_cols], sort=False)["fiscal_period_end"].shift(1)
    s["repeated_snapshot"] = s["fiscal_period_end"].notna() & (s["fiscal_period_end"] == prev)
    return s


def signal_snapshots(qsig: pd.DataFrame, signals: list[str], timeline: pd.DatetimeIndex,
                     companies: pd.DataFrame) -> pd.DataFrame:
    """Company-level signal observations as of each calendar quarter end (long: one row per obs x ric x signal)."""
    r = qsig.loc[qsig["signal"].isin(signals),
                 ["ric", "signal", "fiscal_period_end", "fiscal_year", "fiscal_quarter", "available_date", "value",
                  "signal_flags"]].copy()
    r = r.rename(columns={"fiscal_year": "_keep_fiscal_year", "fiscal_quarter": "_keep_fiscal_quarter",
                          "signal_flags": "_keep_signal_flags"})
    s = company_snapshots(r, timeline, companies, ["value"], key_cols=("signal",))
    s = s.rename(columns={"_keep_fiscal_year": "fiscal_year", "_keep_fiscal_quarter": "fiscal_quarter",
                          "_keep_signal_flags": "company_signal_flags"})
    s["company_signal_flags"] = s["company_signal_flags"].fillna("")
    s["status"] = np.select(
        [s["available_date"].isna(), s["stale"] & config.EXCLUDE_STALE, s["value"].isna()],
        [STATUS_NONE, STATUS_STALE, STATUS_MISSING], default=STATUS_OK)
    return s
