"""Historical standardization (Sections 3, 3.4 and 4.1).

    z_(A,t) = (g_(A,t) - mu_(A,t-1)) / sigma_(A,t-1)

Section 4.1: mu and sigma use H_(t,L), the valid observations of the same
subsector series within the preceding L CALENDAR quarters (observation dates
t-L .. t-1 quarter ends; the current observation excluded; repeated
constituent snapshots excluded, CS-U05). ``window_basis="observations"``
reproduces the earlier rule (preceding L distinct observations). No future or
testing-period observation can enter the parameters of an earlier date. The
series is continuous across research periods: windows are never reset at
period boundaries. z is missing when fewer than MIN_HISTORY observations exist
or sigma is zero. One lookback is used for every metric.

Every subsector metric is standardized once here and reused by every signal
that needs it, so comparable signals share identical normalization.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering.common import FLAG_SEP
from signal_engineering.cross_subsector import config


def rolling_z(series: pd.DataFrame, lookback: int = config.LOOKBACK_L, min_history: int = config.MIN_HISTORY,
              ddof: int = config.STD_DDOF, window_basis: str = config.STANDARDIZATION_WINDOW) -> pd.DataFrame:
    """Add z, z_mean, z_std, z_n_history, z_history_start, z_available_date, z_flags to a single series."""
    s = series.sort_values("obs_date").reset_index(drop=True).copy()
    hist_vals: list[float] = []
    hist_dates: list[pd.Timestamp] = []
    hist_av: list[pd.Timestamp] = []
    out = {k: [] for k in ("z", "z_mean", "z_std", "z_n_history", "z_history_start", "z_available_date", "z_flags")}
    if window_basis not in ("calendar", "observations"):
        raise ValueError(f"unknown window basis {window_basis}")
    for _, r in s.iterrows():
        if window_basis == "calendar":
            start = r["obs_date"] - pd.offsets.QuarterEnd(lookback)
            keep = [i for i, d in enumerate(hist_dates) if start <= d < r["obs_date"]]
        else:
            keep = list(range(len(hist_vals)))[-lookback:]
        w_vals = np.array([hist_vals[i] for i in keep], dtype=float)
        n = len(w_vals)
        mu = w_vals.mean() if n else np.nan
        sd = w_vals.std(ddof=ddof) if n > ddof else np.nan
        flags = []
        z = np.nan
        if pd.isna(r["value"]):
            flags.append("input_missing")
        elif n < min_history:
            flags.append("insufficient_history")
        elif not (sd > 0):
            flags.append("zero_historical_std")
        else:
            z = (r["value"] - mu) / sd
        out["z"].append(z)
        out["z_mean"].append(mu)
        out["z_std"].append(sd)
        out["z_n_history"].append(n)
        out["z_history_start"].append(hist_dates[keep[0]] if n else pd.NaT)
        av = [r["available_date"]] + [hist_av[i] for i in keep]
        out["z_available_date"].append(max(av) if not np.isnan(z) else pd.NaT)
        out["z_flags"].append(FLAG_SEP.join(flags))
        # Only now may the current observation enter the history of LATER observations.
        if pd.notna(r["value"]) and not bool(r["is_repeat_observation"]):
            hist_vals.append(float(r["value"]))
            hist_dates.append(r["obs_date"])
            hist_av.append(r["available_date"])
    for k, v in out.items():
        s[k] = v
    s["z_available_date"] = pd.to_datetime(s["z_available_date"])
    s["z_history_start"] = pd.to_datetime(s["z_history_start"])
    return s


def standardize_all(series: pd.DataFrame) -> pd.DataFrame:
    """z-scores for every (subsector, metric) growth series (form g)."""
    parts = []
    for _, g in series.groupby(["subsector", "metric", "form"], sort=False):
        if g["form"].iat[0] == "g":
            parts.append(rolling_z(g))
        else:
            parts.append(g.assign(z=np.nan, z_mean=np.nan, z_std=np.nan, z_n_history=np.nan,
                                  z_history_start=pd.NaT, z_available_date=pd.NaT, z_flags="not_standardized"))
    return pd.concat(parts, ignore_index=True)
