"""Company-specific rolling time-series standardization (project-notes/standardization.md).

    z(i,t) = (x(i,t) - mean(H)) / std(H, ddof=1)

H is the company's own history inside a FIXED window, excluding the current
observation and anything not yet available when the current observation became
available:

* quarterly signals (native fiscal observations, quarterly_signals.csv): fiscal
  quarters idx-12 .. idx-1 (idx = fiscal_year * 4 + fiscal_quarter) whose
  availability date is on or before the current one; each fiscal period counts
  once, never its monthly copies;
* monthly signals: month-ends m-36 .. m-1 with a valid value; nothing filled.

Fewer than the minimum valid observations, a missing current value, an unknown
availability date or a near-zero historical s.d. give a missing z (flagged).
Extreme values are flagged, never clipped. Quarterly z-scores reach the monthly
panel only through the existing point-in-time alignment of monthly_signals.csv
(newest known fiscal period, 200-day maximum age), and the existing 135-day stale
flag is carried.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering import subsector_config as cfg
from signal_engineering.common import FLAG_SEP

Z_COLUMNS = ["z", "hist_mean", "hist_std", "hist_n", "hist_first_period", "hist_last_period", "z_flags"]


def _near_zero(sd: float, mu: float) -> bool:
    return not (sd > max(cfg.NEAR_ZERO_ABS, cfg.NEAR_ZERO_REL * abs(mu)))


def _z(value: float, hist: np.ndarray, min_obs: int, flags: list[str]) -> tuple[float, float, float]:
    n = len(hist)
    mu = float(hist.mean()) if n else np.nan
    sd = float(hist.std(ddof=cfg.DDOF)) if n > cfg.DDOF else np.nan
    if np.isnan(value):
        flags.append("missing_current")
    elif n < min_obs:
        flags.append("insufficient_history")
    elif _near_zero(sd, mu):
        flags.append("near_zero_historical_std")
    else:
        z = (value - mu) / sd
        if abs(z) > cfg.EXTREME_Z:
            flags.append("extreme_z")
        return z, mu, sd
    return np.nan, mu, sd


# --------------------------------------------------------------------------- #
# Quarterly (native fiscal observations)
# --------------------------------------------------------------------------- #
def quarterly_z(q: pd.DataFrame, lookback: int = None, min_obs: int = None) -> pd.DataFrame:
    """q: one company x one signal or many; columns ric, signal, fiscal_year, fiscal_quarter,
    fiscal_period_end, available_date, value. Returns q with Z_COLUMNS and z_available_date."""
    lookback = lookback or cfg.Q_LOOKBACK
    min_obs = min_obs or cfg.Q_MIN_OBS
    parts = []
    for _, g in q.groupby(["ric", "signal"], sort=True):
        g = g.sort_values(["fiscal_year", "fiscal_quarter"]).copy()
        idx = (g["fiscal_year"] * 4 + g["fiscal_quarter"]).to_numpy()
        av = g["available_date"].to_numpy(dtype="datetime64[ns]")
        val = g["value"].to_numpy(dtype=float)
        fpe = g["fiscal_period_end"].to_numpy(dtype="datetime64[ns]")
        batch = pd.Series(av).duplicated(keep=False).to_numpy() & ~pd.isna(av)
        rows = []
        for k in range(len(g)):
            flags = []
            if pd.isna(av[k]):
                flags.append("availability_unknown")
                rows.append((np.nan, np.nan, np.nan, 0, pd.NaT, pd.NaT, FLAG_SEP.join(flags)))
                continue
            m = (idx >= idx[k] - lookback) & (idx < idx[k]) & ~np.isnan(val) & (av <= av[k])
            z, mu, sd = _z(val[k], val[m], min_obs, flags)
            if batch[k]:
                flags.append("batch_release")
            hp = fpe[m]
            rows.append((z, mu, sd, int(m.sum()), hp.min() if len(hp) else pd.NaT, hp.max() if len(hp) else pd.NaT,
                         FLAG_SEP.join(flags)))
        g[Z_COLUMNS] = pd.DataFrame(rows, index=g.index, columns=Z_COLUMNS)
        g["z_available_date"] = g["available_date"].where(g["z"].notna())
        parts.append(g)
    out = pd.concat(parts) if parts else q.assign(**{c: np.nan for c in Z_COLUMNS})
    for c in ("hist_first_period", "hist_last_period", "z_available_date"):
        out[c] = pd.to_datetime(out[c])
    return out


# --------------------------------------------------------------------------- #
# Monthly (native month-end observations)
# --------------------------------------------------------------------------- #
def monthly_z(m: pd.DataFrame, lookback: int = None, min_obs: int = None) -> pd.DataFrame:
    """m: columns ric, signal, month_end, value (one row per company x signal x month-end)."""
    lookback = lookback or cfg.M_LOOKBACK
    min_obs = min_obs or cfg.M_MIN_OBS
    parts = []
    for _, g in m.groupby(["ric", "signal"], sort=True):
        g = g.sort_values("month_end").copy()
        mi = (g["month_end"].dt.year * 12 + g["month_end"].dt.month).to_numpy()
        val = g["value"].to_numpy(dtype=float)
        me = g["month_end"].to_numpy(dtype="datetime64[ns]")
        rows = []
        for k in range(len(g)):
            flags = []
            w = (mi >= mi[k] - lookback) & (mi < mi[k]) & ~np.isnan(val)
            z, mu, sd = _z(val[k], val[w], min_obs, flags)
            hp = me[w]
            rows.append((z, mu, sd, int(w.sum()), hp.min() if len(hp) else pd.NaT, hp.max() if len(hp) else pd.NaT,
                         FLAG_SEP.join(flags)))
        g[Z_COLUMNS] = pd.DataFrame(rows, index=g.index, columns=Z_COLUMNS)
        parts.append(g)
    out = pd.concat(parts)
    for c in ("hist_first_period", "hist_last_period"):
        out[c] = pd.to_datetime(out[c])
    return out


# --------------------------------------------------------------------------- #
# Monthly panel of company z-scores
# --------------------------------------------------------------------------- #
ID_COLS = ["ric", "company", "subsector", "month_end", "research_period", "is_listed"]


def align_quarterly(monthly: pd.DataFrame, qz: pd.DataFrame, signals: list[str]) -> pd.DataFrame:
    """Each month-end takes the z of the fiscal period the existing alignment already selected
    (<signal>__source_period_end); a missing aligned raw value gives a missing z."""
    out = []
    key = qz.set_index(["ric", "signal", "fiscal_period_end"])
    for s in signals:
        base = monthly[ID_COLS].copy()
        base["signal"] = s
        base["native_frequency"] = "quarterly"
        base["raw_value"] = monthly[s].to_numpy(dtype=float)
        base["source_period_end"] = pd.to_datetime(monthly[f"{s}__source_period_end"])
        base["available_date"] = pd.to_datetime(monthly[f"{s}__available_date"])
        j = key.reindex(pd.MultiIndex.from_arrays([base["ric"], [s] * len(base), base["source_period_end"]]))
        for c in Z_COLUMNS + ["z_available_date"]:
            base[c] = j[c].to_numpy()
        base.loc[base["raw_value"].isna(), "z"] = np.nan
        base["info_age_days"] = (base["month_end"] - base["available_date"]).dt.days
        base["stale"] = base["info_age_days"] > cfg.STALE_EXCLUDE_DAYS
        out.append(base)
    return pd.concat(out, ignore_index=True)


def monthly_panel(monthly: pd.DataFrame, signals: list[str]) -> pd.DataFrame:
    long = []
    for s in signals:
        b = monthly[ID_COLS].copy()
        b["signal"], b["value"] = s, monthly[s].to_numpy(dtype=float)
        # Retained monthly signals are I/B/E/S-based: availability = consensus snapshot date (<= month-end).
        b["available_date"] = pd.to_datetime(monthly["expectations_as_of_date"]).where(b["value"].notna())
        long.append(b)
    long = pd.concat(long, ignore_index=True)
    z = monthly_z(long)
    z = z.rename(columns={"value": "raw_value"})
    z["native_frequency"] = "monthly"
    z["z_available_date"] = z["month_end"].where(z["z"].notna())
    z["source_period_end"] = pd.NaT
    z["info_age_days"] = (z["month_end"] - z["available_date"]).dt.days
    z["stale"] = False
    return z
