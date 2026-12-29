"""Rolling correlations on calendar windows.

The window ending at t (each quarter-end / month-end of the analysis period) covers
target reference dates in (t - W, t], W = 12 quarters or 36 months. A pair (X(s), Y(s+k))
enters only if s + k <= t AND the target's information date <= t, i.e. once its outcome
is known. Windows with fewer valid pairs than the registry minimum are not estimated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from temporal_modelling import alignment as A
from temporal_modelling import config as cfg
from temporal_modelling import correlation as C


def window_ends(freq: str) -> pd.DatetimeIndex:
    f = "QE-DEC" if freq == "Q" else "ME"
    return pd.date_range(cfg.ANALYSIS_START, cfg.ANALYSIS_END, freq=f)


def rolling(pairs: pd.DataFrame, freq: str) -> pd.DataFrame:
    spec = cfg.ROLLING[freq]
    span = spec["window"] * cfg.FREQ_UNIT_MONTHS[freq]
    rows = []
    if pairs.empty:
        return pd.DataFrame(rows)
    for t in window_ends(freq):
        lo = A.shift_months(pd.Series([t]), -span).iloc[0]
        w = pairs[(pairs["target_ref_date"] > lo) & (pairs["target_ref_date"] <= t)
                  & (pairs["target_info_date"] <= t)]
        n = len(w)
        if n < spec["min_pairs"]:
            continue
        rows.append({"window_end": t, "window_start": lo + pd.Timedelta(days=1), "n_pairs": n,
                     "pearson": C.pearson(w["source_value"], w["target_value"]),
                     "spearman": C.spearman(w["source_value"], w["target_value"])})
    return pd.DataFrame(rows)


def summarize(win: pd.DataFrame, expected: str) -> dict:
    out = {"n_valid_windows": len(win)}
    if win.empty:
        out["stability"] = "insufficient_windows"
        return out
    for m in ("pearson", "spearman"):
        v = win[m].dropna().to_numpy()
        out.update({f"{m}_mean": float(v.mean()) if len(v) else np.nan,
                    f"{m}_sd": float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                    f"{m}_min": float(v.min()) if len(v) else np.nan,
                    f"{m}_max": float(v.max()) if len(v) else np.nan})
        s = np.sign(v[v != 0])
        out[f"{m}_sign_reversals"] = int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0
        if expected in ("positive", "negative"):
            want = 1 if expected == "positive" else -1
            out[f"{m}_share_expected"] = float(np.mean(np.sign(v) == want)) if len(v) else np.nan
        else:
            out[f"{m}_share_expected"] = np.nan
        out[f"{m}_share_positive"] = float(np.mean(v > 0)) if len(v) else np.nan
    out["first_window_end"], out["last_window_end"] = win["window_end"].min(), win["window_end"].max()
    out["stability"] = classify(out, expected)
    return out


def classify(s: dict, expected: str) -> str:
    r = cfg.EVIDENCE_RULES
    if s.get("n_valid_windows", 0) < r["min_rolling_windows"]:
        return "insufficient_windows"
    share = s["pearson_share_expected"] if expected in ("positive", "negative") else max(
        s["pearson_share_positive"], 1 - s["pearson_share_positive"])
    if share >= r["stable_share"]:
        return "stable_expected" if expected in ("positive", "negative") else "stable_sign"
    if expected in ("positive", "negative") and share <= r["opposite_share"]:
        return "stable_opposite"
    return "unstable"
