"""Forward three-month relative returns and binary outperformance labels.

For forecast origin t the holding periods are those formed at t, t+1, t+2 (calendar
month-ends, looked up by date, never by row position), so the window runs from the
execution close after t to the execution close after t+3. A label is eligible only if
all three subsector and benchmark holding periods are complete, the origin lies in a
label period, and the window is fully realized (label_available_date) by the end of the
origin's research period and the data end. An incomplete window is unlabelled, never 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting import config as cfg

TARGET_COLS = ["subsector", "month_end", "forecast_origin", "research_period", "forward_return_start_date",
               "forward_return_end_date", "label_available_date", "forward_subsector_return_3m",
               "forward_benchmark_return_3m", "forward_relative_return_3m", "outperformance_target",
               "label_eligible", "missing_label_reason", "holding_period_formations", "window_contains_trading_gap"]


def formations(origin: pd.Timestamp, horizon: int = cfg.HORIZON) -> list[pd.Timestamp]:
    return [pd.Timestamp(origin) + pd.offsets.MonthEnd(k) for k in range(horizon)]


def build_targets(sr: pd.DataFrame, bm: pd.DataFrame, origins: pd.DatetimeIndex,
                  subsectors: list[str] = cfg.SUBSECTORS, horizon: int = cfg.HORIZON,
                  label_periods: list[str] = cfg.LABEL_ORIGIN_PERIODS,
                  data_end: pd.Timestamp = cfg.DATA_END) -> pd.DataFrame:
    s_idx = sr.set_index(["subsector", "formation_date"])
    b_idx = bm.set_index("formation_date")
    rows = []
    for t in origins:
        f = formations(t, horizon)
        period = cfg.period_of([t]).iloc[0]
        period_end = cfg.PERIODS[period][1] if period in cfg.PERIODS else pd.NaT
        b_ok, b_vals, b_av = True, [], []
        for d in f:
            if d not in b_idx.index:
                b_ok = False
                b_vals.append(np.nan)
                continue
            b = b_idx.loc[d]
            b_vals.append(b["benchmark_return"])
            b_av.append(b["return_available_date"])
            b_ok &= b["return_status"] == "complete"
        for s in subsectors:
            reasons, vals, starts, ends, gap = [], [], [], [], False
            for d in f:
                if (s, d) not in s_idx.index:
                    reasons.append(f"holding_period_not_constructed:{d.date()}")
                    vals.append(np.nan)
                    continue
                x = s_idx.loc[(s, d)]
                vals.append(x["subsector_return"])
                starts.append(x["execution_start_min"])
                ends.append(x["execution_end_max"])
                gap |= bool(x["contains_trading_gap"])
                if x["return_status"] != "complete":
                    reasons.append(f"subsector_{x['return_status']}:{d.date()}")
            if not b_ok:
                for d in f:
                    if d in b_idx.index and b_idx.loc[d, "return_status"] != "complete":
                        reasons.append(f"benchmark_incomplete:{d.date()}"
                                       f"[{b_idx.loc[d, 'incomplete_subsectors'].replace(';', ',')}]")
                    elif d not in b_idx.index:
                        reasons.append(f"benchmark_not_constructed:{d.date()}")
            complete = not reasons
            r_s = float(np.prod(1 + np.asarray(vals, float)) - 1) if complete else np.nan
            r_b = float(np.prod(1 + np.asarray(b_vals, float)) - 1) if complete else np.nan
            label_av = max(b_av) if (complete and b_av) else pd.NaT
            if complete and (pd.isna(label_av) or label_av > data_end):
                reasons.append("window_beyond_data_end")
            elif complete and pd.notna(period_end) and label_av > period_end:
                reasons.append(f"label_matures_after_{period}_period_end")
            if period not in label_periods:
                reasons.insert(0, f"origin_in_{period}_period")
            eligible = not reasons
            rel = r_s - r_b if complete else np.nan
            rows.append({"subsector": s, "month_end": t, "forecast_origin": t, "research_period": period,
                         "forward_return_start_date": min(starts) if starts else pd.NaT,
                         "forward_return_end_date": max(ends) if (ends and complete) else pd.NaT,
                         "label_available_date": label_av,
                         "forward_subsector_return_3m": r_s, "forward_benchmark_return_3m": r_b,
                         "forward_relative_return_3m": rel,
                         "outperformance_target": (int(rel > 0) if eligible else np.nan),
                         "label_eligible": eligible, "missing_label_reason": ";".join(reasons),
                         "holding_period_formations": ";".join(str(d.date()) for d in f),
                         "window_contains_trading_gap": gap})
    out = pd.DataFrame(rows, columns=TARGET_COLS)
    out["outperformance_target"] = out["outperformance_target"].astype("Int64")
    return out.sort_values(["month_end", "subsector"]).reset_index(drop=True)
