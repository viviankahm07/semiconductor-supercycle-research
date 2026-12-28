"""Section 3 inputs from the finalized Section 2 within-subsector aggregates.

Reads data/signals/within_subsector/quarterly_signals.csv (produced by
run_within_subsector_signals.py) and maps each required aggregate to the
interface contract in ``interface.py``:

    g  <- {metric}_growth_yoy   (dio: dio_change_yoy, change in aggregated DIO)
    a  <- {metric}_accel_yoy    (change in matched aggregate YoY growth)

Combined manufacturing CAPEX is the Section 2 matched aggregate over the
foundries, memory and packaging & testing constituents with per-subsector
coverage (subsector ``manufacturing_combined``). Values are taken exactly as
aggregated; nothing is recomputed or re-weighted here, so the Section 3
formulas are unchanged and only their inputs differ from the earlier
provisional equal-weighted aggregation.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering.cross_subsector import config
from signal_engineering.cross_subsector.interface import SERIES_COLUMNS, validate_series

METHOD_LABEL = "section2_matched_aggregate"


def required_names(needed: list[tuple[str, str, str]]) -> dict[tuple[str, str, str], str]:
    out = {}
    for sub, metric, form in needed:
        name = config.METRICS[metric][form]
        if name is None:
            raise ValueError(f"no within-subsector signal for {sub}.{metric}[{form}]")
        out[(sub, metric, form)] = name
    return out


def load_series(ws: pd.DataFrame, needed: list[tuple[str, str, str]], timeline: pd.DatetimeIndex) -> pd.DataFrame:
    names = required_names(needed)
    frames = []
    for (sub, metric, form), name in names.items():
        r = ws[(ws["subsector"] == sub) & (ws["signal"] == name)].copy()
        if r.empty:
            raise ValueError(f"within-subsector dataset lacks {sub}.{name}; run run_within_subsector_signals.py")
        dates = pd.DatetimeIndex(r["obs_date"])
        if not dates.equals(timeline):
            raise ValueError(f"{sub}.{name}: within-subsector timeline differs from the Section 3 timeline")
        frames.append(pd.DataFrame({
            "obs_date": r["obs_date"], "subsector": sub, "metric": metric, "form": form, "value": r["value"],
            "available_date": r["available_date"], "is_repeat_observation": r["is_repeat_observation"].astype(bool),
            "flags": r["flags"].fillna(""), "n_constituents": r["n_valid"], "n_universe": r["n_eligible"],
            "coverage_fraction": r["coverage_fraction"], "coverage_sufficient": r["coverage_sufficient"].astype(bool),
            "constituents": r["constituents"].fillna(""),
            "constituent_set_changed": r["constituent_set_changed"].astype(bool),
            "new_information_count": r["new_information_count"], "max_info_age_days": r["max_info_age_days"],
            "mean_info_age_days": r["mean_info_age_days"], "max_period_age_days": r["max_period_age_days"],
            "reporting_period_spread_days": r["reporting_period_spread_days"],
            "aggregation_method": f"{METHOD_LABEL}:{name}", "aggregation_provisional": False,
            "dominance_share": r["dominance_share"], "dominant_constituent": r["dominant_constituent"].fillna(""),
        }))
    s = pd.concat(frames, ignore_index=True)
    validate_series(s[SERIES_COLUMNS])
    return s
