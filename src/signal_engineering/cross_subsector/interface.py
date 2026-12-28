"""Contract between within-subsector aggregation and the cross-subsector formulas.

Any aggregation method (the provisional one in ``aggregation.py`` today, the
Section 2 methodology later) must return a frame with SERIES_COLUMNS, one row
per (obs_date, subsector, metric, form), where form is

    "g"  YoY growth (or YoY change for DIO) of the subsector metric
    "a"  YoY acceleration of the subsector metric

The signal formulas read only ENGINE_COLUMNS. Everything else is lineage.
``value`` is NaN whenever the method judges the observation unusable (for
example insufficient coverage); ``available_date`` is the latest availability
date of every input used and must not be later than ``obs_date``.
"""
from __future__ import annotations

import pandas as pd

ENGINE_COLUMNS = ["obs_date", "subsector", "metric", "form", "value", "available_date",
                  "is_repeat_observation", "flags"]
LINEAGE_COLUMNS = ["n_constituents", "n_universe", "coverage_fraction", "coverage_sufficient", "constituents",
                   "constituent_set_changed", "new_information_count", "max_info_age_days", "mean_info_age_days",
                   "max_period_age_days", "reporting_period_spread_days", "aggregation_method",
                   "aggregation_provisional"]
SERIES_COLUMNS = ENGINE_COLUMNS + LINEAGE_COLUMNS
FORMS = ("g", "a")


class ContractError(ValueError):
    pass


def validate_series(df: pd.DataFrame) -> None:
    missing = [c for c in SERIES_COLUMNS if c not in df.columns]
    if missing:
        raise ContractError(f"subsector series missing columns {missing}")
    key = ["obs_date", "subsector", "metric", "form"]
    if df.duplicated(key).any():
        raise ContractError("duplicate (obs_date, subsector, metric, form) rows")
    if not df["form"].isin(FORMS).all():
        raise ContractError(f"form must be one of {FORMS}")
    v = df["value"].notna()
    if df.loc[v, "available_date"].isna().any():
        raise ContractError("non-missing value without an availability date")
    if (df.loc[v, "available_date"] > df.loc[v, "obs_date"]).any():
        raise ContractError("value available after its observation date (look-ahead)")


class SeriesPanel:
    """Lookup of subsector series by (subsector, metric, form), indexed by obs_date."""

    def __init__(self, df: pd.DataFrame, timeline: pd.DatetimeIndex):
        validate_series(df)
        self.df = df
        self.timeline = timeline
        self._g = {k: g.set_index("obs_date").reindex(timeline) for k, g in
                   df.groupby(["subsector", "metric", "form"], sort=False)}

    def get(self, subsector: str, metric: str, form: str) -> pd.DataFrame:
        key = (subsector, metric, form)
        if key not in self._g:
            raise KeyError(f"no subsector series {key}")
        return self._g[key]

    def has(self, subsector: str, metric: str, form: str) -> bool:
        return (subsector, metric, form) in self._g
