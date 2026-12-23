"""Industry data.

data/raw/industry_data_master.csv exists but is empty (0 bytes) in collection
version 1. Nothing is invented: the cleaned file is written with its schema
only, the gap is reported, and the monthly panel carries no industry columns.
If series are added later, each must provide the columns below; publication
dates are required for point-in-time use.
"""
from __future__ import annotations

import pandas as pd

from preprocessing import config
from preprocessing.common import RunContext, assign_period, log

SCHEMA = ["series_id", "series_name", "source", "geography", "units", "frequency",
          "observation_period_start", "observation_period_end", "publication_date",
          "available_date", "value", "period_by_observation", "period_by_availability",
          "pit_eligible", "source_file"]
REQUIRED = ["series_id", "observation_period_end", "value", "frequency", "units", "source"]


def clean_industry(ctx: RunContext) -> pd.DataFrame:
    log.info("Cleaning industry data")
    path = config.RAW_FILES["industry"]
    if not path.exists():
        ctx.issue("warning", "industry_data", "dataset_unavailable", f"{path.name} not found")
        return pd.DataFrame(columns=SCHEMA)
    if path.stat().st_size == 0:
        ctx.issue("warning", "industry_data", "dataset_unavailable",
                  f"{path.name} is empty (0 bytes); no industry series processed or invented")
        ctx.count("load", "industry_data", None, 0, "empty file")
        return pd.DataFrame(columns=SCHEMA)
    raw = pd.read_csv(path)
    ctx.count("load", "industry_data", None, len(raw))
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        ctx.issue("critical", "industry_data", "schema", f"missing required columns {missing}; "
                  "inspect the file and extend clean_industry before use")
        return pd.DataFrame(columns=SCHEMA)
    df = raw.copy()
    for c in ["observation_period_start", "observation_period_end", "publication_date"]:
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if "publication_date" not in df:
        df["publication_date"] = pd.NaT
    df["available_date"] = df["publication_date"] + pd.offsets.BDay(1)
    df["pit_eligible"] = df["available_date"].notna()
    if (~df["pit_eligible"]).any():
        ctx.issue("warning", "industry_data", "no_publication_date",
                  f"{int((~df['pit_eligible']).sum())} observations lack a publication date; excluded from panels")
    df["period_by_observation"] = assign_period(df["observation_period_end"])
    df["period_by_availability"] = assign_period(df["available_date"])
    df["source_file"] = path.name
    for c in SCHEMA:
        if c not in df:
            df[c] = pd.NA
    return df[SCHEMA]
