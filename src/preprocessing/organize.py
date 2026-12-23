"""Research-period splits and company/subsector organization.

Period subsets are written only after the complete continuous datasets.
Integrated panels are split by observation / information-availability date.
Company and subsector files use the monthly panel as the primary organized
dataset; native-frequency cleaned data stays available in cleaned/.
"""
from __future__ import annotations

import pandas as pd

from preprocessing import config
from preprocessing.common import PipelineError, RunContext, log, sanitize_ric, write_csv

SPLITS = {  # panel -> column used to assign the research period
    "daily_market_panel": "period",
    "quarterly_fundamentals_panel": "period_by_availability",
    "monthly_company_panel": "period",
}


def split_and_write(ctx: RunContext, panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    log.info("Writing research-period subsets")
    rows = []
    for name, col in SPLITS.items():
        df = panels[name]
        key = config.PRIMARY_KEYS[name]
        parts = {p: df.loc[df[col] == p] for p in config.PERIOD_NAMES}
        unassigned = df.loc[~df[col].isin(config.PERIOD_NAMES)]
        total = sum(len(p) for p in parts.values()) + len(unassigned)
        if total != len(df):
            raise PipelineError(f"{name}: period split lost or duplicated rows ({total} vs {len(df)})")
        keys = [set(map(tuple, p[key].astype(str).values)) for p in parts.values()]
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                if keys[i] & keys[j]:
                    raise PipelineError(f"{name}: rows appear in more than one period")
        for p, part in parts.items():
            write_csv(ctx, part, config.OUT["periods"] / p / f"{name}.csv", kind="period_subset")
            rows.append({"dataset": name, "split_column": col, "period": p, "rows": len(part),
                         "companies": part["ric"].nunique()})
        rows.append({"dataset": name, "split_column": col, "period": "unassigned", "rows": len(unassigned),
                     "companies": unassigned["ric"].nunique()})
        rows.append({"dataset": name, "split_column": col, "period": "TOTAL", "rows": len(df),
                     "companies": df["ric"].nunique()})
        ctx.count("period_split", name, len(df), total, f"unassigned={len(unassigned)}")
        if len(unassigned):
            ctx.issue("info", name, "unassigned_period",
                      f"{len(unassigned)} rows have no research period via {col} (kept in full panel only)", len(unassigned))
    return pd.DataFrame(rows)


def write_company_and_subsector(ctx: RunContext, monthly: pd.DataFrame) -> None:
    log.info("Writing company and subsector files (monthly panel)")
    n = 0
    for ric, g in monthly.groupby("ric", sort=True):
        sub = config.RIC_TO_SUBSECTOR[ric]
        write_csv(ctx, g, config.OUT["companies"] / sub / f"{sanitize_ric(ric)}_monthly.csv", kind="company")
        n += len(g)
    if n != len(monthly):
        raise PipelineError("company files do not reconstruct the monthly panel")
    m = 0
    for sub, g in monthly.groupby("subsector", sort=True):
        write_csv(ctx, g, config.OUT["subsectors"] / f"{sub}_monthly.csv", kind="subsector")
        m += len(g)
    if m != len(monthly):
        raise PipelineError("subsector files do not reconstruct the monthly panel")
    ctx.count("organize", "companies/subsectors", len(monthly), n)
