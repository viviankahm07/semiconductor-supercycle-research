"""Read the standardized / aggregated signal files for the temporal stage.

Every file is truncated to the analysis cutoff (2021-12-31) immediately after it
is read: rows dated in the testing period, and rows whose information became
available after the cutoff, never reach the analysis code. Inputs are read only;
nothing here writes.
"""
from __future__ import annotations

import logging

import pandas as pd

from temporal_modelling import config as cfg

log = logging.getLogger("temporal")


def _cut(df: pd.DataFrame, date_col: str, *avail_cols: str) -> pd.DataFrame:
    keep = df[date_col].le(cfg.LOAD_CUTOFF)
    for c in avail_cols:
        keep &= df[c].isna() | df[c].le(cfg.LOAD_CUTOFF)
    return df[keep].reset_index(drop=True)


def load_inputs(paths: dict | None = None) -> dict[str, pd.DataFrame]:
    paths = paths or cfg.INPUTS
    for k, p in paths.items():
        if not p.exists():
            raise SystemExit(f"missing input {k}: {p} (run the signal pipeline first)")
    d: dict[str, pd.DataFrame] = {}
    for k in ("panel_equal", "panel_mcap"):
        d[k] = _cut(pd.read_csv(paths[k], parse_dates=["month_end"], low_memory=False), "month_end")
    d["master"] = _cut(pd.read_csv(paths["master"], parse_dates=["month_end"]), "month_end")
    contrib = pd.read_csv(paths["contributions"], parse_dates=["month_end"], low_memory=False,
                          usecols=["aggregation_subsector", "signal", "month_end", "ric", "status", "z",
                                   "market_cap_usd", "market_cap_age_days", "w_equal", "w_marketcap",
                                   "w_equal_matched"])
    contrib = _cut(contrib, "month_end")
    std = pd.read_csv(paths["std_monthly"], low_memory=False,
                      usecols=["ric", "company", "signal", "month_end", "is_listed", "source_period_end",
                               "available_date", "z_available_date"],
                      parse_dates=["month_end", "source_period_end", "available_date", "z_available_date"])
    std = _cut(std, "month_end")
    std["is_listed"] = std["is_listed"].astype(str).str.lower().eq("true")
    d["companies"] = std[["ric", "company"]].drop_duplicates("ric").set_index("ric")["company"]
    d["first_listed"] = std[std["is_listed"]].groupby("ric")["month_end"].min()
    c = contrib[contrib[["w_equal", "w_marketcap", "w_equal_matched"]].notna().any(axis=1)]
    c = c.merge(std.drop(columns="company"), on=["ric", "signal", "month_end"], how="left", validate="1:1")
    d["contrib"] = c.rename(columns={"aggregation_subsector": "subsector"}).reset_index(drop=True)
    diag = pd.read_csv(paths["diagnostics"], parse_dates=["month_end"], low_memory=False)
    d["diagnostics"] = _cut(diag, "month_end")
    cross = pd.read_csv(paths["cross_signals"], low_memory=False,
                        parse_dates=["obs_date", "available_date", "first_available_date",
                                     "second_available_date"])
    d["cross"] = _cut(cross, "obs_date", "available_date")
    rq = pd.read_csv(paths["raw_quarterly"], parse_dates=["obs_date", "available_date"], low_memory=False)
    d["raw_quarterly"] = _cut(rq, "obs_date", "available_date")
    rm = pd.read_csv(paths["raw_monthly"], parse_dates=["month_end", "available_date"], low_memory=False)
    d["raw_monthly"] = _cut(rm, "month_end", "available_date")
    sq = pd.read_csv(paths["std_quarterly"], low_memory=False,
                     usecols=["ric", "subsector", "signal", "fiscal_period_end", "available_date", "z",
                              "z_available_date"],
                     parse_dates=["fiscal_period_end", "available_date", "z_available_date"])
    d["std_quarterly"] = _cut(sq, "fiscal_period_end", "available_date", "z_available_date")
    schema = pd.read_csv(paths["final_schema"])
    d["schema"] = schema
    d["native_frequency"] = (schema.dropna(subset=["signal"]).drop_duplicates("signal")
                             .set_index("signal")["native_frequency"].to_dict())
    log.info("loaded inputs (cut at %s): %d contributor rows, %d cross-subsector rows",
             cfg.LOAD_CUTOFF.date(), len(d["contrib"]), len(d["cross"]))
    return d
