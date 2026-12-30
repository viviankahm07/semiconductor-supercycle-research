"""Load the read-only inputs and cut every one of them at the construction data end.

The cut happens here, before any calculation, so testing-period observations can
never reach a return, feature, label or diagnostic. Each table is cut on every date
that could carry later information (observation date and availability date).
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from forecasting import config as cfg

log = logging.getLogger("forecasting")

DATE_COLS = {
    "daily": ["date", "prev_price_date", "fx_date"],
    "company_monthly": ["month_end", "market_date", "pe_date", "pe_available_date", "expectations_as_of_date",
                        "total_return_usd_3m__window_start", "total_return_usd_3m__window_end"],
    "panel": ["month_end"],
    "std_monthly": ["month_end", "available_date", "z_available_date", "source_period_end"],
    "agg_diagnostics": ["month_end"],
    "cross_signals": ["obs_date", "available_date"],
}
USECOLS = {
    "daily": ["ric", "company", "subsector", "date", "is_trading_observation", "has_price", "has_total_return",
              "prev_price_date", "days_since_prev_price", "trading_gap_flag", "extreme_return_flag",
              "is_first_listing_day", cfg.RETURN_COL, "fx_age_days"],
    "company_monthly": ["ric", "company", "subsector", "month_end", "research_period", "is_listed",
                        "eligible_for_market_analysis", "market_date", "pe_date", "pe_available_date",
                        "total_return_usd_3m", "total_return_usd_3m__window_start",
                        "total_return_usd_3m__window_end", "earnings_yield", "pe_ratio", "signal_flags"],
    "std_monthly": ["ric", "subsector", "month_end", "signal", "z", "source_period_end", "available_date",
                    "z_available_date", "info_age_days", "stale", "z_flags"],
    "agg_diagnostics": ["subsector", "signal", "month_end", "z_equal", "n_companies_in_subsector", "n_eligible",
                        "n_contrib_equal", "n_stale_excluded", "contributors_equal", "flags"],
    "cross_signals": ["obs_date", "signal", "value", "available_date", "signal_flags", "receiving_subsector"],
}
BOOL_COLS = {"daily": ["is_trading_observation", "has_price", "has_total_return", "trading_gap_flag",
                       "extreme_return_flag", "is_first_listing_day"],
             "company_monthly": ["is_listed", "eligible_for_market_analysis"], "std_monthly": ["stale"]}
CUT_ON = {"daily": ["date"], "company_monthly": ["month_end"], "panel": ["month_end"],
          "std_monthly": ["month_end"], "agg_diagnostics": ["month_end"], "cross_signals": ["obs_date"]}


def _bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.map({True: True, False: False, "True": True, "False": False}).fillna(False).astype(bool)


def cut(df: pd.DataFrame, name: str, end: pd.Timestamp) -> pd.DataFrame:
    keep = pd.Series(True, index=df.index)
    for c in CUT_ON.get(name, []):
        keep &= df[c].notna() & (df[c] <= end)
    return df.loc[keep].reset_index(drop=True)


def read(name: str, path: Path, end: pd.Timestamp) -> pd.DataFrame:
    usecols = [c for c in USECOLS.get(name, []) if c] or None
    df = pd.read_csv(path, low_memory=False, usecols=usecols)
    for c in DATE_COLS.get(name, []):
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="raise")
    for c in BOOL_COLS.get(name, []):
        if c in df:
            df[c] = _bool(df[c])
    out = cut(df, name, end)
    log.info("  loaded %-16s %7d rows (%d after cut at %s)", name, len(df), len(out), end.date())
    return out


def cut_all(raw: dict[str, pd.DataFrame], end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Apply the data-end cut to already-loaded (uncut) tables."""
    end = pd.Timestamp(end)
    data = {k: (v.copy() if k == "companies" else cut(v, k, end)) for k, v in raw.items() if not k.startswith("_")}
    # cross-subsector values must also have been available by the data end
    cs = data.get("cross_signals")
    if cs is not None:
        data["cross_signals"] = cs[cs["available_date"].isna() | (cs["available_date"] <= end)].reset_index(drop=True)
    data["_data_end"] = end
    return data


def load_inputs(paths: dict[str, Path] | None = None, end: pd.Timestamp | None = None,
                cut_inputs: bool = True) -> dict[str, pd.DataFrame]:
    """Read every input and cut it at ``end`` (default: the configured data end).

    ``cut_inputs=False`` returns the uncut tables (tests only: used to show that
    perturbing testing-period rows cannot change analysis outputs).
    """
    paths = paths or cfg.INPUTS
    end = pd.Timestamp(end or cfg.DATA_END)
    raw = {}
    for name, path in paths.items():
        if name == "companies":
            raw[name] = pd.read_csv(path, usecols=["ric", "company", "subsector", "exchange", "trading_currency"])
        else:
            raw[name] = read(name, path, end if cut_inputs else pd.Timestamp.max)
    return cut_all(raw, end) if cut_inputs else raw
