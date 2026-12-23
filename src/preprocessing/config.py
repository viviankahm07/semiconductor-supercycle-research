"""Central configuration for the preprocessing pipeline.

Everything that encodes a research decision (universe, periods, availability
conventions, staleness limits) lives here so it is visible in one place and
can be cited from the documentation. Paths are resolved from the repository
root, never from the terminal's working directory.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

OUT = {
    "metadata": PROCESSED_DIR / "metadata",
    "cleaned": PROCESSED_DIR / "cleaned",
    "panels": PROCESSED_DIR / "panels",
    "periods": PROCESSED_DIR / "periods",
    "companies": PROCESSED_DIR / "companies",
    "subsectors": PROCESSED_DIR / "subsectors",
    "diagnostics": PROCESSED_DIR / "diagnostics",
}
# data/processed/fundamentals/ is produced by organize_fundamentals.py and is
# deliberately never touched by this pipeline.
PROTECTED_OUTPUTS = [PROCESSED_DIR / "fundamentals"]

RAW_FILES = {
    "fundamentals": RAW_DIR / "fundamentals_master.csv",
    "market": RAW_DIR / "market_data_master.csv",
    "historical_pe": RAW_DIR / "historical_pe_master.csv",
    "fx": RAW_DIR / "fx_rates_master.csv",
    "expectations": RAW_DIR / "expectations_master.csv",
    "ibes_actuals": RAW_DIR / "ibes_actuals_master.csv",
    "industry": RAW_DIR / "industry_data_master.csv",
}

# --------------------------------------------------------------------------- #
# Universe (user specification; cross-checked against the collectors' mapping
# and the raw files at runtime).
# --------------------------------------------------------------------------- #
SUBSECTORS = {
    "end_market_demand": ["MSFT.O", "AMZN.O", "GOOGL.O", "META.O"],
    "chip_design": ["NVDA.O", "AMD.O", "AVGO.O", "MRVL.O"],
    "memory": ["000660.KS", "MU.O", "005930.KS"],
    "foundries": ["2330.TW", "INTC.O", "GFS.O"],
    "packaging_testing": ["3711.TW", "AMKR.O", "600584.SS"],
    "equipment": ["ASML.O", "AMAT.O", "LRCX.O", "KLAC.O", "8035.T", "ACMR.O"],
}
RIC_TO_SUBSECTOR = {r: s for s, rics in SUBSECTORS.items() for r in rics}
UNIVERSE = list(RIC_TO_SUBSECTOR)

# Refinitiv RIC exchange suffix conventions (exchange, exchange country).
RIC_SUFFIX_EXCHANGE = {
    "O": ("NASDAQ", "United States"),
    "KS": ("Korea Exchange (KOSPI)", "South Korea"),
    "TW": ("Taiwan Stock Exchange", "Taiwan"),
    "SS": ("Shanghai Stock Exchange", "China"),
    "T": ("Tokyo Stock Exchange", "Japan"),
}

# --------------------------------------------------------------------------- #
# Research periods (inclusive)
# --------------------------------------------------------------------------- #
PERIODS = {
    "initialization": (pd.Timestamp("2014-01-01"), pd.Timestamp("2014-12-31")),
    "analysis": (pd.Timestamp("2015-01-01"), pd.Timestamp("2021-12-31")),
    "testing": (pd.Timestamp("2022-01-01"), pd.Timestamp("2026-12-31")),
}
PERIOD_NAMES = list(PERIODS)

# --------------------------------------------------------------------------- #
# Point-in-time conventions
# --------------------------------------------------------------------------- #
# Announcement dates carry no time of day, so information is usable from the
# company's next trading session strictly after the announcement date.
AVAILABILITY_LAG_SESSIONS = 1
# Balance-sheet and cash-flow items are not assumed to be released with the
# income statement. They become usable at the later of (a) the income
# statement availability date and (b) the next session after a conservative
# statutory-filing deadline measured from fiscal period end.
BS_CF_DEADLINE_DAYS_INTERIM = 45
BS_CF_DEADLINE_DAYS_FISCAL_Q4 = 90
# Reporting lag thresholds used only for flags (nothing is dropped).
LATE_ANNOUNCEMENT_DAYS = 90
SEVERE_ANNOUNCEMENT_DAYS = 180

# Monthly panel as-of joins: maximum age (calendar days) between the
# information availability date and the panel month-end. Older observations
# are NOT carried forward; their columns are left missing and flagged.
MAX_AGE_DAYS = {
    "market": 10,
    "fx": 10,
    "historical_pe": 45,
    "expectations": 45,
    "fundamentals": 200,
}
# Age beyond which a still-joined fundamentals observation is flagged stale.
FUNDAMENTALS_STALE_DAYS = 135
# Daily panel FX: the latest FX quote on or before the trading date.
DAILY_FX_MAX_AGE_DAYS = 5
# Calendar-day gap between consecutive trading observations that is flagged
# as a possible suspension / data gap (holidays rarely exceed 6-9 days).
MARKET_GAP_FLAG_DAYS = 10
EXTREME_DAILY_RETURN_PCT = 30.0
FUNDAMENTAL_SCALE_MIN_USD = 1e5  # revenue below this suggests a scale error

# Monthly panel calendar: month-ends from the first research day up to the
# last complete month before the data extraction date.
PANEL_START = pd.Timestamp("2014-01-31")

TRADING_CURRENCY_USD = "USD"
FX_CURRENCIES = ["KRW", "TWD", "JPY", "CNY", "EUR"]
# Plausible range of local currency units per USD, used to verify quotation
# direction (an inverted quote falls far outside its band). EUR is the only
# currency below 1 per USD; LSEG quotes EUR= as USD per EUR and the collector
# inverts it before storage.
FX_PLAUSIBLE_LOCAL_PER_USD = {
    "KRW": (500.0, 2500.0),
    "TWD": (20.0, 50.0),
    "JPY": (70.0, 250.0),
    "CNY": (5.0, 9.0),
    "EUR": (0.5, 1.5),
}

# Columns that make up each cleaned dataset's primary key.
PRIMARY_KEYS = {
    "companies": ["ric"],
    "fundamentals": ["ric", "fiscal_period_end"],
    "market_data": ["ric", "date"],
    "historical_pe": ["ric", "date"],
    "fx_data": ["currency", "date"],
    "expectations": ["ric", "metric", "horizon", "as_of_date", "target_period_end"],
    "ibes_actuals": ["ric", "metric", "target_period_end"],
    "industry_data": ["series_id", "observation_period_end"],
    "daily_market_panel": ["ric", "date"],
    "quarterly_fundamentals_panel": ["ric", "fiscal_period_end"],
    "monthly_company_panel": ["ric", "month_end"],
}
