"""Configuration for company-level signal engineering (Sections 1.1-1.7).

Research periods, staleness limits and paths are taken from the preprocessing
configuration (imported read-only) so both stages share one convention.

Every parameter in the "UNRESOLVED" block is a methodological choice that the
signal engineering document (project-notes/supply-demand-signal-engineering.md)
does not specify. Each is configurable, reported in the run log and in
validation_issues.csv, and was NOT tuned on historical returns.
"""
from __future__ import annotations

from preprocessing import config as pp

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = pp.ROOT
PROCESSED_DIR = pp.PROCESSED_DIR
RAW_DIR = pp.RAW_DIR
OUT_DIR = ROOT / "data" / "signals" / "company_level"
SPEC_DOC = ROOT / "project-notes" / "supply-demand-signal-engineering.md"

INPUTS = {
    "quarterly": PROCESSED_DIR / "panels" / "quarterly_fundamentals_panel.csv",
    "monthly": PROCESSED_DIR / "panels" / "monthly_company_panel.csv",
    "daily": PROCESSED_DIR / "panels" / "daily_market_panel.csv",
    "expectations": PROCESSED_DIR / "cleaned" / "expectations.csv",
    "ibes_actuals": PROCESSED_DIR / "cleaned" / "ibes_actuals.csv",
    "companies": PROCESSED_DIR / "metadata" / "companies.csv",
    # Read only for its quality flags (repeated_value_flag / extreme_pe_flag).
    "historical_pe": PROCESSED_DIR / "cleaned" / "historical_pe.csv",
    # Read only to express native-currency denominators in USD for the
    # near-zero-denominator flag. Never used to change a signal value.
    "fx": PROCESSED_DIR / "cleaned" / "fx_data.csv",
}

OUTPUTS = {
    "quarterly_signals": OUT_DIR / "quarterly_signals.csv",
    "monthly_signals": OUT_DIR / "monthly_signals.csv",
    "coverage_summary": OUT_DIR / "coverage_summary.csv",
    "validation_issues": OUT_DIR / "validation_issues.csv",
    "signal_schema": OUT_DIR / "signal_schema.csv",
}

# The pipeline refuses to write anywhere except OUT_DIR.
WRITE_ROOT = OUT_DIR

# --------------------------------------------------------------------------- #
# Shared conventions inherited from preprocessing (not redefined here)
# --------------------------------------------------------------------------- #
PERIODS = pp.PERIODS
PERIOD_NAMES = pp.PERIOD_NAMES
MAX_AGE_DAYS = dict(pp.MAX_AGE_DAYS)              # fundamentals 200, expectations 45, P/E 45, market 10, fx 10
FUNDAMENTALS_STALE_DAYS = pp.FUNDAMENTALS_STALE_DAYS  # 135

# --------------------------------------------------------------------------- #
# Parameters fixed by the specification
# --------------------------------------------------------------------------- #
QOQ_LAG = 1                       # t-1
YOY_LAG = 4                       # t-4
MOMENTUM_WINDOWS_MONTHS = (3, 12)  # R^3M, R^12M
HORIZONS = ("FQ1", "FQ2", "FY1")
REVISION_METRICS = ("revenue", "eps", "capex")
DISPERSION_METRICS = ("revenue", "eps")
# "Dispersion is not considered meaningful when fewer than two analysts contribute."
DISPERSION_MIN_ANALYSTS = 2
FUNDAMENTAL_VARIABLES = {          # signal prefix -> panel column
    "revenue": "revenue_usd",
    "cogs": "cogs_usd",
    "inventory": "inventory_usd",
    "capex": "capex_period_usd",
    "ppe": "ppe_net_usd",
}

# --------------------------------------------------------------------------- #
# UNRESOLVED: parameters the specification does not define
# --------------------------------------------------------------------------- #
# U01 Historical lookback L for Relative P/E and the P/E z-score (Section 1.7),
#     in calendar months (window = months m-L ... m-1; month m excluded).
VALUATION_LOOKBACK_MONTHS = 36
# U02 Minimum number of distinct P/E observations inside that window.
VALUATION_MIN_OBS = 24
# U03 Near-zero denominator thresholds. Values below the threshold are KEPT
#     and flagged "near_zero_denominator"; zero denominators are set missing.
NEAR_ZERO_USD_AMOUNT = 1e6           # revenue / COGS / inventory / CAPEX / PP&E (USD)
NEAR_ZERO_EPS_PRICE_FRACTION = 1e-3  # |EPS| below 0.1% of the share price
# U04 Maximum age (days) between the pre-announcement consensus snapshot and
#     the I/B/E/S report date for a surprise (spec: "latest available
#     pre-announcement monthly consensus"). Defaults to the expectations
#     staleness convention of preprocessing.
SURPRISE_MAX_SNAPSHOT_AGE_DAYS = MAX_AGE_DAYS["expectations"]
# U05 Horizon used for g^ExpectedRevenue in the Revenue Growth Expectation Gap.
EXPECTATION_GAP_HORIZON = "FQ1"
# U06 Actual currencies that are not provider-verified (recent I/B/E/S EPS
#     actuals; candidate in `currency_inferred`). False = excluded from
#     currency-dependent calculations, consistent with the E14 decision.
ALLOW_UNVERIFIED_ACTUAL_CURRENCY = False

UNRESOLVED_PARAMETERS = {
    "U01": ("VALUATION_LOOKBACK_MONTHS", VALUATION_LOOKBACK_MONTHS,
            "Section 1.7 lookback L for Relative P/E and P/E z-score is not specified."),
    "U02": ("VALUATION_MIN_OBS", VALUATION_MIN_OBS,
            "Minimum distinct P/E observations required inside the lookback window is not specified."),
    "U03": ("NEAR_ZERO_USD_AMOUNT / NEAR_ZERO_EPS_PRICE_FRACTION",
            f"{NEAR_ZERO_USD_AMOUNT:g} USD / {NEAR_ZERO_EPS_PRICE_FRACTION:g} of price",
            "What counts as a near-zero denominator is not specified; values are flagged, not removed."),
    "U04": ("SURPRISE_MAX_SNAPSHOT_AGE_DAYS", SURPRISE_MAX_SNAPSHOT_AGE_DAYS,
            "Maximum age of the 'latest pre-announcement' monthly consensus is not specified."),
    "U05": ("EXPECTATION_GAP_HORIZON", EXPECTATION_GAP_HORIZON,
            "The horizon of g^ExpectedRevenue and the definition of g^RealizedRevenue in S^Expectations are not specified."),
    "U06": ("ALLOW_UNVERIFIED_ACTUAL_CURRENCY", ALLOW_UNVERIFIED_ACTUAL_CURRENCY,
            "Some I/B/E/S EPS actuals lack provider currency metadata; surprises for them need a currency decision."),
}
