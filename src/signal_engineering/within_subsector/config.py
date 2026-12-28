"""Configuration for within-subsector aggregation (Section 2 of
project-notes/supply-demand-signal-engineering.md).

Shared conventions (research periods, fundamentals maximum age and staleness,
the calendar-quarter timeline and the stale-exclusion switch) are imported from
the company-level and cross-subsector configurations, never redefined.

Every value in the AMBIGUITIES block is a choice Section 2 does not fix. Each
is configurable, written to validation_issues.csv and the registry, and was set
without reference to testing-period observations or outcomes.
"""
from __future__ import annotations

from signal_engineering import config as base
from signal_engineering.cross_subsector import config as cs

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = base.ROOT
COMPANY_DIR = base.OUT_DIR                               # read-only
OUT_DIR = ROOT / "data" / "signals" / "within_subsector"
WRITE_ROOT = OUT_DIR
SPEC_DOC = ROOT / "project-notes" / "supply-demand-signal-engineering.md"
EXPLORATORY_DOCS = ROOT / "project-notes" / "exploratory_analysis.md"

INPUTS = {
    "fundamentals": base.INPUTS["quarterly"],             # monetary USD values, availability dates
    "monthly_signals": COMPANY_DIR / "monthly_signals.csv",   # point-in-time company-level monthly signals
    "company_schema": COMPANY_DIR / "signal_schema.csv",
    "companies": base.INPUTS["companies"],                # authoritative company -> subsector mapping
}
OUTPUTS = {
    "quarterly": OUT_DIR / "quarterly_signals.csv",
    "monthly": OUT_DIR / "monthly_signals.csv",
    "constituents": OUT_DIR / "quarterly_constituents.csv",
    "registry": OUT_DIR / "signal_registry.csv",
    "coverage": OUT_DIR / "coverage_summary.csv",
    "dominance": OUT_DIR / "dominance_summary.csv",
    "validation": OUT_DIR / "validation_issues.csv",
    "summary": OUT_DIR / "aggregation_validation_summary.md",
}
PROTECTED = [base.RAW_DIR, base.PROCESSED_DIR, COMPANY_DIR]

# --------------------------------------------------------------------------- #
# Universe and shared conventions
# --------------------------------------------------------------------------- #
SUBSECTORS = cs.SUBSECTORS
COMBINED = cs.COMBINED                                   # Section 3.3 combined manufacturing CAPEX
MANUFACTURING_SUBSECTORS = cs.MANUFACTURING_SUBSECTORS
PERIODS = base.PERIODS
MAX_AGE_DAYS = cs.MAX_AGE_DAYS                           # 200
STALE_DAYS = cs.STALE_DAYS                               # 135
EXCLUDE_STALE = cs.EXCLUDE_STALE                         # same switch as Section 3 (CS-U08)

# --------------------------------------------------------------------------- #
# Section 2.3 coverage baseline: at least two valid companies and at least
# two-thirds of eligible constituents. Configurable per subsector.
# --------------------------------------------------------------------------- #
MIN_CONSTITUENTS = 2
MIN_COVERAGE_FRACTION = 2 / 3
MIN_COVERAGE_OVERRIDES: dict[str, tuple[int, float]] = {}
COVERAGE_TOLERANCE = 1e-9

# --------------------------------------------------------------------------- #
# AMBIGUITIES: choices Section 2 does not fix (WS-A01 ...)
# --------------------------------------------------------------------------- #
# WS-A02 Comparable quarterly reporting durations for turnover / DIO (days between fiscal period ends).
QUARTER_DAYS_RANGE = (80, 100)
# WS-A06 Dominance share above which a monetary aggregate is flagged "dominant_constituent".
DOMINANCE_FLAG_SHARE = 0.5
# WS-A07 Freshness limit (days since availability) for a carried-forward surprise in monthly aggregation.
SURPRISE_MAX_AGE_DAYS = STALE_DAYS
# Constituent fiscal period ends further apart than this are flagged mixed_reporting_periods.
REPORTING_PERIOD_SPREAD_FLAG_DAYS = cs.REPORTING_PERIOD_SPREAD_FLAG_DAYS

AMBIGUITIES = {
    "WS-A01": ("acceleration base", "native fiscal lag, common constituent set",
               "a_(A,t) = g_(A,t) - g_(A,t-1). g_(A,t-1) is formed from the SAME companies' values one fiscal quarter "
               "earlier (X_(i,f-1) / X_(i,f-5)), so both growth comparisons use one common constituent set (2.1: "
               "'common constituent set ... where feasible'), rather than the aggregate observed at calendar t-1."),
    "WS-A02": ("QUARTER_DAYS_RANGE", QUARTER_DAYS_RANGE,
               "2.2 requires comparable quarterly reporting durations for turnover/DIO but gives no tolerance. All "
               "observed quarters span 88-98 days; a period outside the range is excluded from turnover/DIO."),
    "WS-A03": ("eligible constituents", "observable and structurally applicable",
               "C_(A,t) counts companies that have entered the observable universe (first fundamentals availability "
               "<= t for quarterly signals; listed by the month for monthly signals) and for which the metric is "
               "structurally reported: semiannual CAPEX filers (Tokyo Electron) are not eligible for quarterly CAPEX "
               "aggregates and companies that never report inventory (Meta) not for inventory aggregates. These are "
               "reporting attributes recorded in metadata, not outcomes."),
    "WS-A04": ("subsector inventory dynamics for end-market demand", "not produced",
               "2.2: 'Do not calculate inventory-based signals where inventory is missing or economically "
               "inappropriate.' Hyperscaler inventory (devices, retail) is not semiconductor inventory; Meta reports "
               "none; no company-level inventory signal was selected for end-market demand."),
    "WS-A05": ("stale constituents", f"EXCLUDE_STALE = {EXCLUDE_STALE}",
               "Constituents whose information is older than 135 days are excluded (preprocessing eligibility; same "
               "switch as Section 3 CS-U08). This removes some March observations for balance-sheet metrics."),
    "WS-A06": ("DOMINANCE_FLAG_SHARE", DOMINANCE_FLAG_SHARE,
               "2.3 asks to flag dominance but sets no threshold."),
    "WS-A07": ("SURPRISE_MAX_AGE_DAYS", SURPRISE_MAX_AGE_DAYS,
               "2.2: a surprise is retained until the next earnings event or 'the configured freshness limit'. The "
               "135-day fundamentals staleness threshold is used."),
    "WS-A08": ("standardization window", "calendar window",
               "4.1 defines H_(t,L) as valid observations within the preceding L calendar periods. Section 3 "
               "previously used the preceding L distinct observations; it now uses the 4.1 calendar window with the "
               "same L = 12 quarters and minimum 8 (reused settings). Repeated constituent snapshots stay excluded."),
    "WS-A09": ("earnings yield eligibility", "company-level definition",
               "2.2 asks for a consistent earnings eligibility rule; the company-level earnings_yield (Section 1.7) "
               "already applies one rule to every company and is averaged as is."),
}
