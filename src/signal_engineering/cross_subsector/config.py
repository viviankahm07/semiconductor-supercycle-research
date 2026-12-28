"""Configuration for cross-subsector signals (Section 3).

Conventions shared with preprocessing and the company-level stage (research
periods, fundamentals maximum age and staleness) are imported, never redefined.

Every value in the UNRESOLVED block is a methodological choice that Section 3
does not specify. Each is configurable, written to validation_issues.csv and
to the dependency registry, and was NOT tuned on historical outcomes.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering import config as base

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = base.ROOT
COMPANY_DIR = base.OUT_DIR                                   # data/signals/company_level (read-only here)
OUT_DIR = ROOT / "data" / "signals" / "cross_subsector"
WRITE_ROOT = OUT_DIR

INPUTS = {
    "company_quarterly": COMPANY_DIR / "quarterly_signals.csv",
    "company_schema": COMPANY_DIR / "signal_schema.csv",
    "company_coverage": COMPANY_DIR / "coverage_summary.csv",
    "fundamentals": base.INPUTS["quarterly"],                # data snapshot date (timeline end)
    "companies": base.INPUTS["companies"],                   # authoritative company -> subsector mapping
    # Section 2 aggregates (run_within_subsector_signals.py), incl. combined manufacturing CAPEX
    "within_quarterly": ROOT / "data" / "signals" / "within_subsector" / "quarterly_signals.csv",
}
OUTPUTS = {
    "signals": OUT_DIR / "cross_subsector_signals.csv",       # long: observation date x signal
    "panel": OUT_DIR / "cross_subsector_panel.csv",           # wide: observation date x signal value
    "subsector_inputs": OUT_DIR / "subsector_inputs.csv",     # Section 2 aggregates consumed + z-score stats
    "dependencies": OUT_DIR / "signal_dependencies.csv",
    "coverage": OUT_DIR / "coverage_summary.csv",
    "validation": OUT_DIR / "validation_issues.csv",
}
# Inputs that must be byte-identical before and after a run.
PROTECTED = [base.RAW_DIR, base.PROCESSED_DIR, COMPANY_DIR, ROOT / "data" / "signals" / "within_subsector"]
# Outputs of the superseded provisional pipeline, removed after a successful run (now produced, with
# constituent detail, by the within-subsector stage).
OBSOLETE_OUTPUTS = [OUT_DIR / "subsector_constituents.csv", OUT_DIR / "combined_manufacturing_capex.csv"]

# --------------------------------------------------------------------------- #
# Universe (order only; membership always comes from companies.csv)
# --------------------------------------------------------------------------- #
SUBSECTORS = ["end_market_demand", "chip_design", "memory", "foundries", "packaging_testing", "equipment"]
SUBSECTOR_LABELS = {
    "end_market_demand": "End-Market Demand", "chip_design": "Chip Design", "memory": "Memory",
    "foundries": "Foundries", "packaging_testing": "Packaging & Testing",
    "equipment": "Semiconductor Manufacturing Equipment",
    "manufacturing_combined": "Combined Manufacturing (Foundries + Memory + Packaging & Testing)",
}
MANUFACTURING_SUBSECTORS = ["foundries", "memory", "packaging_testing"]
COMBINED = "manufacturing_combined"

# Subsector metric -> company-level signals (YoY growth g, YoY acceleration a = g_t - g_(t-1)).
METRICS = {
    "revenue": {"g": "revenue_growth_yoy", "a": "revenue_accel_yoy", "label": "revenue growth (YoY)",
                "units": "fraction"},
    "capex": {"g": "capex_growth_yoy", "a": "capex_accel_yoy", "label": "CAPEX growth (YoY)", "units": "fraction"},
    "inventory": {"g": "inventory_growth_yoy", "a": "inventory_accel_yoy", "label": "inventory growth (YoY)",
                  "units": "fraction"},
    "ppe": {"g": "ppe_growth_yoy", "a": "ppe_accel_yoy", "label": "PP&E growth (YoY)", "units": "fraction"},
    "dio": {"g": "dio_change_yoy", "a": None, "label": "DIO change (YoY, DIO_t - DIO_(t-4))", "units": "days"},
}

# --------------------------------------------------------------------------- #
# Common observation timeline (calendar quarter ends)
# --------------------------------------------------------------------------- #
TIMELINE_START = pd.Timestamp("2014-03-31")
# None = last calendar quarter end on or before the data snapshot date (latest
# income-statement availability date in the fundamentals panel). Observation
# dates after the snapshot would be built from an incomplete information set.
TIMELINE_END: pd.Timestamp | None = None

PERIODS = base.PERIODS
MAX_AGE_DAYS = base.MAX_AGE_DAYS["fundamentals"]         # 200: older observations are never carried forward
STALE_DAYS = base.FUNDAMENTALS_STALE_DAYS                # 135: preprocessing eligibility threshold
# preprocessing: eligible_for_fundamental_analysis requires not stale. See CS-U08: with the +90-day fiscal Q4
# balance-sheet rule, Q3 data is ~137-138 days old at some March observation dates (weekend roll-forward),
# so exclusion removes those March observations for balance-sheet metrics. False = include and flag.
EXCLUDE_STALE = True

# --------------------------------------------------------------------------- #
# Within-subsector inputs: Section 2 methodology (finalized), not computed here
# --------------------------------------------------------------------------- #
AGGREGATION_METHOD = "section2_matched_aggregate"
AGGREGATION_DESCRIPTION = ("Section 2: growth / acceleration of matched aggregate monetary values, change in "
                           "aggregated DIO, coverage >= 2 companies and 2/3 of eligible constituents "
                           "(data/signals/within_subsector)")
# Constituent fiscal period ends further apart than this are flagged
# mixed_reporting_periods (companies with different fiscal calendars).
REPORTING_PERIOD_SPREAD_FLAG_DAYS = 100

# --------------------------------------------------------------------------- #
# UNRESOLVED: choices Section 3 does not specify
# --------------------------------------------------------------------------- #
# CS-U01 Lookback L (number of preceding distinct observations) and minimum history.
LOOKBACK_L = 12
MIN_HISTORY = 8
STD_DDOF = 1
# Section 4.1: H_(t,L) = valid observations within the preceding L calendar quarters ("calendar");
# "observations" = the preceding L distinct observations (the rule used before Section 4 was finalized).
STANDARDIZATION_WINDOW = "calendar"

UNRESOLVED = {
    "CS-U01": ("LOOKBACK_L / MIN_HISTORY / STD_DDOF / window", f"{LOOKBACK_L} / {MIN_HISTORY} / {STD_DDOF} / "
               f"{STANDARDIZATION_WINDOW}",
               "Section 4.1 baseline (12 calendar quarters, at least 8 valid prior observations, sample SD) reused; "
               "the window is now the preceding L calendar quarters as 4.1 defines H_(t,L) (WS-A08), previously the "
               "preceding L distinct observations."),
    "CS-U02": ("coverage", "RESOLVED by Section 2.3",
               "Within-subsector inputs require >= 2 valid companies and >= 2/3 of eligible constituents "
               "(within_subsector config); no separate Section 3 threshold."),
    "CS-U03": ("subsector acceleration", "RESOLVED by Section 2.1 (WS-A01)",
               "a_(A,t) = g_(A,t) - g_(A,t-1) of the matched aggregate, both growth comparisons on one common "
               "constituent set (native fiscal lags), replacing the mean of company accelerations."),
    "CS-U04": ("combined CAPEX base period", "RESOLVED by Section 2.1",
               "Combined manufacturing CAPEX uses the Section 2 matched aggregate: the same companies' standalone "
               "CAPEX at native fiscal f and f-4 (f-1, f-5 for acceleration), with each manufacturing subsector "
               "meeting the 2.3 coverage rule."),
    "CS-U05": ("distinct observations for rolling statistics", "constituent signature",
               "An observation is a repeat when its set of (company, fiscal period) constituents was already used by "
               "an earlier observation; repeats are excluded from rolling means/SDs (4.3: a forward-carried value is "
               "not a new observation)."),
    "CS-U06": ("timeline end", "last calendar quarter end <= data snapshot date",
               "The testing period ends 2026-12-31, but observations after the data snapshot would use an "
               "incomplete information set."),
    "CS-U07": ("subsector DIO change", "RESOLVED by Section 2.2",
               "Delta DIO_(B,t) = DIO_(B,t) - DIO_(B,t-4) of aggregated DIO (sum of average inventory / sum of daily "
               "COGS) on matched constituents, replacing the mean of company DIO changes."),
    "CS-U08": ("EXCLUDE_STALE", EXCLUDE_STALE,
               "Preprocessing marks fundamentals older than 135 days as ineligible. Because fiscal Q4 balance-sheet/"
               "cash-flow data becomes available at period end + 90 days (rolled to the next trading session), Q3 "
               "data is 137-138 days old at the 2018-03, 2019-03 and 2024-03 observation dates (also 2016-03 and "
               "2017-03 for packaging), so excluding stale data removes those observations for inventory, PP&E, "
               "CAPEX and DIO metrics. Setting False keeps observations up to the 200-day maximum age (applies to "
               "the within-subsector stage, which shares this switch)."),
}

# Static review flags (Section 3.4: signals dependent on unreliable data or
# inconsistent metric definitions must be flagged for review).
REVIEW_NOTES = {
    "end_market_demand.capex": "consolidated hyperscaler CAPEX (data centres, logistics, offices, devices): not "
                               "semiconductor or AI infrastructure spending",
    "foundries": "Intel consolidated financials are an imperfect proxy for foundry operations; GlobalFoundries "
                 "data begins 2020 (listed 2021-10-28)",
    "memory": "Samsung Electronics consolidated (mobile, displays, consumer electronics, foundry included)",
    "packaging_testing": "consolidated revenue/CAPEX, not advanced packaging; ASE Technology data begins 2017 "
                         "(formed 2018)",
    "equipment.revenue": "equipment revenue is not bookings or backlog and includes services and customers outside "
                         "the universe; ACM Research data begins 2015",
    "ppe": "PP&E is a financial proxy (depreciation, disposals, currency, capital intensity), not physical capacity",
    "inventory": "inventory is a financial proxy, not physical supply",
    "usd": "fundamentals are provider-translated to USD: growth of non-USD reporters includes currency effects (F11)",
}
