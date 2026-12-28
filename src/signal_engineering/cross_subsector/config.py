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
    "fundamentals": base.INPUTS["quarterly"],                # monetary CAPEX (standalone period, USD)
    "companies": base.INPUTS["companies"],                   # authoritative company -> subsector mapping
}
OUTPUTS = {
    "signals": OUT_DIR / "cross_subsector_signals.csv",       # long: observation date x signal
    "panel": OUT_DIR / "cross_subsector_panel.csv",           # wide: observation date x signal value
    "subsector_inputs": OUT_DIR / "subsector_inputs.csv",     # provisional aggregated metrics + z-score stats
    "constituents": OUT_DIR / "subsector_constituents.csv",   # every company observation used / excluded
    "manufacturing_capex": OUT_DIR / "combined_manufacturing_capex.csv",
    "dependencies": OUT_DIR / "signal_dependencies.csv",
    "coverage": OUT_DIR / "coverage_summary.csv",
    "validation": OUT_DIR / "validation_issues.csv",
}
# Inputs that must be byte-identical before and after a run.
PROTECTED = [base.RAW_DIR, base.PROCESSED_DIR, COMPANY_DIR]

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
# Provisional aggregation (Section 2 not finalized)
# --------------------------------------------------------------------------- #
AGGREGATION_METHOD = "provisional_equal_weight_v0"
AGGREGATION_DESCRIPTION = ("PROVISIONAL: equal-weighted mean of valid company-level values (growth rates, "
                           "accelerations, changes in ratios); not the Section 2 methodology")
MIN_CONSTITUENTS = 2
MIN_COVERAGE_FRACTION = 0.5
MIN_COVERAGE_OVERRIDES: dict[str, tuple[int, float]] = {}   # subsector -> (min constituents, min fraction)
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

UNRESOLVED = {
    "CS-U01": ("LOOKBACK_L / MIN_HISTORY / STD_DDOF", f"{LOOKBACK_L} / {MIN_HISTORY} / {STD_DDOF}",
               "Section 3 defines z with the preceding L observations but does not set L, the minimum history "
               "or the standard-deviation convention. Same values for every metric (consistent lookback)."),
    "CS-U02": ("MIN_CONSTITUENTS / MIN_COVERAGE_FRACTION", f"{MIN_CONSTITUENTS} / {MIN_COVERAGE_FRACTION}",
               "'Sufficient constituent coverage' is required but not quantified."),
    "CS-U03": ("subsector acceleration", "mean of company-level native accelerations",
               "a_(A,t) = g_(A,t) - g_(A,t-1). Implemented as the equal-weighted mean of company accelerations "
               "computed on consecutive native fiscal quarters (revenue_accel_yoy etc.), not as the difference of "
               "the aggregated series between calendar observation dates, which would mix constituent changes and "
               "repeated snapshots into the acceleration. The two coincide only when every constituent reports a "
               "new quarter at every observation date and the constituent set is unchanged."),
    "CS-U04": ("combined CAPEX base period", "matched sample, native fiscal lag",
               "CAPEX^Mfg_(t-4) is formed from the SAME companies' standalone CAPEX four fiscal quarters before "
               "the quarter each contributes at t (matched sample), rather than the aggregate observed at calendar "
               "observation t-4, whose constituents may differ. Acceleration uses the same matched sample at "
               "fiscal t-1 and t-5."),
    "CS-U05": ("distinct observations for rolling statistics", "constituent signature",
               "An observation is a repeat when its set of (company, fiscal period) constituents was already used by "
               "an earlier observation; repeats are excluded from rolling means/SDs. An observation in which at "
               "least one constituent reports a new fiscal period counts as distinct."),
    "CS-U06": ("timeline end", "last calendar quarter end <= data snapshot date",
               "The testing period ends 2026-12-31, but observations after the data snapshot would use an "
               "incomplete information set."),
    "CS-U07": ("subsector DIO change", "mean of company dio_change_yoy",
               "Delta DIO_(B,t) = DIO_(B,t) - DIO_(B,t-4) requires a subsector DIO. Provisionally the mean of "
               "company-level YoY DIO changes (a change in a financial ratio), not DIO of aggregated inventory "
               "and COGS."),
    "CS-U08": ("EXCLUDE_STALE", EXCLUDE_STALE,
               "Preprocessing marks fundamentals older than 135 days as ineligible. Because fiscal Q4 balance-sheet/"
               "cash-flow data becomes available at period end + 90 days (rolled to the next trading session), Q3 "
               "data is 137-138 days old at the 2018-03, 2019-03 and 2024-03 observation dates (also 2016-03 and "
               "2017-03 for packaging), so excluding stale data removes those observations for inventory, PP&E, "
               "CAPEX and DIO metrics (flag insufficient_coverage_due_to_stale). Setting False keeps observations up "
               "to the 200-day maximum age, flagged stale_constituent_included."),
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
