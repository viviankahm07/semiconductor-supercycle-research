"""Paths and parameters for the signal selection / standardization / standardized
subsector aggregation stage (run_subsector_signals.py).

Numeric parameters live in config/aggregation_config.json; research periods,
fundamentals staleness and output-writing rules are imported from the existing
signal-engineering configuration, never redefined.
"""
from __future__ import annotations

import json

from signal_engineering import config as base
from signal_engineering.within_subsector import config as ws

ROOT = base.ROOT
CONFIG_DIR = ROOT / "config"
AGG_CONFIG_FILE = CONFIG_DIR / "aggregation_config.json"
SELECTION_FILE = CONFIG_DIR / "signal_selection.json"
DOCS_DIR = ROOT / "project-notes" / "exploratory_analysis.md"
SUBSECTORS = list(ws.SUBSECTORS)
DOC_FILES = {s: DOCS_DIR / f"{s}.md" for s in SUBSECTORS}
CROSS_DOC = DOCS_DIR / "cross_subsector.md"

SIGNALS_DIR = ROOT / "data" / "signals"
COMPANY_DIR = SIGNALS_DIR / "company_level"
CROSS_DIR = SIGNALS_DIR / "cross_subsector"
WITHIN_DIR = SIGNALS_DIR / "within_subsector"
STD_DIR = SIGNALS_DIR / "standardized"
SUB_DIR = SIGNALS_DIR / "subsector_level"
FINAL_DIR = SIGNALS_DIR / "final"
WRITE_ROOT = SIGNALS_DIR                      # writes are refused outside data/signals/
OWN_DIRS = [STD_DIR, SUB_DIR, FINAL_DIR]      # the only directories this stage writes

INPUTS = {
    "quarterly": COMPANY_DIR / "quarterly_signals.csv",
    "monthly": COMPANY_DIR / "monthly_signals.csv",
    "schema": COMPANY_DIR / "signal_schema.csv",
    "panel": base.INPUTS["monthly"],                  # processed monthly company panel (market cap)
    "companies": base.INPUTS["companies"],
    "cross_signals": CROSS_DIR / "cross_subsector_signals.csv",
    "cross_registry": CROSS_DIR / "signal_dependencies.csv",
}
OUTPUTS = {
    "std_quarterly": STD_DIR / "quarterly_signals.csv",
    "std_monthly": STD_DIR / "monthly_signals.csv",
    "std_coverage": STD_DIR / "coverage_summary.csv",
    "std_validation": STD_DIR / "validation_issues.csv",
    "master": SUB_DIR / "monthly_signals_master.csv",
    "contributions": SUB_DIR / "aggregation_contributions.csv",
    "diagnostics": SUB_DIR / "aggregation_diagnostics.csv",
    "sub_coverage": SUB_DIR / "coverage_summary.csv",
    "sub_schema": SUB_DIR / "signal_schema.csv",
    "panel_equal": FINAL_DIR / "monthly_research_panel_equal_weighted.csv",
    "panel_mcap": FINAL_DIR / "monthly_research_panel_market_cap_weighted.csv",
    "final_schema": FINAL_DIR / "signal_schema.csv",
    "final_validation": FINAL_DIR / "validation_issues.csv",
    "selection_summary": FINAL_DIR / "signal_selection_summary.md",
}
# Must be byte-identical after a run.
PROTECTED = [base.RAW_DIR, base.PROCESSED_DIR, COMPANY_DIR, CROSS_DIR, WITHIN_DIR, DOCS_DIR,
             ROOT / "project-notes" / "supply-demand-signal-engineering.md"]

PERIODS = base.PERIODS
STALE_DAYS = base.FUNDAMENTALS_STALE_DAYS


def load_params() -> dict:
    return json.loads(AGG_CONFIG_FILE.read_text(encoding="utf-8"))


P = load_params()
Q_LOOKBACK = P["standardization"]["quarterly"]["lookback_fiscal_quarters"]
Q_MIN_OBS = P["standardization"]["quarterly"]["min_valid_observations"]
M_LOOKBACK = P["standardization"]["monthly"]["lookback_months"]
M_MIN_OBS = P["standardization"]["monthly"]["min_valid_observations"]
DDOF = P["standardization"]["ddof"]
NEAR_ZERO_ABS = P["standardization"]["near_zero_std_absolute"]
NEAR_ZERO_REL = P["standardization"]["near_zero_std_relative_to_mean"]
EXTREME_Z = P["standardization"]["extreme_abs_z_flag"]
ALREADY_STANDARDIZED = set(P["standardization"]["already_standardized_signals"])
MIN_CONTRIBUTORS = P["aggregation"]["min_contributors"]
STALE_EXCLUDE_DAYS = P["aggregation"]["exclude_stale_quarterly_days"]
MCAP_MAX_AGE = P["aggregation"]["market_cap_max_age_days"]
REQUIRE_LISTED = P["aggregation"]["require_listed"]
XS_LOOKBACK = P["cross_subsector"]["series_z"]["lookback_calendar_quarters"]
XS_MIN_OBS = P["cross_subsector"]["series_z"]["min_valid_observations"]

# Decisions not fixed by the request; written to validation_issues.csv and documented
# in project-notes/standardization.md and aggregation-methodology.md.
DECISIONS = {
    "SA-01": "Quarterly z history: fiscal quarters idx-12..idx-1 available on or before the current observation; "
             "fiscal periods released together (pre-IPO batches) count as history for later periods, but only the "
             "newest known period ever reaches the monthly panel.",
    "SA-02": "Near-zero historical standard deviation: std <= max(1e-12, 1e-8 * |mean|) -> missing, flagged.",
    "SA-03": "|z| > 4 is flagged as extreme and kept (no winsorizing or clipping).",
    "SA-04": "Only signals retained in at least one subsector are standardized; deprioritized signals stay in the "
             "existing datasets untouched. pe_zscore is already standardized and is not standardized again.",
    "SA-05": "Quarterly-native contributors more than 135 days past their availability date at the month-end are "
             "eligible but excluded (existing stale rule).",
    "SA-06": "Eligibility: in the subsector, listed at the month-end (pre-IPO months excluded), and a valid raw "
             "value of the signal has been observable on or before that month-end.",
    "SA-07": "Market cap: monthly company panel market_cap_usd at a market date on or before the month-end and at "
             "most 10 days old (existing market max age); non-positive values excluded.",
    "SA-08": "Minimum coverage for standardized aggregates is 2 contributors (no fraction rule), unlike the "
             "Section 2 raw aggregates (2 and 2/3 of eligible constituents), which are unchanged.",
    "SA-09": "Cross-subsector formulas use Section 2 raw amount aggregates; no equal- or market-cap-weighted "
             "variants are created because they would change the formula. Both final panels carry the same "
             "cross-subsector values.",
    "SA-10": "Retained raw cross-subsector variants additionally get a series-level z over the preceding 12 "
             "calendar quarters (min 8, same rule as Section 4.1); existing standardized variants are not "
             "standardized again.",
    "SA-11": "Cross-subsector signals are mapped only to their receiving (target) subsector. Month-end m takes the "
             "latest calendar quarter-end observation on or before m; a missing quarter is not filled from an "
             "earlier one.",
    "SA-12": "Where a summary-table decision and the ticked checkbox disagree, the summary table is used "
             "provisionally and the conflict is reported.",
}
