"""Paths and parameters for the temporal supply chain modelling stage.

The relationship registry (config/temporal_relationships.json) and
project-notes/temporal-modelling.md are the authoritative specification. Every
numeric parameter that the registry defines is read from it, never redefined
here. Parameters the registry leaves open (evidence-class thresholds, bootstrap
seed, confidence level, plotting) are fixed below BEFORE any estimate was looked
at; they are recorded in run_metadata.json.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

from signal_engineering import subsector_config as scfg

ROOT = scfg.ROOT
REGISTRY_FILE = ROOT / "config" / "temporal_relationships.json"
SPEC_DOC = ROOT / "project-notes" / "temporal-modelling.md"
AGG_CONFIG_FILE = scfg.AGG_CONFIG_FILE
SELECTION_FILE = scfg.SELECTION_FILE
TEMPORAL_SELECTION_FILE = ROOT / "config" / "temporal_relationship_selection.json"   # final decisions (read-only)

SIGNALS_DIR = scfg.SIGNALS_DIR
INPUTS = {
    "panel_equal": scfg.OUTPUTS["panel_equal"],
    "panel_mcap": scfg.OUTPUTS["panel_mcap"],
    "master": scfg.OUTPUTS["master"],
    "contributions": scfg.OUTPUTS["contributions"],
    "diagnostics": scfg.OUTPUTS["diagnostics"],
    "std_monthly": scfg.OUTPUTS["std_monthly"],
    "std_quarterly": scfg.OUTPUTS["std_quarterly"],
    "final_schema": scfg.OUTPUTS["final_schema"],
    "cross_signals": scfg.CROSS_DIR / "cross_subsector_signals.csv",
    "raw_quarterly": scfg.WITHIN_DIR / "quarterly_signals.csv",
    "raw_monthly": scfg.WITHIN_DIR / "monthly_signals.csv",
}

OUT_DIR = ROOT / "data" / "temporal"                       # git-ignored (licensed-data derivative)
PARTIAL_DIR = OUT_DIR / "partial"                           # partial runs never overwrite full-run files
DOC_DIR = ROOT / "project-notes" / "temporal-analysis"
FIG_DIR = DOC_DIR / "figures"                               # git-ignored
GITIGNORE = ROOT / ".gitignore"
GITIGNORE_REQUIRED = ["data/temporal/", "project-notes/temporal-analysis/figures/"]

# Inputs that must be byte-identical after a run (hash-checked by the runner).
PROTECTED_DIRS = [scfg.base.RAW_DIR, scfg.base.PROCESSED_DIR, SIGNALS_DIR,
                  ROOT / "project-notes" / "exploratory_analysis.md"]
PROTECTED_FILES = [REGISTRY_FILE, SPEC_DOC, SELECTION_FILE, AGG_CONFIG_FILE, TEMPORAL_SELECTION_FILE]


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def load_registry(path: Path = REGISTRY_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


REGISTRY = load_registry()
_P = REGISTRY["research_periods"]
ANALYSIS_START = pd.Timestamp(_P["analysis"][0])
ANALYSIS_END = pd.Timestamp(_P["analysis"][1])
INIT_START = pd.Timestamp(_P["initialization"][0])
TESTING_START = pd.Timestamp(_P["testing"][0])
# Everything later than this is dropped immediately after reading (testing period never enters memory).
LOAD_CUTOFF = ANALYSIS_END

LAG_GRIDS = REGISTRY["lag_grids"]
EXTENDED_MIN_PAIRS = int(re.search(r"at least (\d+)", LAG_GRIDS["QQ_extended_capacity"]["condition"]).group(1))
MIN_OBS = REGISTRY["minimum_observations"]
MIN_PAIRS = {"Q": MIN_OBS["full_sample_correlation"]["quarterly_pairs"],
             "M": MIN_OBS["full_sample_correlation"]["monthly_pairs"]}
ROLLING = {"Q": MIN_OBS["rolling"]["quarterly"], "M": MIN_OBS["rolling"]["monthly"]}   # window / min_pairs
MIN_REG = {"Q": MIN_OBS["regression"]["quarterly_obs"], "M": MIN_OBS["regression"]["monthly_obs"]}
MAX_REGRESSORS_Q = MIN_OBS["regression"]["max_regressors_quarterly"]
MIN_TRAIN = {"Q": MIN_OBS["walk_forward"]["min_training_pairs_quarterly"],
             "M": MIN_OBS["walk_forward"]["min_training_pairs_monthly"]}
PRECEDENCE_THRESHOLD = float(re.search(r"below (\d*\.\d+)", REGISTRY["frequency_alignment"]["precedence"]).group(1))

_inf = REGISTRY["methods"]["inference"]
FDR_Q = float(re.search(r"q = (\d*\.\d+)", _inf["multiple_testing"]).group(1))
_m = re.search(r"block (\d+) quarters / (\d+) months, (\d+) draws", _inf["correlation_intervals"])
BLOCK = {"Q": int(_m.group(1)), "M": int(_m.group(2))}
BOOT_DRAWS = int(_m.group(3))
GRANGER_MIN_OBS = int(re.search(r"at least (\d+)", REGISTRY["methods"]["granger_causality"]).group(1))


def hac_bandwidth(n: int, k: int) -> int:
    """Registry: max(k - 1, floor(4 (n / 100)^(2/9)))."""
    return int(max(k - 1, math.floor(4 * (n / 100.0) ** (2.0 / 9.0))))


AGG = json.loads(AGG_CONFIG_FILE.read_text(encoding="utf-8"))
MIN_CONTRIBUTORS = AGG["aggregation"]["min_contributors"]
STALE_DAYS = AGG["aggregation"]["exclude_stale_quarterly_days"]

# Aggregation methods: registry name -> (panel / master method, contributions weight column)
METHODS = {
    "equal_weighted": {"master": "z_equal", "weight": "w_equal", "suffix": "z_ew", "short": "EW"},
    "market_cap_weighted": {"master": "z_marketcap", "weight": "w_marketcap", "suffix": "z_mcw", "short": "MCW"},
    "matched_equal_weighted": {"master": "z_equal_matched", "weight": "w_equal_matched", "suffix": None,
                               "short": "EW-matched"},
}
PRIMARY_METHOD = "equal_weighted"
ROBUSTNESS_METHOD = "market_cap_weighted"

FREQ_UNIT_MONTHS = {"Q": 3, "M": 1}
ALIGNMENT = {   # alignment -> (pairing frequency of source, target, lag unit months)
    "QQ": ("Q", "Q", 3),
    "MM": ("M", "M", 1),
    "MQ": ("Q", "Q", 3),      # source converted to quarterly means first
    "QM": ("Q", "M", 1),
}
# QM: each source quarter is used once per lag, so every lag has one pair per distinct source
# release. Sample-size minimums and rolling windows therefore use the quarterly rules.
EFFECTIVE_FREQ = {"QQ": "Q", "MM": "M", "MQ": "Q", "QM": "Q"}

# --------------------------------------------------------------------------- #
# Parameters not settled by the registry (fixed before estimation)
# --------------------------------------------------------------------------- #
SEED = 20260101
CI_LEVEL = 0.95
MQ_MIN_MONTHS = 2                       # registry: at least 2 of 3 month-ends
MIN_EFFECTIVE_N = 4                     # Fisher-z p-value not reported below this effective n
WALK_FORWARD_MIN_FORECASTS = 5          # fewer forecasts -> reported but flagged indicative_only
SMALL_SAMPLE_INFERENCE_N = 30           # HAC / Fisher p-values below this n are labelled indicative
PHASES = {"2015-2016": (2015, 2016), "2017": (2017, 2017), "2018": (2018, 2018), "2019": (2019, 2019),
          "2020-2021": (2020, 2021)}

# Evidence-class thresholds (registry selection_framework classes). Transparent, not a score.
EVIDENCE_RULES = {
    "stable_share": 0.80,           # share of rolling windows with the expected sign for "stable"
    "opposite_share": 0.20,         # share at or below which rolling windows are "stable_opposite"
    "min_rolling_windows": 3,       # fewer valid windows -> stability "insufficient_windows"
    "single_year_delta": 0.30,      # leave-one-year-out |change in rho| flagged as episode-sensitive
    "dominant_weight": 0.50,        # mean max market-cap weight above which MCW = largely one company
    "aggregation_sign_rule": "EW and MCW prior-lag Pearson have the same sign on common dates",
    "supported": ("expected sign at the prior lag; 95% block-bootstrap interval excludes zero; confirmatory "
                  "BH q <= FDR_Q; rolling stability not 'unstable' or 'stable_opposite'; for prior lag >= 1 the "
                  "augmented-model source coefficient has the expected sign and adjusted R^2 improves on the "
                  "own-lag baseline; for high mechanical dependence the imbalance model beats both "
                  "single-component models"),
    "contradicted": "opposite sign at the prior lag with a 95% block-bootstrap interval excluding zero",
    "insufficient_data": "fewer than the registry minimum of matched pairs at the prior lag (primary method)",
    "inconclusive": "everything else",
}

# Plotting (exploratory-analysis house style)
from exploratory_analysis import config as ea  # noqa: E402

PALETTE = ea.PALETTE
SOURCE_COLOR, TARGET_COLOR = PALETTE[0], PALETTE[1]
TEXT_PRIMARY, TEXT_SECONDARY, GRID, SURFACE = ea.TEXT_PRIMARY, ea.TEXT_SECONDARY, ea.GRID, ea.SURFACE
