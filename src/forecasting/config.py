"""Paths and parameters for forecasting dataset preparation.

Stage parameters come from config/forecasting_config.json; feature mappings come
only from config/forecasting_features.json (the authoritative registry). Nothing here
duplicates an individual feature mapping.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from signal_engineering import config as se
from signal_engineering import subsector_config as scfg

ROOT = se.ROOT
CONFIG_FILE = ROOT / "config" / "forecasting_config.json"
CFG = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
REGISTRY_FILE = ROOT / CFG["feature_registry"]
REGISTRY = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))

# --------------------------------------------------------------------------- #
# Periods
# --------------------------------------------------------------------------- #
PERIODS = {k: (pd.Timestamp(v["start"]), pd.Timestamp(v["end"])) for k, v in CFG["research_periods"].items()}
ANALYSIS_START, ANALYSIS_END = PERIODS["analysis"]
DATA_END = pd.Timestamp(CFG["construction"]["data_end"])
LABEL_ORIGIN_PERIODS = CFG["construction"]["label_origin_periods"]
DATASET_ORIGIN_PERIODS = CFG["construction"]["dataset_origin_periods"]

# --------------------------------------------------------------------------- #
# Universe, target, returns
# --------------------------------------------------------------------------- #
SUBSECTORS = list(CFG["prediction_universe"])
HORIZON = int(CFG["target"]["horizon_months"])
RETURN_COL = CFG["returns"]["daily_return_column"]
MIN_CONSTITUENTS = int(CFG["returns"]["minimum_constituents_per_subsector"])
EXEC = CFG["execution_convention"]
MAX_EXEC_DELAY = int(EXEC["max_execution_delay_days"])
GAP_DAYS = int(EXEC["trading_gap_days"])
CONTROLS = CFG["traditional_controls"]
MOMENTUM_EXCLUDED_FLAGS = list(CONTROLS["momentum_excluded_flags"])


def min_valid_companies(n_eligible: int) -> int:
    """Registry rule max(2, ceil(n_eligible / 2))."""
    return max(2, math.ceil(n_eligible / 2))


# --------------------------------------------------------------------------- #
# Models and features (from the registry)
# --------------------------------------------------------------------------- #
MODELS: dict[str, list[str]] = REGISTRY["models"]
PRIMARY_MODELS = list(CFG["models"]["primary"])
EXTENSION_MODELS = list(CFG["models"]["extension"])
ALL_MODELS = PRIMARY_MODELS + EXTENSION_MODELS
N_INTERCEPTS = int(CFG["models"]["n_subsector_intercepts"])
FEATURES = {f["feature_id"]: f for f in REGISTRY["features"]}
FEATURE_ORDER = [f["feature_id"] for f in REGISTRY["features"]]
CONTROL_FEATURES = [f for f in FEATURE_ORDER if FEATURES[f]["feature_set"] == "traditional"]

GATE = CFG["coverage_gate"]
DIAG = CFG["diagnostics"]
SEED = int(DIAG["random_seed"])

# --------------------------------------------------------------------------- #
# Inputs (read-only) and outputs
# --------------------------------------------------------------------------- #
INPUTS = {
    "daily": se.INPUTS["daily"],
    "companies": se.INPUTS["companies"],
    "company_monthly": scfg.INPUTS["monthly"],
    "panel": scfg.OUTPUTS["panel_equal"],
    "std_monthly": scfg.OUTPUTS["std_monthly"],
    "agg_diagnostics": scfg.OUTPUTS["diagnostics"],
    "cross_signals": scfg.INPUTS["cross_signals"],
}
OUT_DIR = ROOT / "data" / "forecasting"
SUBDIRS = {k: OUT_DIR / k for k in ("targets", "features", "datasets", "diagnostics")}
DOC_DIR = ROOT / "project-notes" / "forecasting-analysis"
DOC_FILE = DOC_DIR / "data-preparation.md"
FIG_DIR = DOC_DIR / "figures"                      # git-ignored (licensed-data derivative)
GITIGNORE = ROOT / ".gitignore"
GITIGNORE_REQUIRED = ["data/forecasting/", "project-notes/forecasting-analysis/figures/"]

# Byte-identical before and after a run.
PROTECTED_DIRS = [se.RAW_DIR, se.PROCESSED_DIR, ROOT / "data" / "signals", ROOT / "data" / "temporal",
                  ROOT / "project-notes" / "exploratory_analysis.md", ROOT / "project-notes" / "temporal-analysis"]
PROTECTED_FILES = [ROOT / "config" / f for f in ("forecasting_features.json", "signal_selection.json",
                                                 "temporal_relationship_selection.json",
                                                 "temporal_relationships.json", "aggregation_config.json",
                                                 "forecasting_config.json")] + \
                  [ROOT / "project-notes" / f for f in ("probabalistic-forecasting.md", "forecasting-features.md")]


def period_of(dates) -> pd.Series:
    d = pd.to_datetime(pd.Series(dates))
    out = pd.Series("unassigned", index=d.index, dtype=object)
    for name, (lo, hi) in PERIODS.items():
        out[(d >= lo) & (d <= hi)] = name
    return out
