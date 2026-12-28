"""Configuration for the cross-subsector exploratory analysis (visualization only).

Signal names, formulas, families, terms and source/receiving subsectors are READ
from data/signals/cross_subsector/signal_dependencies.csv (the dependency
registry); nothing here redefines a signal. This file only adds display
settings, family grouping and the preliminary hypothesis text for each
relationship. Hypotheses are statements to be examined, not findings.

Only the analysis period is ever read into a plot or a statistic (observation
date in 2015-01-01..2021-12-31 and every input available by that date).
"""
from __future__ import annotations

from exploratory_analysis import config as base

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = base.ROOT
CS_DIR = ROOT / "data" / "signals" / "cross_subsector"
INPUTS = {
    "signals": CS_DIR / "cross_subsector_signals.csv",
    "inputs": CS_DIR / "subsector_inputs.csv",
    "registry": CS_DIR / "signal_dependencies.csv",
    "within_quarterly": ROOT / "data" / "signals" / "within_subsector" / "quarterly_signals.csv",
    "validation": CS_DIR / "validation_issues.csv",
    "companies": base.INPUTS["companies"],
}
SPEC_DOC = ROOT / "project-notes" / "supply-demand-signal-engineering.md"
DOC = base.DOCS_DIR / "cross_subsector.md"
FIGURES_DIR = base.FIGURES_DIR / "cross_subsector"          # git-ignored with the rest of figures/
MANIFEST = FIGURES_DIR / "plot_manifest.csv"

# Inputs, earlier-stage code and every existing document must be byte-identical after a run.
PROTECTED_DIRS = base.PROTECTED_DIRS + [CS_DIR, ROOT / "data" / "signals" / "within_subsector"]
PROTECTED_FILES = base.PROTECTED_FILES + [SPEC_DOC] + [
    base.DOCS_DIR / f"{s}.md" for s in base.subsector_names()]

ANALYSIS_PERIOD = base.ANALYSIS_PERIOD
ANALYSIS_START = base.ANALYSIS_START
ANALYSIS_END = base.ANALYSIS_END

# --------------------------------------------------------------------------- #
# Colours: one fixed colour per subsector in every figure. The default palette's
# six hues are assigned so that every pair of subsectors that shares a panel
# passes the colour-vision check (validated pairwise, light surface). The
# combined-manufacturing aggregate uses the palette's seventh slot. Spreads are
# derived quantities, not subsectors, and are drawn in the primary text ink.
# --------------------------------------------------------------------------- #
SUBSECTOR_COLORS = {
    "end_market_demand": "#f47230",
    "chip_design": "#257de0",
    "memory": "#00b894",
    "foundries": "#f2a600",
    "packaging_testing": "#ee7fac",
    "equipment": "#008a17",
    "manufacturing_combined": "#6a4ce2",
}
SPREAD_COLOR = base.TEXT_PRIMARY
SUBSECTOR_LABELS = {
    "end_market_demand": "End-market demand",
    "chip_design": "Chip design",
    "memory": "Memory",
    "foundries": "Foundries",
    "packaging_testing": "Packaging & testing",
    "equipment": "Equipment",
    "manufacturing_combined": "Combined manufacturing",
}
METRIC_LABELS = {"revenue": "revenue", "capex": "CAPEX", "inventory": "inventory", "ppe": "net PP&E",
                 "dio": "DIO"}

# Display units (scale applied to the stored value). Percent and percentage points
# reuse the company-level definitions; z-scores are shown in historical standard
# deviations with a sigma suffix so they cannot be mistaken for percentage points.
UNITS = {
    "pct": base.UNITS["pct"],
    "pp": base.UNITS["pp"],
    "days": base.UNITS["days"],
    "z": {"scale": 1.0, "suffix": "σ", "label": "z-score (historical s.d.)"},
}
TRANSFORMS = ["raw", "acceleration", "standardized"]
TRANSFORM_LABELS = {"raw": "Raw growth spread", "acceleration": "Acceleration spread",
                    "standardized": "Standardized spread"}
SPREAD_UNIT = {"raw": "pp", "acceleration": "pp", "standardized": "z"}

# --------------------------------------------------------------------------- #
# Families: registry family -> (document section, Section 3 subsection, heading)
# --------------------------------------------------------------------------- #
FAMILIES = {
    "demand_transmission": ("4.1", "3.1", "Demand Transmission"),
    "demand_inventory_growth_gap": ("4.2", "3.2", "Demand-Inventory Growth Gaps"),
    "demand_inventory_efficiency_gap": ("4.2", "3.2", "Demand-Inventory Efficiency Gaps"),
    "demand_capacity_growth_gap": ("4.2", "3.2", "Demand-Capacity Growth Gaps"),
    "demand_investment_gap": ("4.3", "3.3", "Demand-Investment Gaps"),
    "equipment_demand_transmission": ("4.3", "3.3", "Equipment Demand Transmission"),
    "equipment_capacity_expansion_gap": ("4.3", "3.3", "Equipment-Capacity Expansion Gaps"),
}
SECTIONS = {
    "demand_transmission": ("4.1", "Demand Transmission"),
    "supply_demand_imbalances": ("4.2", "Supply-Demand Imbalances"),
    "capacity_investment": ("4.3", "Capacity Investment and Expansion"),
}
SECTION_OF = {"4.1": "demand_transmission", "4.2": "supply_demand_imbalances", "4.3": "capacity_investment"}

# --------------------------------------------------------------------------- #
# Section 2 (within-subsector aggregation) rules, used only to CHECK and DESCRIBE the
# cross-subsector inputs, which are the finalized Section 2 aggregates in
# data/signals/within_subsector. Nothing here recalculates or substitutes an aggregate.
# Keys: (metric, form) of a subsector input leg.
# --------------------------------------------------------------------------- #
SECTION2_RULES = {
    ("revenue", "g"): "matched aggregate monetary growth: sum(X_t) / sum(X_t-4) - 1 over the matched set (2.1, 2.2)",
    ("capex", "g"): "matched aggregate quarterly CAPEX growth (capex_period_usd) (2.2 Capacity Investment)",
    ("inventory", "g"): "matched aggregate inventory growth (2.2 Inventory Dynamics)",
    ("ppe", "g"): "matched aggregate net PP&E growth (2.2 Capacity Investment)",
    ("revenue", "a"): "change in aggregate growth, common constituent set where feasible (2.1)",
    ("capex", "a"): "change in aggregate growth, common constituent set where feasible (2.1)",
    ("ppe", "a"): "change in aggregate growth, common constituent set where feasible (2.1)",
    ("dio", "g"): "change in aggregate DIO = sum(avg inventory) / sum(COGS / days), comparable coverage (2.2)",
}
SECTION2_COVERAGE = {"min_constituents": 2, "min_fraction": 2 / 3,
                     "denominator": "eligible constituents that have entered the observable universe (2.3)"}

# --------------------------------------------------------------------------- #
# Preliminary hypotheses (one per relationship). Economic rationale is taken
# verbatim from the registry / signal engineering tables.
# --------------------------------------------------------------------------- #
TRANSFORM_HYPOTHESIS = {
    "raw": "The raw spread is meaningful if its sign and its sustained swings line up with recognisable "
           "phases of the cycle (for example 2017-2018 expansion, the 2019 correction, the 2020-2021 recovery).",
    "acceleration": "The acceleration spread is meaningful if it turns before the raw spread does, marking "
                    "inflections in relative momentum rather than levels.",
    "standardized": "The standardized spread is meaningful if removing each leg's own historical mean and "
                    "volatility leaves turning points that the raw spread obscures because one leg is "
                    "structurally faster-growing or more volatile.",
}

HYPOTHESES = {
    "dt_end_market_to_chip_design":
        "Positive gaps should occur when hyperscaler CAPEX expands ahead of chip-design revenue, and should "
        "narrow as orders for processors and accelerators are realized.",
    "dt_end_market_to_memory":
        "Positive gaps should occur when hyperscaler CAPEX expands ahead of memory revenue; because memory "
        "revenue also reflects prices, gaps may be larger and more abrupt than for chip design.",
    "dt_chip_design_to_foundries":
        "Positive gaps should occur when chip-design revenue grows faster than foundry revenue, for example "
        "while designers draw on wafer inventory or before additional wafer starts are recognised.",
    "dt_chip_design_to_packaging":
        "Positive gaps should occur when chip-design revenue grows faster than assembly and test revenue, and "
        "should narrow as back-end volumes catch up.",
    "dt_foundries_to_packaging":
        "Positive gaps should occur when wafer revenue grows faster than packaging revenue; persistent gaps "
        "would suggest packaging volumes respond with a delay to front-end activity.",
    "inv_gap_end_market_chip_design":
        "Positive gaps (demand growing faster than designers' inventory) should coincide with tight supply; "
        "falling or negative gaps should precede or accompany inventory corrections.",
    "inv_gap_end_market_memory":
        "Positive gaps should coincide with tight memory supply; negative gaps should coincide with memory "
        "inventory build-ups that precede price declines.",
    "inv_gap_chip_design_foundries":
        "Positive gaps should coincide with designers' demand outpacing foundry inventory accumulation; "
        "declining gaps may indicate foundry work-in-process building ahead of demand.",
    "inv_gap_chip_design_packaging":
        "Positive gaps should coincide with designers' demand outpacing packaging inventory; because packaging "
        "is largely a service business, its inventory is mostly materials and the signal may be weak.",
    "inv_eff_gap_end_market_chip_design":
        "Positive values (strong demand relative to its history while designers' DIO change is low relative "
        "to its history) should coincide with improving inventory absorption.",
    "inv_eff_gap_end_market_memory":
        "Positive values should coincide with strong infrastructure demand and improving memory inventory "
        "absorption; negative values with weak demand and lengthening memory DIO.",
    "inv_eff_gap_chip_design_foundries":
        "Positive values should coincide with strong designer demand and improving foundry inventory "
        "absorption.",
    "inv_eff_gap_chip_design_packaging":
        "Positive values should coincide with strong designer demand and improving packaging inventory "
        "absorption; packaging DIO is short and may carry little cyclical information.",
    "cap_gap_end_market_memory":
        "Positive gaps (demand growing faster than memory PP&E) should coincide with tightening memory "
        "supply; persistent negative gaps with asset growth ahead of demand.",
    "cap_gap_chip_design_foundries":
        "Positive gaps should coincide with chip demand outpacing growth in the foundry asset base; persistent "
        "negative gaps with fab expansion ahead of demand.",
    "cap_gap_chip_design_packaging":
        "Positive gaps should coincide with chip demand outpacing the packaging asset base; persistent "
        "negative gaps with packaging asset expansion ahead of demand.",
    "invest_gap_end_market_memory":
        "Positive gaps (memory CAPEX growing faster than hyperscaler CAPEX) should appear during memory "
        "investment booms; persistent negative gaps would suggest conservative memory investment.",
    "invest_gap_chip_design_foundries":
        "Positive gaps (foundry CAPEX growing faster than chip-design revenue) should appear when foundries "
        "invest ahead of demand; negative gaps when investment lags demand.",
    "invest_gap_chip_design_packaging":
        "Positive gaps should appear when packaging investment runs ahead of chip demand; negative gaps when "
        "it lags.",
    "equip_dt_foundries_to_equipment":
        "Positive gaps (foundry CAPEX growing faster than equipment revenue) should precede strengthening "
        "equipment revenue as tools are delivered and accepted.",
    "equip_dt_memory_to_equipment":
        "Positive gaps (memory CAPEX growing faster than equipment revenue) should precede strengthening "
        "equipment revenue; memory CAPEX cycles are often sharper than foundry cycles.",
    "equip_dt_packaging_to_equipment":
        "Packaging CAPEX buys mostly back-end tools that the selected front-end equipment makers supply only "
        "in part, so a weak or inconsistent relationship would be expected.",
    "equip_dt_manufacturing_to_equipment":
        "Combined manufacturing CAPEX growth should track equipment revenue growth more closely than any single "
        "subsector's CAPEX; positive gaps should precede strengthening equipment revenue.",
    "expansion_gap_equipment_foundries":
        "Positive gaps (equipment revenue growing faster than foundry PP&E) should precede faster foundry PP&E "
        "growth as tools are installed and capitalised.",
    "expansion_gap_equipment_memory":
        "Positive gaps should precede faster memory PP&E growth as tools are installed.",
    "expansion_gap_equipment_packaging":
        "Front-end equipment revenue is only loosely related to packaging assets, so a weak relationship would "
        "be expected.",
}
