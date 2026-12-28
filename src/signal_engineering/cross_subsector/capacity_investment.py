"""Section 3.3 Capacity Investment and Expansion.

    Demand-Investment Gap            S = g^CAPEX_(B,t) - g^Demand_(A,t)        (investment term first)
    Equipment Demand Transmission    S = g^CAPEX_(A,t) - g^Revenue_(E,t)
    Manufacturing to Equipment       S = g^MfgCAPEX_t - g^EquipmentRevenue_t  (combined monetary CAPEX)
    Equipment-Capacity Expansion     S = g^Revenue_(E,t) - g^PPE_(B,t)

Raw growth spread, acceleration spread and standardized spread for every
relationship ("Calculate raw growth spreads, acceleration spreads, and
standardized growth spreads for each capacity investment relationship").
"""
from __future__ import annotations

import pandas as pd

from signal_engineering.cross_subsector import config
from signal_engineering.cross_subsector.engine import TRANSFORMS, Leg, Relationship, compute_relationship
from signal_engineering.cross_subsector.interface import SeriesPanel

N = config.REVIEW_NOTES
C = config.COMBINED
EQ_REV = [N["equipment.revenue"], N["usd"]]


def _rel(name, title, family, first, second, source, receiving, formula, rationale, review, interp=""):
    return Relationship(name=name, title=title, family=family, section="3.3", first=first, second=second,
                        source=source, receiving=receiving, transforms=TRANSFORMS, formula=formula,
                        rationale=rationale, interpretation=interp, review=tuple(dict.fromkeys(review)))


INV = "S^Investment_(A,B,t) = g^CAPEX_(B,t) - g^Demand_(A,t)"
EQ = "S^Equipment_(A,E,t) = g^CAPEX_(A,t) - g^Revenue_(E,t)"
EXP = "S^Expansion_(E,B,t) = g^Revenue_(E,t) - g^PPE_(B,t)"
MFG = ("CAPEX^Mfg_t = CAPEX^Foundries_t + CAPEX^Memory_t + CAPEX^Packaging_t; g^MfgCAPEX_t = CAPEX^Mfg_t / "
       "CAPEX^Mfg_(t-4) - 1; S_t = g^MfgCAPEX_t - g^EquipmentRevenue_t")

RELATIONSHIPS = [
    _rel("invest_gap_end_market_memory", "End-Market / Memory Investment Gap", "demand_investment_gap",
         Leg("memory", "capex"), Leg("end_market_demand", "capex"), "end_market_demand", "memory", INV,
         "Measures memory investment growth relative to infrastructure demand.",
         [N["end_market_demand.capex"], N["memory"], N["usd"]],
         "Positive: manufacturing investment growing faster than downstream demand."),
    _rel("invest_gap_chip_design_foundries", "Chip Design / Foundry Investment Gap", "demand_investment_gap",
         Leg("foundries", "capex"), Leg("chip_design", "revenue"), "chip_design", "foundries", INV,
         "Measures fabrication investment growth relative to chip demand.", [N["foundries"], N["usd"]],
         "Positive: manufacturing investment growing faster than downstream demand."),
    _rel("invest_gap_chip_design_packaging", "Chip Design / Packaging Investment Gap", "demand_investment_gap",
         Leg("packaging_testing", "capex"), Leg("chip_design", "revenue"), "chip_design", "packaging_testing", INV,
         "Measures packaging investment growth relative to chip demand.", [N["packaging_testing"], N["usd"]],
         "Positive: manufacturing investment growing faster than downstream demand."),
    _rel("equip_dt_foundries_to_equipment", "Foundry to Equipment", "equipment_demand_transmission",
         Leg("foundries", "capex"), Leg("equipment", "revenue"), "foundries", "equipment", EQ,
         "Fabrication investment generates demand for manufacturing equipment.", [N["foundries"], *EQ_REV],
         "Positive: manufacturing investment growth not yet translated into realized equipment sales."),
    _rel("equip_dt_memory_to_equipment", "Memory to Equipment", "equipment_demand_transmission",
         Leg("memory", "capex"), Leg("equipment", "revenue"), "memory", "equipment", EQ,
         "Memory capacity investment generates demand for production equipment.", [N["memory"], *EQ_REV],
         "Positive: manufacturing investment growth not yet translated into realized equipment sales."),
    _rel("equip_dt_packaging_to_equipment", "Packaging to Equipment", "equipment_demand_transmission",
         Leg("packaging_testing", "capex"), Leg("equipment", "revenue"), "packaging_testing", "equipment", EQ,
         "Packaging capacity investment generates demand for assembly and testing equipment.",
         [N["packaging_testing"], *EQ_REV],
         "Positive: manufacturing investment growth not yet translated into realized equipment sales."),
    _rel("equip_dt_manufacturing_to_equipment", "Manufacturing to Equipment", "equipment_demand_transmission",
         Leg(C, "capex"), Leg("equipment", "revenue"), C, "equipment", MFG,
         "Measures equipment revenue relative to aggregate semiconductor manufacturing investment.",
         [N["foundries"], N["memory"], N["packaging_testing"], *EQ_REV,
          "manufacturing CAPEX includes expenditures beyond semiconductor equipment purchases"],
         "Positive: manufacturing investment growth not yet translated into realized equipment sales."),
    _rel("expansion_gap_equipment_foundries", "Equipment / Foundry Expansion Gap", "equipment_capacity_expansion_gap",
         Leg("equipment", "revenue"), Leg("foundries", "ppe"), "equipment", "foundries", EXP,
         "Equipment purchases may precede fabrication capacity expansion.", [*EQ_REV, N["foundries"], N["ppe"]],
         "Positive: equipment activity expanding faster than the existing productive asset base."),
    _rel("expansion_gap_equipment_memory", "Equipment / Memory Expansion Gap", "equipment_capacity_expansion_gap",
         Leg("equipment", "revenue"), Leg("memory", "ppe"), "equipment", "memory", EXP,
         "Equipment purchases may precede memory production expansion.", [*EQ_REV, N["memory"], N["ppe"]],
         "Positive: equipment activity expanding faster than the existing productive asset base."),
    _rel("expansion_gap_equipment_packaging", "Equipment / Packaging Expansion Gap",
         "equipment_capacity_expansion_gap", Leg("equipment", "revenue"), Leg("packaging_testing", "ppe"),
         "equipment", "packaging_testing", EXP, "Equipment purchases may precede packaging capacity expansion.",
         [*EQ_REV, N["packaging_testing"], N["ppe"]],
         "Positive: equipment activity expanding faster than the existing productive asset base."),
]


def compute(panel: SeriesPanel) -> pd.DataFrame:
    return pd.concat([compute_relationship(r, panel) for r in RELATIONSHIPS], ignore_index=True)
