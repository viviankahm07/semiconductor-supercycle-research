"""Section 3.2 Supply-Demand Imbalances.

    Demand-Inventory Growth Gap      S = g^Demand_(A,t) - g^Inventory_(B,t)          raw, standardized
    Demand-Inventory Efficiency Gap  S = z^DemandGrowth_(A,t) - z^(Delta DIO)_(B,t)   standardized only
                                     Delta DIO_(B,t) = DIO_(B,t) - DIO_(B,t-4)
    Demand-Capacity Growth Gap       S = g^Demand_(A,t) - g^PPE_(B,t)                raw, standardized

Raw DIO changes (days) are never subtracted from growth rates (fractions).
Inventory and PP&E are financial proxies, not measurements of physical supply,
capacity utilization, shortages or oversupply.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering.cross_subsector import config
from signal_engineering.cross_subsector.engine import Leg, Relationship, compute_relationship
from signal_engineering.cross_subsector.interface import SeriesPanel

N = config.REVIEW_NOTES
PAIRS = {   # (demand subsector, demand metric, supplier subsector, short name, title prefix)
    "end_market_chip_design": ("end_market_demand", "capex", "chip_design", "End-Market / Chip Design"),
    "end_market_memory": ("end_market_demand", "capex", "memory", "End-Market / Memory"),
    "chip_design_foundries": ("chip_design", "revenue", "foundries", "Chip Design / Foundry"),
    "chip_design_packaging": ("chip_design", "revenue", "packaging_testing", "Chip Design / Packaging"),
}
INVENTORY_RATIONALE = {
    "end_market_chip_design": "Measures chip inventory accumulation relative to infrastructure demand.",
    "end_market_memory": "Measures memory inventory accumulation relative to infrastructure demand.",
    "chip_design_foundries": "Measures foundry inventory accumulation relative to chip demand.",
    "chip_design_packaging": "Measures packaging inventory accumulation relative to chip demand.",
}
CAPACITY = {
    "end_market_memory": "Measures infrastructure demand growth relative to memory productive asset expansion.",
    "chip_design_foundries": "Measures chip demand growth relative to fabrication asset expansion.",
    "chip_design_packaging": "Measures chip demand growth relative to packaging asset expansion.",
}


def _review(a, b, extra):
    notes = [N[k] for k in (f"{a}.capex", a, b) if k in N] + [N[extra], N["usd"]]
    return tuple(dict.fromkeys(notes))


def _relationships() -> list[Relationship]:
    rels = []
    for key, (a, am, b, title) in PAIRS.items():
        rels.append(Relationship(
            name=f"inv_gap_{key}", title=f"{title} Inventory Gap", family="demand_inventory_growth_gap",
            section="3.2", first=Leg(a, am), second=Leg(b, "inventory"), source=a, receiving=b,
            transforms=("raw", "standardized"), formula="S^Inventory_(A,B,t) = g^Demand_(A,t) - g^Inventory_(B,t)",
            rationale=INVENTORY_RATIONALE[key],
            interpretation="Positive: demand growth exceeding inventory accumulation; negative: inventory "
                           "accumulation exceeding demand growth.", review=_review(a, b, "inventory")))
        rels.append(Relationship(
            name=f"inv_eff_gap_{key}", title=f"{title} Inventory Efficiency Gap",
            family="demand_inventory_efficiency_gap", section="3.2", first=Leg(a, am), second=Leg(b, "dio"),
            source=a, receiving=b, transforms=("standardized",),
            formula="S^InventoryEfficiency_(A,B,t) = z^DemandGrowth_(A,t) - z^(Delta DIO)_(B,t), "
                    "Delta DIO_(B,t) = DIO_(B,t) - DIO_(B,t-4)",
            rationale="Downstream demand strength relative to changes in supplier inventory absorption efficiency.",
            interpretation="Positive: strong demand growth relative to historical changes in supplier DIO.",
            review=_review(a, b, "inventory")))
    for key, rationale in CAPACITY.items():
        a, am, b, title = PAIRS[key]
        rels.append(Relationship(
            name=f"cap_gap_{key}", title=f"{title} Capacity Gap", family="demand_capacity_growth_gap",
            section="3.2", first=Leg(a, am), second=Leg(b, "ppe"), source=a, receiving=b,
            transforms=("raw", "standardized"), formula="S^Capacity_(A,B,t) = g^Demand_(A,t) - g^PPE_(B,t)",
            rationale=rationale,
            interpretation="Positive: demand growth exceeding productive asset growth (financial proxy; not a "
                           "measure of physical capacity utilization or shortage).", review=_review(a, b, "ppe")))
    return rels


RELATIONSHIPS = _relationships()


def compute(panel: SeriesPanel) -> pd.DataFrame:
    return pd.concat([compute_relationship(r, panel) for r in RELATIONSHIPS], ignore_index=True)
