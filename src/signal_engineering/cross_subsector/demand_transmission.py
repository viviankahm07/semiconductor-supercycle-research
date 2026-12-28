"""Section 3.1 Demand Transmission.

    S^DT_(A,B,t) = g^Demand_(A,t) - g^Revenue_(B,t)

Raw growth spread, acceleration spread and standardized spread for each
relationship. YoY growth; no lead-lag shift between subsectors.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering.cross_subsector import config
from signal_engineering.cross_subsector.engine import TRANSFORMS, Leg, Relationship, compute_relationship
from signal_engineering.cross_subsector.interface import SeriesPanel

N = config.REVIEW_NOTES
FORMULA = "S^DT_(A,B,t) = g^Demand_(A,t) - g^Revenue_(B,t)"
INTERP = ("Positive: source demand proxy growth exceeds realized receiving-subsector revenue growth. May reflect "
          "reporting periods, pricing, product mix, market share and customer exposure, not delayed transmission "
          "alone.")


def _r(name, title, a, am, b, bm, rationale, review):
    return Relationship(name=name, title=title, family="demand_transmission", section="3.1",
                        first=Leg(a, am), second=Leg(b, bm), source=a, receiving=b, transforms=TRANSFORMS,
                        formula=FORMULA, rationale=rationale, interpretation=INTERP, review=tuple(review))


RELATIONSHIPS = [
    _r("dt_end_market_to_chip_design", "End-Market to Chip Design", "end_market_demand", "capex", "chip_design",
       "revenue", "Infrastructure investment creates demand for processors and accelerators.",
       [N["end_market_demand.capex"], N["usd"]]),
    _r("dt_end_market_to_memory", "End-Market to Memory", "end_market_demand", "capex", "memory", "revenue",
       "Data center investment creates demand for memory and storage.",
       [N["end_market_demand.capex"], N["memory"], N["usd"]]),
    _r("dt_chip_design_to_foundries", "Chip Design to Foundries", "chip_design", "revenue", "foundries", "revenue",
       "Increasing chip demand creates demand for wafer manufacturing.", [N["foundries"], N["usd"]]),
    _r("dt_chip_design_to_packaging", "Chip Design to Packaging", "chip_design", "revenue", "packaging_testing",
       "revenue", "Increasing chip demand creates demand for semiconductor assembly and testing.",
       [N["packaging_testing"], N["usd"]]),
    _r("dt_foundries_to_packaging", "Foundries to Packaging", "foundries", "revenue", "packaging_testing", "revenue",
       "Increasing wafer production may translate into additional packaging and testing activity.",
       [N["foundries"], N["packaging_testing"], N["usd"]]),
]


def compute(panel: SeriesPanel) -> pd.DataFrame:
    return pd.concat([compute_relationship(r, panel) for r in RELATIONSHIPS], ignore_index=True)
