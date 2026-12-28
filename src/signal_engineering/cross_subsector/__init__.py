"""Cross-subsector signals (Section 3 of project-notes/signal-engineering.md).

Modules
-------
config               paths, timeline, coverage and standardization parameters, unresolved decisions
timeline             temporal alignment: company-level observations as of calendar quarter ends
interface            the subsector-series contract between aggregation and the signal formulas
aggregation          PROVISIONAL within-subsector aggregation (replaceable by the Section 2 method)
manufacturing_capex  combined manufacturing CAPEX (monetary sum, Section 3.3)
standardization      rolling historical z-scores (Section 3.4)
engine               generic raw / acceleration / standardized spread calculation
demand_transmission  Section 3.1 relationships
imbalances           Section 3.2 relationships
capacity_investment  Section 3.3 relationships
dependencies         signal dependency registry (Section 3.4)
validation           integrity checks
"""
