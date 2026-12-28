"""Cross-subsector signals (Section 3 of project-notes/supply-demand-signal-engineering.md).

Modules
-------
config               paths, timeline, coverage and standardization parameters, unresolved decisions
timeline             temporal alignment: company-level observations as of calendar quarter ends
interface            the subsector-series contract between aggregation and the signal formulas
finalized_inputs     Section 2 within-subsector aggregates (incl. combined manufacturing CAPEX) -> contract
standardization      rolling historical z-scores (Sections 3.4, 4.1: calendar window)
engine               generic raw / acceleration / standardized spread calculation
demand_transmission  Section 3.1 relationships
imbalances           Section 3.2 relationships
capacity_investment  Section 3.3 relationships
dependencies         signal dependency registry (Section 3.4)
validation           integrity checks
"""
