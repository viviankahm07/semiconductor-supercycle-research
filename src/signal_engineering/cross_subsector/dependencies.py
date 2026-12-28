"""Signal dependency registry (Section 3.4).

One row per cross-subsector signal with: source / receiving subsector,
required company-level metrics, required within-subsector signals,
aggregation methodology, transformation, economic hypothesis, data coverage,
selection status and review flags.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering.cross_subsector import config
from signal_engineering.cross_subsector.aggregation import coverage_rule
from signal_engineering.cross_subsector.engine import Leg, Relationship
from signal_engineering.cross_subsector.manufacturing_capex import METHOD as MFG_METHOD

TRANSFORM_TEXT = {
    "raw": "raw spread: first term - second term (YoY growth / YoY change)",
    "acceleration": "acceleration spread: a_first - a_second, a = g_t - g_(t-1)",
    "standardized": (f"standardized spread: z_first - z_second, z = (g_t - mu_(t-1)) / sigma_(t-1) over the preceding "
                     f"{config.LOOKBACK_L} distinct observations (min {config.MIN_HISTORY}; CS-U01, CS-U05)"),
}


def _company_metrics(leg: Leg, transform: str) -> list[str]:
    if leg.subsector == config.COMBINED:
        return ["capex_period_usd (standalone, USD; quarterly_fundamentals_panel) for "
                + ", ".join(config.MANUFACTURING_SUBSECTORS)]
    m = config.METRICS[leg.metric]
    return [m["a"] if transform == "acceleration" else m["g"]]


def _within(leg: Leg, transform: str) -> str:
    form = "a" if transform == "acceleration" else "g"
    z = " -> z" if transform == "standardized" else ""
    return f"{leg.key}[{form}]{z}"


def _method(leg: Leg) -> str:
    if leg.subsector == config.COMBINED:
        return f"{leg.key}: {MFG_METHOD} (Section 3.3 monetary sum, matched sample CS-U04)"
    n, f = coverage_rule(leg.subsector)
    return f"{leg.key}: {config.AGGREGATION_METHOD} (min {n} companies and {f:.0%} of universe)"


def registry(relationships: list[Relationship], signals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rel in relationships:
        for tr in rel.transforms:
            name = rel.signal_name(tr)
            s = signals[signals["signal"] == name]
            cov = {}
            for p in config.PERIODS:
                sp = s[s["research_period"] == p]
                cov[f"n_obs_{p}"] = int(len(sp))
                cov[f"n_valid_{p}"] = int(sp["value"].notna().sum())
            valid = s[s["value"].notna()]
            review = list(rel.review)
            if any(l.subsector != config.COMBINED for l in (rel.first, rel.second)):
                review.append("provisional within-subsector aggregation (Section 2 not finalized)")
            if tr == "standardized":
                review.append("lookback L / minimum history unresolved (CS-U01)")
            if tr == "acceleration":
                review.append("subsector acceleration definition (CS-U03)")
            if "dio" in (rel.first.metric, rel.second.metric):
                review.append("subsector DIO change definition (CS-U07)")
            rows.append({
                "signal_name": name, "relationship": rel.name, "title": rel.title, "family": rel.family,
                "section": rel.section, "transformation": tr, "transformation_formula": TRANSFORM_TEXT[tr],
                "relationship_formula": rel.formula,
                "first_term": rel.first.key, "second_term": rel.second.key,
                "source_subsector": rel.source, "receiving_subsector": rel.receiving,
                "required_company_metrics": "; ".join(dict.fromkeys(_company_metrics(rel.first, tr)
                                                                    + _company_metrics(rel.second, tr))),
                "required_within_subsector_signals": f"{_within(rel.first, tr)}; {_within(rel.second, tr)}",
                "aggregation_methodology": f"{_method(rel.first)}; {_method(rel.second)}",
                "aggregation_provisional": any(l.subsector != config.COMBINED for l in (rel.first, rel.second)),
                "economic_hypothesis": rel.rationale, "interpretation": rel.interpretation,
                "availability": "latest availability date of every company observation used (both terms, and the "
                                "z history window); observation dates are calendar quarter ends",
                **cov,
                "first_valid_obs_date": valid["obs_date"].min() if len(valid) else pd.NaT,
                "last_valid_obs_date": valid["obs_date"].max() if len(valid) else pd.NaT,
                "signal_selection_status": "not_evaluated",
                "review_flags": "; ".join(dict.fromkeys(review)),
            })
    return pd.DataFrame(rows)
