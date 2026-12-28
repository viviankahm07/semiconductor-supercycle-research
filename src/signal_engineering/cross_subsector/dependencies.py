"""Signal dependency registry (Section 3.4).

One row per cross-subsector signal with: source / receiving subsector,
required company-level metrics, required within-subsector signals,
aggregation methodology, transformation, economic hypothesis, data coverage,
selection status and review flags.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering.cross_subsector import config
from signal_engineering.cross_subsector.engine import Leg, Relationship
from signal_engineering.within_subsector import config as ws

TRANSFORM_TEXT = {
    "raw": "raw spread: first term - second term (YoY growth / YoY change)",
    "acceleration": "acceleration spread: a_first - a_second, a = g_t - g_(t-1)",
    "standardized": (f"standardized spread: z_first - z_second, z = (g_t - mu_(t-1)) / sigma_(t-1) over the preceding "
                     f"{config.LOOKBACK_L} calendar quarters (min {config.MIN_HISTORY} valid prior observations, repeats "
                     f"excluded; Section 4.1, CS-U01, CS-U05)"),
}


_INPUTS = {"revenue": "revenue_usd", "capex": "capex_period_usd (standalone, 3-month)", "inventory": "inventory_usd",
           "ppe": "ppe_net_usd", "dio": "inventory_usd (average of t, t-1), cogs_usd, fiscal period length"}


def _company_metrics(leg: Leg, transform: str) -> list[str]:
    where = ", ".join(config.MANUFACTURING_SUBSECTORS) if leg.subsector == config.COMBINED else leg.subsector
    return [f"{_INPUTS[leg.metric]} ({where})"]


def _within(leg: Leg, transform: str) -> str:
    form = "a" if transform == "acceleration" else "g"
    z = " -> z" if transform == "standardized" else ""
    return f"{leg.subsector}.{config.METRICS[leg.metric][form]}{z}"


def _method(leg: Leg) -> str:
    n, f = ws.MIN_CONSTITUENTS, ws.MIN_COVERAGE_FRACTION
    extra = " (each manufacturing subsector covered)" if leg.subsector == config.COMBINED else ""
    return (f"{leg.key}: {config.AGGREGATION_METHOD} (Section 2 matched aggregate; min {n} companies and "
            f"{f:.0%} of eligible constituents{extra})")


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
            for leg in (rel.first, rel.second):
                if leg.subsector in ("memory", "foundries", "packaging_testing", config.COMBINED):
                    review.append(f"{leg.subsector}: monetary aggregate often led by one constituent; check "
                                  "dominance_share (within_subsector dominance_summary.csv)")
            if tr == "standardized":
                review.append("Section 4.1 baseline lookback (12 calendar quarters, min 8; CS-U01)")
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
                "aggregation_provisional": False,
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
