"""Generic cross-subsector spread calculation (Section 3, "Cross-Subsector Signal Construction").

    raw            S = X_first,t - X_second,t                (YoY growth or YoY change)
    acceleration   S = a_first,t - a_second,t                (a = g_t - g_(t-1))
    standardized   S = z_first,t - z_second,t

``first`` / ``second`` are the two terms in the order written in the
specification (e.g. the Demand-Investment Gap is g^CAPEX_B - g^Demand_A, so its
first term is the investment proxy). Source and receiving subsectors are
recorded separately for the dependency registry.

A signal is computed only when both inputs are present (each input already
encodes its coverage requirement); its availability date is the later of the
two inputs' availability dates (for z: including the history window). No lag
or shift is applied between subsectors.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from signal_engineering.common import FLAG_SEP, assign_period
from signal_engineering.cross_subsector import config
from signal_engineering.cross_subsector.interface import SeriesPanel

TRANSFORMS = ("raw", "acceleration", "standardized")


@dataclass(frozen=True)
class Leg:
    subsector: str
    metric: str

    @property
    def key(self) -> str:
        return f"{self.subsector}.{self.metric}"

    @property
    def label(self) -> str:
        return f"{config.SUBSECTOR_LABELS[self.subsector]} {config.METRICS[self.metric]['label'] if self.metric in config.METRICS else self.metric}"


@dataclass(frozen=True)
class Relationship:
    name: str                    # e.g. dt_end_market_to_chip_design
    title: str                   # e.g. End-Market to Chip Design
    family: str                  # e.g. demand_transmission
    section: str                 # 3.1 / 3.2 / 3.3
    first: Leg
    second: Leg
    source: str                  # source subsector (economic direction)
    receiving: str               # receiving / supplying subsector
    transforms: tuple[str, ...]
    formula: str
    rationale: str
    interpretation: str = ""
    review: tuple[str, ...] = field(default_factory=tuple)

    def signal_name(self, transform: str) -> str:
        return f"{self.name}__{transform}"


def _leg_values(panel: SeriesPanel, leg: Leg, transform: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    form = "a" if transform == "acceleration" else "g"
    f = panel.get(leg.subsector, leg.metric, form)
    if transform == "standardized":
        return f["z"], f["z_available_date"], f["z_flags"].fillna("") + FLAG_SEP + f["flags"].fillna("")
    return f["value"], f["available_date"], f["flags"].fillna("")


def _tag(flags: pd.Series, prefix: str) -> pd.Series:
    keep = ("insufficient_coverage", "constituent_set_changed", "mixed_reporting_periods", "insufficient_history",
            "zero_historical_std", "input_missing", "non_positive_base_sum", "stale_constituent_excluded",
            "missing_constituent", "stale_constituent_included")
    out = []
    for f in flags:
        codes = [c for c in (f.split(FLAG_SEP) if f else []) if c.startswith(keep)]
        out.append(FLAG_SEP.join(f"{prefix}:{c}" for c in dict.fromkeys(codes)))
    return pd.Series(out, index=flags.index)


def compute_relationship(rel: Relationship, panel: SeriesPanel) -> pd.DataFrame:
    frames = []
    for tr in rel.transforms:
        v1, a1, f1 = _leg_values(panel, rel.first, tr)
        v2, a2, f2 = _leg_values(panel, rel.second, tr)
        both = v1.notna() & v2.notna()
        value = (v1 - v2).where(both)
        av = pd.concat([a1, a2], axis=1).max(axis=1).where(both)
        flags = _tag(f1, rel.first.key) + FLAG_SEP + _tag(f2, rel.second.key)
        missing = pd.Series(np.where(v1.isna() & v2.isna(), "both_inputs_missing",
                                     np.where(v1.isna(), "first_input_missing",
                                              np.where(v2.isna(), "second_input_missing", ""))), index=v1.index)
        flags = (missing + FLAG_SEP + flags).str.replace(r"\|{2,}", FLAG_SEP, regex=True).str.strip(FLAG_SEP)
        g1 = panel.get(rel.first.subsector, rel.first.metric, "a" if tr == "acceleration" else "g")
        g2 = panel.get(rel.second.subsector, rel.second.metric, "a" if tr == "acceleration" else "g")
        frames.append(pd.DataFrame({
            "obs_date": panel.timeline, "signal": rel.signal_name(tr), "relationship": rel.name,
            "family": rel.family, "section": rel.section, "transformation": tr, "value": value.to_numpy(),
            "available_date": av.to_numpy(),
            "first_term": rel.first.key, "first_value": v1.to_numpy(), "first_available_date": a1.to_numpy(),
            "first_n_constituents": g1["n_constituents"].to_numpy(),
            "first_constituents": g1["constituents"].to_numpy(),
            "second_term": rel.second.key, "second_value": v2.to_numpy(), "second_available_date": a2.to_numpy(),
            "second_n_constituents": g2["n_constituents"].to_numpy(),
            "second_constituents": g2["constituents"].to_numpy(),
            "source_subsector": rel.source, "receiving_subsector": rel.receiving,
            "signal_flags": flags.to_numpy(),
        }))
    out = pd.concat(frames, ignore_index=True)
    out["research_period"] = assign_period(out["obs_date"])
    return out
