"""PROVISIONAL within-subsector aggregation (Section 2 is not finalized).

Implements the interface in ``interface.py`` with an equal-weighted mean of the
valid company-level values available at each observation date. It is a
placeholder: replace ``ProvisionalEqualWeightAggregator`` with the Section 2
methodology by supplying any object with the same ``aggregate`` signature;
the cross-subsector formulas do not change.

Rules
-----
* A company contributes only with status ``ok`` (eligible, not stale, value
  present). Missing observations are excluded from the mean and reported;
  they are never set to zero and never given a silent zero weight: the
  coverage fraction is computed on the full metadata universe.
* The aggregate is missing (and flagged ``insufficient_coverage``) when fewer
  than the configured minimum number / fraction of companies contribute.
* Availability = latest availability date of the contributing observations.
* Changes in the contributing set relative to the previous observation date
  are flagged ``constituent_set_changed``; observations whose exact
  (company, fiscal period) constituent set was used before are marked
  ``is_repeat_observation`` (excluded from rolling statistics).
* Company-level data-quality flags of contributors are carried as
  ``constituent_flag:<code>``.
No weights are optimized and no composite scores are produced.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from signal_engineering.common import FLAG_SEP
from signal_engineering.cross_subsector import config
from signal_engineering.cross_subsector.interface import SERIES_COLUMNS
from signal_engineering.cross_subsector.timeline import STATUS_OK, STATUS_STALE


class SubsectorAggregator(Protocol):
    method: str
    provisional: bool

    def aggregate(self, snapshots: pd.DataFrame, subsector: str, metric: str, form: str,
                  universe: list[str]) -> pd.DataFrame:
        """Return SERIES_COLUMNS rows for one (subsector, metric, form) over the timeline."""
        ...


def coverage_rule(subsector: str) -> tuple[int, float]:
    return config.MIN_COVERAGE_OVERRIDES.get(subsector, (config.MIN_CONSTITUENTS, config.MIN_COVERAGE_FRACTION))


def _join(codes) -> str:
    return FLAG_SEP.join(c for c in codes if c)


class ProvisionalEqualWeightAggregator:
    method = config.AGGREGATION_METHOD
    provisional = True

    def aggregate(self, snapshots: pd.DataFrame, subsector: str, metric: str, form: str,
                  universe: list[str]) -> pd.DataFrame:
        min_n, min_frac = coverage_rule(subsector)
        n_univ = len(universe)
        s = snapshots[snapshots["ric"].isin(universe)]
        rows = []
        prev_set: frozenset | None = None
        seen_signatures: set[frozenset] = set()
        prev_periods: dict[str, pd.Timestamp] = {}
        for obs, g in s.groupby("obs_date", sort=True):
            ok = g[g["status"] == STATUS_OK]
            n = len(ok)
            frac = n / n_univ if n_univ else 0.0
            sufficient = (n >= min_n) and (frac >= min_frac)
            rics = frozenset(ok["ric"])
            signature = frozenset(zip(ok["ric"], ok["fiscal_period_end"]))
            new_info = int(sum(prev_periods.get(r) != p for r, p in zip(ok["ric"], ok["fiscal_period_end"])))
            flags = ["provisional_aggregation"]
            n_stale = int((g["status"] == STATUS_STALE).sum())
            if not sufficient:
                flags.append("insufficient_coverage")
                n2 = n + n_stale
                if n_stale and n2 >= min_n and (n2 / n_univ if n_univ else 0) >= min_frac:
                    flags.append("insufficient_coverage_due_to_stale")
            n_stale_in = int((ok["stale"]).sum())
            if n_stale_in:
                flags.append(f"stale_constituent_included:{n_stale_in}")
            changed = prev_set is not None and rics != prev_set
            if changed:
                flags.append("constituent_set_changed")
            n_missing = int(((g["status"] != STATUS_OK) & (g["status"] != STATUS_STALE)).sum())
            if n_stale:
                flags.append(f"stale_constituent_excluded:{n_stale}")
            if n_missing:
                flags.append(f"missing_constituent:{n_missing}")
            n_rep = int(ok["repeated_snapshot"].sum())
            if n_rep:
                flags.append(f"repeated_constituent_snapshot:{n_rep}")
            spread = (ok["fiscal_period_end"].max() - ok["fiscal_period_end"].min()).days if n else np.nan
            if n and spread > config.REPORTING_PERIOD_SPREAD_FLAG_DAYS:
                flags.append("mixed_reporting_periods")
            codes = sorted({c for f in ok["company_signal_flags"] for c in (f.split(FLAG_SEP) if f else [])})
            flags += [f"constituent_flag:{c}" for c in codes]
            is_repeat = bool(n) and signature in seen_signatures
            if n:
                seen_signatures.add(signature)
            value = float(ok["value"].mean()) if (sufficient and n) else np.nan
            rows.append({
                "obs_date": obs, "subsector": subsector, "metric": metric, "form": form, "value": value,
                "available_date": ok["available_date"].max() if not np.isnan(value) else pd.NaT,
                "is_repeat_observation": is_repeat, "flags": _join(flags),
                "n_constituents": n, "n_universe": n_univ, "coverage_fraction": frac,
                "coverage_sufficient": sufficient,
                "constituents": ";".join(f"{r}@{p:%Y-%m-%d}" for r, p in
                                         sorted(zip(ok["ric"], ok["fiscal_period_end"]))),
                "constituent_set_changed": changed, "new_information_count": new_info,
                "max_info_age_days": ok["info_age_days"].max() if n else np.nan,
                "mean_info_age_days": ok["info_age_days"].mean() if n else np.nan,
                "max_period_age_days": ok["period_age_days"].max() if n else np.nan,
                "reporting_period_spread_days": spread,
                "aggregation_method": self.method, "aggregation_provisional": self.provisional,
            })
            prev_set = rics
            prev_periods.update(dict(zip(ok["ric"], ok["fiscal_period_end"])))
        return pd.DataFrame(rows, columns=SERIES_COLUMNS)


def aggregate_all(aggregator: SubsectorAggregator, snapshots: pd.DataFrame, companies: pd.DataFrame,
                  needed: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Aggregate every needed (subsector, metric, form) from company-level signal snapshots."""
    frames = []
    for sub, metric, form in needed:
        sig = config.METRICS[metric][form]
        universe = sorted(companies.loc[companies["subsector"] == sub, "ric"])
        snap = snapshots[snapshots["signal"] == sig]
        frames.append(aggregator.aggregate(snap, sub, metric, form, universe))
    return pd.concat(frames, ignore_index=True)
