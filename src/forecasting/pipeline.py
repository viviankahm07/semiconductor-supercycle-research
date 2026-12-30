"""Pure construction step: inputs (already cut at the data end) -> all tables.

Kept free of file I/O so the tests can run it on synthetic or perturbed inputs.
"""
from __future__ import annotations

import logging

import pandas as pd

from forecasting import config as cfg
from forecasting import dataset as D
from forecasting import features as F
from forecasting import returns as R
from forecasting import targets as T

log = logging.getLogger("forecasting")


def origins_for(periods: list[str], data_end: pd.Timestamp) -> pd.DatetimeIndex:
    out = []
    for p in periods:
        lo, hi = cfg.PERIODS[p]
        out.append(R.month_ends(lo, min(hi, data_end)))
    return pd.DatetimeIndex(sorted(set().union(*out))) if out else pd.DatetimeIndex([])


def build(data: dict, issues, dataset_periods: list[str] | None = None,
          label_periods: list[str] | None = None) -> dict:
    """``dataset_periods`` / ``label_periods`` default to the configured (analysis-only)
    values; only the approved out-of-sample runner passes the testing period."""
    dataset_periods = list(cfg.DATASET_ORIGIN_PERIODS if dataset_periods is None else dataset_periods)
    label_periods = list(cfg.LABEL_ORIGIN_PERIODS if label_periods is None else label_periods)
    data_end = pd.Timestamp(data["_data_end"])
    first = min(lo for lo, _ in cfg.PERIODS.values())
    months = R.month_ends(first, data_end)                       # every formation month we can construct
    origins = origins_for(dataset_periods, data_end)  # feature / dataset origins
    target_origins = months                                      # labels shown for all (ineligible outside label periods)

    F.validate_registry(cfg.REGISTRY, data["panel"], data["company_monthly"], issues)
    if issues.criticals():
        return {"origins": origins}

    log.info("returns ...")
    cr = R.company_returns(data["daily"], data["company_monthly"], data["companies"], months, data_end)
    sr, weights = R.subsector_returns(cr)
    bm = R.benchmark_returns(sr)
    log.info("targets ...")
    tg = T.build_targets(sr, bm, target_origins, label_periods=label_periods, data_end=data_end)

    log.info("features ...")
    maps = F.mapping_rows()
    pf = F.panel_features(data["panel"], maps, origins, data["agg_diagnostics"], data["cross_signals"])
    ctl, ctl_audit = F.traditional_controls(data["company_monthly"], data["companies"], origins)
    long = pd.concat([pf, ctl[pf.columns.tolist() + [c for c in ctl.columns if c not in pf.columns]]],
                     ignore_index=True)
    long = long.sort_values(["subsector", "month_end", "feature"]).reset_index(drop=True)
    prov = F.provenance(long, maps, data["agg_diagnostics"], data["std_monthly"], data["cross_signals"])
    wide = F.wide(long)

    log.info("datasets ...")
    tg_o = tg[tg["month_end"].isin(origins)]
    master = D.master(tg_o, wide)
    sets = D.all_datasets(master)
    return {"months": months, "origins": origins, "company_returns": cr, "subsector_returns": sr,
            "weights": weights, "benchmark": bm, "targets": tg, "maps": maps, "features_long": long,
            "controls_audit": ctl_audit, "provenance": prov, "features_wide": wide, "master": master,
            "datasets": sets, "data_end": data_end}
