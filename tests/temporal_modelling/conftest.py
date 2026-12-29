import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

logging.getLogger("temporal").setLevel(logging.ERROR)


def qends(start: str, n: int) -> list[pd.Timestamp]:
    return list(pd.date_range(start, periods=n, freq="QE-DEC"))


def mends(start: str, n: int) -> list[pd.Timestamp]:
    return list(pd.date_range(start, periods=n, freq="ME"))


def obs(dates, values, info_lag_days: int = 20, is_new=None, comps=None) -> pd.DataFrame:
    """Synthetic observation frame (one contributor per row unless noted)."""
    dates = pd.to_datetime(pd.Series(dates))
    info = dates - pd.Timedelta(days=info_lag_days)
    df = pd.DataFrame({"date": dates, "value": np.asarray(values, float), "info_date": info,
                       "is_new": True if is_new is None else is_new, "new_info": 1, "n_contrib": 1,
                       "contributors": [f"X@{d.date()}" for d in dates],
                       "contrib_info": [(i,) for i in info]})
    if comps is not None:
        df["comp_a"], df["comp_b"] = comps
        df["first_term_name"], df["second_term_name"] = "src_sub.a", "tgt_sub.b"
    return df


def rel(alignment="QQ", lags=(0, 1, 2, 4), prior=1, expected="positive", ext=(), rid="TR-T01", **kw) -> dict:
    units = {"QQ": "quarters", "MQ": "quarters", "MM": "months", "QM": "months"}[alignment]
    r = {"id": rid, "category": "within_subsector", "priority": "core", "frequency_alignment": alignment,
         "candidate_lags": list(lags), "extended_capacity_lags": list(ext), "economic_prior_lag": prior,
         "lag_units": units, "expected_direction": expected, "source_variant": "standardized_subsector_aggregate",
         "target_variant": "standardized_subsector_aggregate", "source_subsector": "src_sub",
         "target_subsector": "tgt_sub", "source_signal": "x", "target_signal": "y",
         "mechanical_dependence": {"level": "none", "description": ""}, "controls": ["target_own_lag"],
         "source": {"level": "within_subsector", "subsector": "src_sub", "signal": "x"},
         "target": {"level": "within_subsector", "subsector": "tgt_sub", "signal": "y"}}
    r.update(kw)
    return r


@pytest.fixture
def ar_series():
    """Smooth AR(1) series with a known two-quarter lead of X over Y."""
    rng = np.random.default_rng(7)
    n = 34
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.5 * x[i - 1] + rng.normal()
    y = np.full(n, np.nan)
    y[2:] = 0.9 * x[:-2] + 0.3 * rng.normal(size=n - 2)
    d = qends("2014-03-31", n)                     # 2014Q1 .. 2022Q2
    return obs(d, x), obs(d[2:], y[2:])
