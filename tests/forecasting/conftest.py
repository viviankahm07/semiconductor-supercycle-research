import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

logging.getLogger("forecasting").setLevel(logging.ERROR)
logging.getLogger("signal_engineering").setLevel(logging.ERROR)

SUBS = ["chip_design", "memory", "foundries", "packaging_testing", "equipment"]


def make_universe(start="2021-01-01", end="2022-03-31", per_sub=2, ret=0.001, exchange="NASDAQ",
                  overrides=None):
    """Synthetic daily panel / company monthly / companies for the five subsectors.

    Every company trades every business day with a constant daily return ``ret`` unless
    ``overrides`` (ric -> callable(daily_frame) -> daily_frame) changes it.
    """
    days = pd.bdate_range(start, end)
    comps, daily = [], []
    for s in SUBS:
        for k in range(per_sub):
            ric = f"{s[:3].upper()}{k}"
            comps.append({"ric": ric, "company": ric, "subsector": s, "exchange": exchange, "trading_currency": "USD"})
            d = pd.DataFrame({"ric": ric, "company": ric, "subsector": s, "date": days})
            d["is_trading_observation"] = True
            d["has_price"] = True
            d["total_return_usd_decimal"] = ret
            d["extreme_return_flag"] = False
            daily.append(d)
    daily = pd.concat(daily, ignore_index=True)
    if overrides:
        for ric, fn in overrides.items():
            mask = daily["ric"] == ric
            daily = pd.concat([daily[~mask], fn(daily[mask].copy())], ignore_index=True)
    daily = finalize_daily(daily)
    companies = pd.DataFrame(comps)
    return daily, monthly_from_daily(daily, companies), companies


def finalize_daily(daily):
    daily = daily.sort_values(["ric", "date"]).reset_index(drop=True)
    px = daily["is_trading_observation"] & daily["has_price"]
    prev = daily["date"].where(px).groupby(daily["ric"]).shift(1)
    prev = prev.groupby(daily["ric"]).ffill()
    daily["prev_price_date"] = prev
    daily["days_since_prev_price"] = (daily["date"] - prev).dt.days
    return daily


def monthly_from_daily(daily, companies, listed_from=None):
    listed_from = listed_from or {}
    months = pd.date_range(daily["date"].min(), daily["date"].max(), freq="ME")
    rows = []
    px = daily[daily["is_trading_observation"] & daily["has_price"]]
    for r in companies.itertuples():
        g = px[px["ric"] == r.ric]
        for m in months:
            last = g.loc[g["date"] <= m, "date"].max()
            listed = m >= pd.Timestamp(listed_from.get(r.ric, "1900-01-01")) and pd.notna(last)
            rows.append({"ric": r.ric, "company": r.ric, "subsector": r.subsector, "month_end": m,
                         "is_listed": bool(listed),
                         "eligible_for_market_analysis": bool(listed and (m - last).days <= 10),
                         "market_date": last if listed else pd.NaT})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def real_run():
    """One build on the real (cut) inputs, shared by the integration tests."""
    from forecasting import config as cfg
    if not all(p.exists() for p in cfg.INPUTS.values()):
        pytest.skip("real inputs not available")
    from signal_engineering.common import Issues
    from forecasting import data_loader as L
    from forecasting import pipeline as P
    data = L.load_inputs()
    issues = Issues()
    res = P.build(data, issues)
    return data, res, issues
