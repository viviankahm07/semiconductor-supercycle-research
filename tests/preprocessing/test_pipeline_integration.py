"""Integration tests on the real raw data (skipped when raw data is absent).

Runs the whole pipeline in dry-run mode (nothing written) and checks the
integrity guarantees end to end.
"""
from __future__ import annotations

import pandas as pd
import pytest

from preprocessing import config, estimates, fundamentals, fx, market, metadata, panels
from preprocessing.common import RunContext, hash_tree

pytestmark = pytest.mark.skipif(not config.RAW_FILES["fundamentals"].exists(), reason="raw data not available")


@pytest.fixture(scope="module")
def built():
    ctx = RunContext(dry_run=True)
    before = hash_tree(config.RAW_DIR)
    mk = market.clean_market(ctx)
    cal = market.trading_calendars(mk)
    pe = market.clean_historical_pe(ctx, mk)
    fxd = fx.clean_fx(ctx)
    ib = estimates.clean_ibes_actuals(ctx, cal)
    ex = estimates.clean_expectations(ctx, estimates.actual_report_dates(ib))
    fye = estimates.fiscal_year_end_months(ex)
    fu, cp = fundamentals.clean_fundamentals(ctx, cal, fye)
    co = metadata.build_companies(ctx, mk, fu, ex, ib, fye, cp, pe)
    last = mk["date"].max() - pd.offsets.MonthEnd(1)
    monthly = panels.build_monthly_panel(ctx, co, mk, fxd, pe, fu, ex, pd.DataFrame(), last)
    quarterly = panels.build_quarterly_panel(ctx, fu, ib, fxd, co)
    daily = panels.build_daily_panel(ctx, mk, fxd, co)
    after = hash_tree(config.RAW_DIR)
    return dict(ctx=ctx, mk=mk, pe=pe, ex=ex, ib=ib, fu=fu, co=co, monthly=monthly, quarterly=quarterly,
                daily=daily, before=before, after=after)


def test_no_critical_issues(built):
    assert built["ctx"].criticals() == []


def test_raw_data_unchanged(built):
    assert built["before"].equals(built["after"])


def test_universe_and_subsectors(built):
    co = built["co"]
    assert sorted(co["ric"]) == sorted(config.UNIVERSE)
    assert (co["subsector"] == co["ric"].map(config.RIC_TO_SUBSECTOR)).all()
    assert co.set_index("ric").loc["ASML.O", "reporting_currency"] == "EUR"
    assert co.set_index("ric").loc["ASML.O", "trading_currency"] == "USD"


def test_cleaning_preserves_rows(built):
    assert len(built["fu"]) == len(pd.read_csv(config.RAW_FILES["fundamentals"]))
    assert len(built["ex"]) == len(pd.read_csv(config.RAW_FILES["expectations"]))
    raw_mk = pd.read_csv(config.RAW_FILES["market"])
    pe_only = raw_mk[["close_price_local", "total_return_pct", "market_cap_usd"]].isna().all(axis=1)
    assert len(built["mk"]) == len(raw_mk) - int(pe_only.sum())


def test_pe_missing_not_zero_filled(built):
    pe = built["pe"]
    assert (pe["historical_pe"] > 0).all()
    m = built["monthly"]
    assert not (m["historical_pe"] == 0).any()


def test_monthly_panel_point_in_time(built):
    m = built["monthly"]
    assert not m.duplicated(["ric", "month_end"]).any()
    for col in ["market_date", "pe_available_date", "is_available_date", "bscf_available_date",
                "expectations_as_of_date"]:
        s = m[col].notna()
        assert (m.loc[s, col] <= m.loc[s, "month_end"]).all(), col
    s = m["is_fiscal_period_end"].notna()
    assert (m.loc[s, "is_fiscal_period_end"] < m.loc[s, "is_available_date"]).all()
    first = built["co"].set_index("ric")["first_price_date"]
    assert (m["month_end"] >= m["ric"].map(first)).all()


def test_fundamentals_without_availability_excluded(built):
    fu, m = built["fu"], built["monthly"]
    bad = fu.loc[~fu["pit_eligible"], ["ric", "fiscal_period_end"]]
    used = m[["ric", "is_fiscal_period_end"]].rename(columns={"is_fiscal_period_end": "fiscal_period_end"})
    assert bad.merge(used, on=["ric", "fiscal_period_end"]).empty


def test_capex_is_ytd_for_all_companies(built):
    fu = built["fu"]
    assert set(fu["capex_reported_basis"]) == {"fiscal_ytd_cumulative"}
    msft = fu[(fu["ric"] == "MSFT.O") & (fu["fiscal_period_end"] == pd.Timestamp("2025-06-30"))]
    assert msft["capex_period_usd"].iloc[0] == pytest.approx(64.551e9 - 47.472e9)


def test_quarterly_panel_one_row_per_period(built):
    q = built["quarterly"]
    assert len(q) == len(built["fu"]) and not q.duplicated(["ric", "fiscal_period_end"]).any()


def test_daily_usd_returns_consistent(built):
    d = built["daily"]
    usd = d[(d["trading_currency"] == "USD") & d["total_return_decimal"].notna()]
    assert (usd["total_return_usd_decimal"] - usd["total_return_decimal"]).abs().max() < 1e-12
    krw = d[(d["trading_currency"] == "KRW") & d["close_price_usd"].notna()]
    assert ((krw["close_price_usd"] < krw["close_price_local"]) | (krw["close_price_local"] == 0)).all()
