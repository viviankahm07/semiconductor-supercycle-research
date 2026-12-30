import numpy as np
import pandas as pd
import pytest

from conftest import SUBS, make_universe, monthly_from_daily
from forecasting import returns as R
from forecasting import targets as T

END = pd.Timestamp("2021-12-31")


def build(daily, cm, comp, months=None, data_end=END):
    months = months if months is not None else R.month_ends(pd.Timestamp("2021-01-31"), data_end)
    cr = R.company_returns(daily, cm, comp, months, data_end)
    sr, w = R.subsector_returns(cr)
    bm = R.benchmark_returns(sr)
    return cr, sr, w, bm


def test_monthly_compounding_matches_product_of_daily_returns():
    daily, cm, comp = make_universe(ret=0.002, end="2021-12-31")
    cr, *_ = build(daily, cm, comp)
    r = cr[(cr["ric"] == "CHI0") & (cr["formation_date"] == "2021-03-31")].iloc[0]
    g = daily[(daily["ric"] == "CHI0") & (daily["date"] > r["execution_start"]) & (daily["date"] <= r["execution_end"])]
    assert r["execution_start"] == pd.Timestamp("2021-04-01")      # first session strictly after month-end
    assert r["execution_end"] == pd.Timestamp("2021-05-03")
    assert r["holding_return"] == pytest.approx(np.prod(1 + g["total_return_usd_decimal"]) - 1)
    assert r["holding_return"] == pytest.approx(1.002 ** len(g) - 1)


def test_equal_weighted_subsector_and_benchmark_returns():
    def double(d):
        d["total_return_usd_decimal"] = 0.004
        return d
    daily, cm, comp = make_universe(end="2021-12-31", overrides={"CHI1": double})
    cr, sr, w, bm = build(daily, cm, comp)
    t = pd.Timestamp("2021-05-31")
    c = cr[(cr["subsector"] == "chip_design") & (cr["formation_date"] == t)].set_index("ric")["holding_return"]
    s = sr[(sr["subsector"] == "chip_design") & (sr["formation_date"] == t)].iloc[0]
    assert s["subsector_return"] == pytest.approx(c.mean())
    ww = w[(w["subsector"] == "chip_design") & (w["formation_date"] == t)]
    assert ww["weight"].tolist() == [0.5, 0.5]
    b = bm[bm["formation_date"] == t].iloc[0]
    subs = sr[sr["formation_date"] == t].set_index("subsector").loc[SUBS, "subsector_return"]
    assert b["benchmark_return"] == pytest.approx(subs.mean())
    assert b["return_status"] == "complete"


def test_historical_eligibility_no_retroactive_exclusion():
    daily, _, comp = make_universe(end="2021-12-31")
    cm = monthly_from_daily(daily, comp, listed_from={"MEM1": "2021-06-30"})
    cr, sr, w, _ = build(daily, cm, comp)
    before = w[(w["ric"] == "MEM1") & (w["formation_date"] == "2021-04-30")].iloc[0]
    after = w[(w["ric"] == "MEM1") & (w["formation_date"] == "2021-07-31")].iloc[0]
    assert before["weight"] == 0 and not before["formation_eligible"]
    assert after["weight"] == 0.5 and after["formation_eligible"]
    s = sr[(sr["subsector"] == "memory") & (sr["formation_date"] == "2021-04-30")].iloc[0]
    assert s["n_eligible"] == 1 and s["return_status"] == "complete"


def suspend(start, stop):
    def fn(d):
        m = (d["date"] >= start) & (d["date"] <= stop)
        d.loc[m, ["is_trading_observation", "has_price"]] = False
        d.loc[m, "total_return_usd_decimal"] = np.nan
        return d
    return fn


def test_long_suspension_makes_subsector_and_benchmark_incomplete_without_redistribution():
    daily, cm, comp = make_universe(end="2021-12-31", overrides={"PAC0": suspend("2021-06-01", "2021-06-30")})
    cr, sr, _, bm = build(daily, cm, comp)
    c = cr[(cr["ric"] == "PAC0") & (cr["formation_date"] == "2021-05-31")].iloc[0]
    assert c["return_status"] == "start_suspended_at_execution" and np.isnan(c["holding_return"])
    s = sr[(sr["subsector"] == "packaging_testing") & (sr["formation_date"] == "2021-05-31")].iloc[0]
    assert s["return_status"] == "incomplete_constituent_return" and np.isnan(s["subsector_return"])
    b = bm[bm["formation_date"] == "2021-05-31"].iloc[0]
    assert b["return_status"] != "complete" and np.isnan(b["benchmark_return"])


def test_short_halt_executes_at_resumption_and_is_flagged():
    daily, cm, comp = make_universe(end="2021-12-31", overrides={"FOU0": suspend("2021-06-01", "2021-06-03")})
    cr, *_ = build(daily, cm, comp)
    c = cr[(cr["ric"] == "FOU0") & (cr["formation_date"] == "2021-05-31")].iloc[0]
    assert c["return_status"] == "complete"
    assert c["execution_start"] == pd.Timestamp("2021-06-04")
    assert c["execution_after_short_halt"]


def test_exchange_wide_closure_is_not_a_suspension():
    closed = lambda d: d[~d["date"].between("2021-02-01", "2021-02-12")]  # noqa: E731
    over = {r: closed for r in ("FOU0", "FOU1")}
    daily, cm, comp = make_universe(end="2021-12-31", overrides=over)
    comp.loc[comp["ric"].isin(["FOU0", "FOU1"]), "exchange"] = "TWSE"
    cr, *_ = build(daily, cm, comp)
    c = cr[(cr["ric"] == "FOU0") & (cr["formation_date"] == "2021-01-31")].iloc[0]
    assert c["execution_start"] == pd.Timestamp("2021-02-15")       # 15 days later, but the exchange was shut
    assert c["return_status"] == "complete" and c["execution_via_exchange_closure"]
    # the same gap for a company alone on its exchange is unavailable
    comp.loc[comp["ric"] == "FOU1", "exchange"] = "NASDAQ"
    cr2, *_ = build(daily, cm, comp)
    c2 = cr2[(cr2["ric"] == "FOU0") & (cr2["formation_date"] == "2021-01-31")].iloc[0]
    assert c2["return_status"] == "start_execution_delayed"


def test_forward_three_month_compounding_and_binary_target():
    def better(d):
        d["total_return_usd_decimal"] = 0.003
        return d
    daily, cm, comp = make_universe(end="2021-12-31", overrides={"EQU0": better, "EQU1": better})
    _, sr, _, bm = build(daily, cm, comp)
    origins = R.month_ends(pd.Timestamp("2021-01-31"), END)
    tg = T.build_targets(sr, bm, origins, data_end=END)
    t = pd.Timestamp("2021-03-31")
    r = tg[(tg["subsector"] == "equipment") & (tg["month_end"] == t)].iloc[0]
    s = sr[sr["subsector"] == "equipment"].set_index("formation_date")["subsector_return"]
    b = bm.set_index("formation_date")["benchmark_return"]
    f = [t + pd.offsets.MonthEnd(k) for k in range(3)]
    assert r["forward_subsector_return_3m"] == pytest.approx(np.prod(1 + s.loc[f]) - 1)
    assert r["forward_benchmark_return_3m"] == pytest.approx(np.prod(1 + b.loc[f]) - 1)
    assert r["forward_relative_return_3m"] == pytest.approx(r["forward_subsector_return_3m"] - r["forward_benchmark_return_3m"])
    assert r["outperformance_target"] == 1
    other = tg[(tg["subsector"] == "memory") & (tg["month_end"] == t)].iloc[0]
    assert other["outperformance_target"] == 0
    assert r["forward_return_start_date"] > t
    assert r["label_available_date"] == r["forward_return_end_date"]


def test_incomplete_window_is_unlabelled_not_zero():
    daily, cm, comp = make_universe(end="2021-12-31", overrides={"PAC0": suspend("2021-06-01", "2021-06-30")})
    _, sr, _, bm = build(daily, cm, comp)
    tg = T.build_targets(sr, bm, R.month_ends(pd.Timestamp("2021-01-31"), END), data_end=END)
    # holding periods formed 2021-04 (ends at the suspended June execution) and 2021-05 are unavailable,
    # so origins 2021-02..2021-05 lose their labels
    hit = tg[tg["month_end"].isin(pd.to_datetime(["2021-02-28", "2021-03-31", "2021-04-30", "2021-05-31"]))]
    assert not hit["label_eligible"].any()
    assert hit["outperformance_target"].isna().all()
    assert hit["missing_label_reason"].str.contains("benchmark_incomplete").all()
    assert tg.loc[tg["month_end"] == "2021-01-31", "label_eligible"].all()


def test_missing_calendar_period_is_not_bridged_by_row_shifting():
    daily, cm, comp = make_universe(end="2021-12-31")
    _, sr, _, bm = build(daily, cm, comp)
    gap = pd.Timestamp("2021-05-31")
    sr2 = sr[~((sr["subsector"] == "memory") & (sr["formation_date"] == gap))]
    tg = T.build_targets(sr2, bm, R.month_ends(pd.Timestamp("2021-01-31"), END), data_end=END)
    m = tg[tg["subsector"] == "memory"].set_index("month_end")
    for t in ["2021-03-31", "2021-04-30", "2021-05-31"]:
        assert not m.loc[t, "label_eligible"]
        assert "holding_period_not_constructed:2021-05-31" in m.loc[t, "missing_label_reason"]
    assert m.loc["2021-02-28", "label_eligible"] and m.loc["2021-06-30", "label_eligible"]


def test_labels_crossing_testing_boundary_are_ineligible():
    daily, cm, comp = make_universe(end="2022-03-31")
    end = pd.Timestamp("2022-03-31")
    months = R.month_ends(pd.Timestamp("2021-01-31"), end)
    _, sr, _, bm = build(daily, cm, comp, months=months, data_end=end)
    tg = T.build_targets(sr, bm, months, data_end=end)
    a = tg[tg["research_period"] == "analysis"].set_index(["month_end", "subsector"])
    # 2021-08 origin: window ends at the first close of December -> eligible
    assert a.loc[(pd.Timestamp("2021-08-31"), "memory"), "label_eligible"]
    # 2021-09 origin needs the execution close after 2021-12-31 (a 2022 return) -> not an analysis label
    r = a.loc[(pd.Timestamp("2021-09-30"), "memory")]
    assert not r["label_eligible"] and "label_matures_after_analysis_period_end" in r["missing_label_reason"]
    assert (a.loc[a["label_eligible"], "label_available_date"] <= pd.Timestamp("2021-12-31")).all()
    assert not tg.loc[tg["research_period"] == "testing", "label_eligible"].any()


def test_initialization_origins_carry_no_labels():
    daily, cm, comp = make_universe(start="2014-06-01", end="2015-06-30")
    end = pd.Timestamp("2015-06-30")
    months = R.month_ends(pd.Timestamp("2014-06-30"), end)
    _, sr, _, bm = build(daily, cm, comp, months=months, data_end=end)
    tg = T.build_targets(sr, bm, months, data_end=end)
    init = tg[tg["research_period"] == "initialization"]
    assert len(init) and not init["label_eligible"].any()
    assert init["missing_label_reason"].str.startswith("origin_in_initialization_period").all()
