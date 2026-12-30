"""Within-subsector aggregation (Section 2): synthetic-data tests of monetary aggregates,
matched-constituent growth, aggregate ratios, equal-weighted monthly aggregation, missing
data, coverage, membership changes, fiscal alignment, point-in-time availability, combined
manufacturing CAPEX and consistency of the written Section 2 / Section 3 datasets."""
import numpy as np
import pandas as pd
import pytest

from signal_engineering.common import Issues
from signal_engineering.within_subsector import catalog, config, monthly, quarterly, records

T = pd.Timestamp
TL = pd.date_range("2019-03-31", "2020-12-31", freq="QE-DEC")


def _fund(spec, start="2017-03-31", end="2020-09-30", fy_shift_months=None):
    """spec: ric -> dict(subsector, revenue (callable of fiscal end), cogs_ratio, inventory, capex, ppe,
    av_days, missing (set of (column, fiscal_end)), months)."""
    rows = []
    for ric, s in spec.items():
        shift = (fy_shift_months or {}).get(ric, 0)
        ends = pd.date_range(T(start) + pd.offsets.MonthEnd(shift), T(end) + pd.offsets.MonthEnd(shift), freq="3ME")
        for i, fpe in enumerate(ends):
            r = {"ric": ric, "company": ric, "subsector": s["subsector"], "fiscal_period_end": fpe,
                 "fiscal_year": 2000 + i // 4, "fiscal_quarter": i % 4 + 1,
                 "is_available_date": fpe + pd.Timedelta(days=s.get("av_days", 25)),
                 "bs_cf_available_date": fpe + pd.Timedelta(days=s.get("av_days", 25) + 5), "pit_eligible": True,
                 "capex_reporting_cadence": "semiannual" if s.get("months", 3) == 6 else "quarterly",
                 "capex_period_negative_flag": False, "capex_period_months": float(s.get("months", 3)),
                 "capex_derivation": "reported"}
            rev = s["revenue"](fpe)
            r["revenue_usd"] = rev
            r["cogs_usd"] = rev * s.get("cogs_ratio", 0.6)
            r["inventory_usd"] = s.get("inventory", lambda d: 50.0)(fpe)
            r["capex_period_usd"] = s.get("capex", lambda d: 10.0)(fpe)
            r["ppe_net_usd"] = s.get("ppe", lambda d: 200.0)(fpe)
            for col, d in s.get("missing", set()):
                if fpe == T(d):
                    r[col] = np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def _companies(spec):
    return pd.DataFrame({"ric": list(spec), "subsector": [s["subsector"] for s in spec.values()],
                         "fundamentals_currency": "USD"})


def _run(spec, name, group="foundries", members=None, **kw):
    fund = _fund(spec, **kw)
    rec = records.build_records(fund, Issues())
    comp = _companies(spec)
    snap = quarterly.snapshots(rec, catalog.SPECS[name], TL, comp, records.observable_entry(rec),
                               records.structurally_unavailable(rec))
    uni = sorted(comp.loc[comp["subsector"] == group, "ric"]) if members is None else \
        sorted(r for m in members.values() for r in m)
    out = quarterly.aggregate(snap, catalog.SPECS[name], group, uni, member_groups=members)
    return out.set_index("obs_date"), snap


def _yearly(level, growth):
    return lambda d: level * (1 + growth) ** (d.year - 2017)


BIG_SMALL = {"BIG": {"subsector": "foundries", "revenue": _yearly(1000.0, 0.10)},
             "MID": {"subsector": "foundries", "revenue": _yearly(100.0, 0.50)},
             "SML": {"subsector": "foundries", "revenue": _yearly(10.0, -0.20)}}


# --------------------------------------------------------------------------- #
# Monetary values, matched growth, ratios
# --------------------------------------------------------------------------- #
def test_monetary_sum_and_matched_growth_is_not_mean_of_growth_rates():
    out, _ = _run(BIG_SMALL, "revenue_usd")
    # obs 2019-06-30: every company's newest available quarter is fiscal 2019-03-31 (available +25d)
    assert out.loc[T("2019-06-30"), "value"] == pytest.approx(1000 * 1.1 ** 2 + 100 * 1.5 ** 2 + 10 * 0.8 ** 2)
    g, _ = _run(BIG_SMALL, "revenue_growth_yoy")
    s0 = 1000 * 1.1 ** 2 + 100 * 1.5 ** 2 + 10 * 0.8 ** 2
    s4 = 1000 * 1.1 + 100 * 1.5 + 10 * 0.8
    assert g.loc[T("2019-06-30"), "value"] == pytest.approx(s0 / s4 - 1)
    assert g.loc[T("2019-06-30"), "value"] != pytest.approx(np.mean([0.10, 0.50, -0.20]))   # not equal-weighted
    assert g.loc[T("2019-06-30"), "cw_median"] == pytest.approx(0.10)                     # supplementary median
    assert g.loc[T("2019-06-30"), "cw_breadth_positive"] == pytest.approx(2 / 3)
    assert g.loc[T("2019-06-30"), "dominant_constituent"] == "BIG"
    assert g.loc[T("2019-06-30"), "dominance_share"] == pytest.approx(1000 * 1.21 / s0)


def test_acceleration_uses_one_common_constituent_set():
    a, _ = _run(BIG_SMALL, "revenue_accel_yoy")
    g, _ = _run(BIG_SMALL, "revenue_growth_yoy")
    # Within a year the YoY growth is constant, so acceleration between quarters of the same year is 0;
    # at the first quarter of a new year it is g(new) - g(old) of the same companies.
    assert a.loc[T("2019-09-30"), "value"] == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite(a.loc[T("2019-06-30"), "value"])
    assert a.loc[T("2019-06-30"), "n_valid"] == g.loc[T("2019-06-30"), "n_valid"] == 3


def test_aggregate_ratios_use_aggregate_numerator_and_denominator():
    spec = {"A": {"subsector": "foundries", "revenue": lambda d: 1000.0, "cogs_ratio": 0.4},
            "B": {"subsector": "foundries", "revenue": lambda d: 100.0, "cogs_ratio": 0.9},
            "C": {"subsector": "foundries", "revenue": lambda d: 100.0, "cogs_ratio": 0.9}}
    gm, _ = _run(spec, "gross_margin")
    # (600 + 10 + 10) / 1200, a revenue-weighted margin, not mean(0.6, 0.1, 0.1)
    assert gm.loc[T("2019-06-30"), "value"] == pytest.approx(620 / 1200)
    dio, _ = _run(spec, "dio_days")
    v = dio.loc[T("2019-06-30")]
    days = (T("2019-03-31") - T("2018-12-31")).days
    assert v["value"] == pytest.approx(150 / (400 / days + 90 / days + 90 / days))
    chg, _ = _run(spec, "dio_change_yoy")
    assert chg.loc[T("2019-06-30"), "value"] == pytest.approx(
        150 / (580 / days) - 150 / (580 / (T("2018-03-31") - T("2017-12-31")).days))


# --------------------------------------------------------------------------- #
# Missing data, coverage, membership changes
# --------------------------------------------------------------------------- #
def test_missing_value_is_excluded_from_both_periods_never_zero_filled():
    spec = dict(BIG_SMALL)
    spec["MID"] = dict(BIG_SMALL["MID"], missing={("revenue_usd", "2018-03-31")})   # base period missing
    g, snap = _run(spec, "revenue_growth_yoy")
    v = g.loc[T("2019-06-30")]
    assert v["n_valid"] == 2 and "MID" not in v["constituents"]
    s0, s4 = 1000 * 1.21 + 10 * 0.64, 1000 * 1.1 + 10 * 0.8
    assert v["value"] == pytest.approx(s0 / s4 - 1)                               # MID absent from t AND t-4
    st = snap[(snap["ric"] == "MID") & (snap["obs_date"] == T("2019-06-30"))]["status"].iat[0]
    assert st == "missing_component"


def test_minimum_coverage_two_thirds_of_eligible():
    spec = {f"C{i}": {"subsector": "chip_design", "revenue": _yearly(100.0, 0.1)} for i in range(4)}
    spec["C2"]["missing"] = {("revenue_usd", "2019-03-31")}
    spec["C3"]["missing"] = {("revenue_usd", "2019-03-31")}
    g, _ = _run(spec, "revenue_growth_yoy", group="chip_design")
    v = g.loc[T("2019-06-30")]
    assert v["n_valid"] == 2 and v["n_eligible"] == 4
    assert np.isnan(v["value"]) and "insufficient_coverage" in v["flags"]           # 2/4 < 2/3
    assert not v["coverage_sufficient"]
    assert g.loc[T("2019-09-30"), "value"] == pytest.approx(0.10)                  # 4/4 again


def test_new_entrant_not_in_denominator_and_creates_no_artificial_growth():
    spec = dict(BIG_SMALL)
    spec["NEW"] = {"subsector": "foundries", "revenue": _yearly(5000.0, 0.0), "av_days": 25}
    fund_kw = {}
    g, snap = _run(spec, "revenue_growth_yoy", **fund_kw)
    lv, _ = _run(spec, "revenue_usd")
    assert g.loc[T("2019-06-30"), "n_eligible"] == 4
    # NEW enters with a flat history: aggregate growth is the matched growth of all four, and the
    # level jump from a newcomer never appears as growth because both t and t-4 include it.
    s0 = 1000 * 1.21 + 100 * 2.25 + 10 * 0.64 + 5000
    s4 = 1000 * 1.1 + 100 * 1.5 + 10 * 0.8 + 5000
    assert g.loc[T("2019-06-30"), "value"] == pytest.approx(s0 / s4 - 1)

    # Late observable entry: a company whose first report is available only in 2020 is not eligible before.
    late = _fund(spec)
    late.loc[late["ric"] == "NEW", ["is_available_date", "bs_cf_available_date"]] = T("2020-02-01")
    rec = records.build_records(late, Issues())
    comp = _companies(spec)
    sp = catalog.SPECS["revenue_growth_yoy"]
    sn = quarterly.snapshots(rec, sp, TL, comp, records.observable_entry(rec), records.structurally_unavailable(rec))
    out = quarterly.aggregate(sn, sp, "foundries", sorted(spec)).set_index("obs_date")
    assert out.loc[T("2019-12-31"), "n_eligible"] == 3 and out.loc[T("2019-12-31"), "n_not_yet_observable"] == 1
    assert out.loc[T("2020-03-31"), "n_eligible"] == 4
    assert out.loc[T("2020-03-31"), "constituent_set_changed"]


def test_structurally_unavailable_metric_not_eligible():
    spec = dict(BIG_SMALL)
    spec["SEMI"] = {"subsector": "foundries", "revenue": _yearly(50.0, 0.0), "months": 6}
    g, _ = _run(spec, "capex_growth_yoy")
    assert g.loc[T("2019-06-30"), "n_eligible"] == 3                               # semiannual filer excluded


# --------------------------------------------------------------------------- #
# Fiscal alignment and point-in-time availability
# --------------------------------------------------------------------------- #
def test_fiscal_calendars_are_not_matched_by_fiscal_id_and_availability_is_respected():
    spec = {"A": {"subsector": "foundries", "revenue": _yearly(100.0, 0.10), "av_days": 25},
            "B": {"subsector": "foundries", "revenue": _yearly(100.0, 0.30), "av_days": 100},
            "C": {"subsector": "foundries", "revenue": _yearly(100.0, 0.20), "av_days": 25}}
    g, snap = _run(spec, "revenue_growth_yoy", fy_shift_months={"C": 1})
    s = snap[snap["obs_date"] == T("2019-06-30")].set_index("ric")
    assert s.loc["A", "fiscal_period_end"] == T("2019-03-31")
    assert s.loc["B", "fiscal_period_end"] == T("2018-12-31")      # fiscal 2019-03-31 is available only on 2019-07-09
    assert s.loc["C", "fiscal_period_end"] == T("2019-04-30")      # its own fiscal calendar
    assert (snap["available_date"].dropna() <= snap.loc[snap["available_date"].notna(), "obs_date"]).all()
    v = g.loc[T("2019-06-30")]
    assert v["available_date"] <= T("2019-06-30")
    spread = (T("2019-04-30") - T("2018-12-31")).days
    assert v["reporting_period_spread_days"] == spread
    assert ("mixed_reporting_periods" in v["flags"]) == (spread > config.REPORTING_PERIOD_SPREAD_FLAG_DAYS)
    # growth is matched within each company's own fiscal lag (t vs t-4), never across calendars
    s0 = 100 * 1.1 ** 2 + 100 * 1.3 + 100 * 1.2 ** 2
    s4 = 100 * 1.1 + 100 * 1.0 + 100 * 1.2
    assert v["value"] == pytest.approx(s0 / s4 - 1)


def test_stale_constituent_excluded():
    spec = {k: dict(v) for k, v in BIG_SMALL.items()}
    spec["SML"]["av_days"] = 25
    fund = _fund(spec, end="2019-03-31")                             # nothing reported after 2019-03-31
    fund = pd.concat([fund, _fund({"BIG": BIG_SMALL["BIG"], "MID": BIG_SMALL["MID"]}, start="2019-06-30",
                                  end="2020-09-30").assign(fiscal_year=lambda d: 2009 + d.index // 4)])
    fund = fund.drop_duplicates(["ric", "fiscal_period_end"]).sort_values(["ric", "fiscal_period_end"])
    fund["fiscal_year"] = fund.groupby("ric").cumcount() // 4 + 2000
    fund["fiscal_quarter"] = fund.groupby("ric").cumcount() % 4 + 1
    rec = records.build_records(fund, Issues())
    sp = catalog.SPECS["revenue_growth_yoy"]
    sn = quarterly.snapshots(rec, sp, TL, _companies(spec), records.observable_entry(rec),
                             records.structurally_unavailable(rec))
    st = sn[(sn["ric"] == "SML")].set_index("obs_date")["status"]
    assert st[T("2019-06-30")] == "ok"                                 # 66 days
    assert st[T("2019-09-30")] == "stale_excluded"                     # 158 days > 135
    assert st[T("2019-12-31")] == "no_observation_within_max_age"      # > 200 days: never carried


# --------------------------------------------------------------------------- #
# Combined manufacturing CAPEX
# --------------------------------------------------------------------------- #
def test_combined_capex_matched_sum_per_member_coverage_no_double_count():
    subs = {"foundries": ["F1", "F2", "F3"], "memory": ["M1", "M2", "M3"], "packaging_testing": ["P1", "P2", "P3"]}
    bases = dict(zip(sum(subs.values(), []), [100, 10, 1, 50, 5, 3, 20, 2, 4]))
    spec = {r: {"subsector": s, "revenue": lambda d: 100.0,
                "capex": (lambda b: lambda d: b * (1.1 if d.year >= 2019 else 1.0))(bases[r])}
            for s, rs in subs.items() for r in rs}
    spec["F2"]["missing"] = {("capex_period_usd", "2019-06-30")}
    g, _ = _run(spec, "capex_growth_yoy", group=config.COMBINED, members=subs)
    assert g.loc[T("2019-06-30"), "value"] == pytest.approx(0.10)
    v = g.loc[T("2019-09-30")]                                       # F2 missing at fiscal 2019-06-30
    assert v["n_valid"] == 8 and v["value"] == pytest.approx(0.10)
    sums = dict(kv.split("=") for kv in v["component_sums"].split(";"))
    assert float(sums["capex_t4"]) == pytest.approx(sum(bases.values()) - 10)   # absent from base too
    rics = [c.split("@")[0] for c in v["constituents"].split(";")]
    assert len(rics) == len(set(rics))
    # a member subsector below coverage makes the combined value missing
    for r in ("P1", "P2"):
        spec[r]["missing"] = {("capex_period_usd", "2019-03-31")}
    g2, _ = _run(spec, "capex_growth_yoy", group=config.COMBINED, members=subs)
    assert np.isnan(g2.loc[T("2019-06-30"), "value"])
    assert "insufficient_coverage:packaging_testing" in g2.loc[T("2019-06-30"), "flags"]


# --------------------------------------------------------------------------- #
# Monthly equal-weighted aggregation
# --------------------------------------------------------------------------- #
def _monthly(vals, listed=None):
    months = pd.date_range("2019-01-31", periods=3, freq="ME")
    rows = []
    for i, ric in enumerate(["A", "B", "C"]):
        for j, m in enumerate(months):
            rows.append({"ric": ric, "month_end": m, "is_listed": True if listed is None else listed[i][j],
                         "revenue_revision_fq1": vals[i][j], "expectations_as_of_date": m - pd.Timedelta(days=3),
                         "pe_ratio": [12.0, -5.0, 30.0][i], "pe_available_date": m, "revenue_surprise": 0.02 * (i + 1),
                         "revenue_surprise__available_date": T("2018-12-01") if i == 0 else m - pd.Timedelta(days=5)})
    return pd.DataFrame(rows)


def test_monthly_equal_weight_median_and_freshness():
    m = _monthly([[0.01, 0.02, np.nan], [0.03, np.nan, np.nan], [0.05, 0.04, 0.0]])
    out = monthly.aggregate(m, catalog.monthly_spec("revenue_revision_fq1"), "foundries", ["A", "B", "C"])
    out = out.set_index("month_end")
    assert out.iloc[0]["value"] == pytest.approx(0.03)                           # mean of three
    assert out.iloc[1]["value"] == pytest.approx(0.03) and out.iloc[1]["n_valid"] == 2   # missing excluded, not 0
    assert np.isnan(out.iloc[2]["value"]) and "insufficient_coverage" in out.iloc[2]["flags"]   # 1 of 3
    pe = monthly.aggregate(m, catalog.monthly_spec("pe_ratio"), "foundries", ["A", "B", "C"])
    # median of positive P/E only (B's negative P/E is not meaningful): 2 of 3 valid meets 2/3 coverage
    assert pe["value"].tolist() == pytest.approx([21.0, 21.0, 21.0])
    assert pe["n_valid"].tolist() == [2, 2, 2]
    su = monthly.aggregate(m, catalog.monthly_spec("revenue_surprise"), "foundries", ["A", "B", "C"])
    # A's surprise (available 2018-12-01) is fresh in Jan-Mar 2019 only until 135 days: Jan 61d, Mar 120d -> valid
    assert su["n_valid"].tolist() == [3, 3, 3]


def test_monthly_listing_defines_eligibility():
    m = _monthly([[0.01] * 3, [0.02] * 3, [0.03] * 3], listed=[[True] * 3, [True] * 3, [False, False, True]])
    out = monthly.aggregate(m, catalog.monthly_spec("revenue_revision_fq1"), "foundries", ["A", "B", "C"])
    assert out["n_eligible"].tolist() == [2, 2, 3]
    assert out["value"].iloc[0] == pytest.approx(0.015)


# --------------------------------------------------------------------------- #
# Selection and written datasets (skipped when the outputs have not been generated)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not (config.EXPLORATORY_DOCS / "chip_design.md").exists(),
                    reason="exploratory analysis notes not present (private results)")
def test_selection_keeps_deprioritized_section3_dependencies():
    from signal_engineering.cross_subsector import capacity_investment, demand_transmission, imbalances
    rels = [r for m in (demand_transmission, imbalances, capacity_investment) for r in m.RELATIONSHIPS]
    sel = catalog.select("chip_design", rels, {"revenue_revision_fq1"})
    assert "section3_dependency" in sel.quarterly["dio_change_yoy"]
    assert sel.decisions.get("dio_change_yoy") == "Deprioritize"
    em = catalog.select("end_market_demand", rels, set())
    assert not any(catalog.SPECS[n].family == "inventory_dynamics" for n in em.quarterly)


OUT = config.OUTPUTS["quarterly"]
CS_INPUTS = config.ROOT / "data" / "signals" / "cross_subsector" / "subsector_inputs.csv"


@pytest.mark.skipif(not (OUT.exists() and CS_INPUTS.exists()), reason="signal outputs not generated")
def test_written_cross_subsector_inputs_equal_within_subsector_aggregates():
    from signal_engineering.cross_subsector import config as cs
    w = pd.read_csv(OUT, parse_dates=["obs_date"]).set_index(["obs_date", "subsector", "signal"])["value"]
    s = pd.read_csv(CS_INPUTS, parse_dates=["obs_date"])
    names = [cs.METRICS[m][f] for m, f in zip(s["metric"], s["form"])]
    ref = w.reindex(pd.MultiIndex.from_arrays([s["obs_date"], s["subsector"], names])).to_numpy(dtype=float)
    np.testing.assert_array_equal(s["value"].to_numpy(dtype=float), ref)
    assert not s["aggregation_provisional"].astype(bool).any()
