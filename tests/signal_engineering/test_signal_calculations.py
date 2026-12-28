"""Unit tests on synthetic data: one test group per required validation area."""
import numpy as np
import pandas as pd
import pytest
from conftest import calendar_quarters, make_quarterly

from signal_engineering import capacity, expectations, growth, inventory, profitability, uncertainty, valuation
from signal_engineering.common import Issues, assign_period, combine_availability, safe_div
from signal_engineering.quarterly_base import build_qframe


def quarterly_signals(q: pd.DataFrame):
    iss = Issues()
    qf = build_qframe(q, iss)
    growth.add_fundamental_growth(qf, iss)
    inventory.add_inventory_signals(qf, iss)
    profitability.add_profitability_signals(qf, iss)
    capacity.add_capacity_signals(qf, iss)
    valuation.add_ttm_revenue(qf)
    return qf


def sig(qf, name, fy, fq, field=""):
    m = (qf.df["fiscal_year"] == fy) & (qf.df["fiscal_quarter"] == fq)
    return qf.col(name + field)[m].iloc[0]


# --------------------------------------------------------------------------- #
# Growth and acceleration
# --------------------------------------------------------------------------- #
def test_growth_and_acceleration_values():
    rev = [100.0 * 1.1 ** i * 1e7 for i in range(10)]           # +10% every quarter
    rev[9] = rev[8] * 1.3                                         # last quarter +30%
    qf = quarterly_signals(make_quarterly(calendar_quarters(10, revenue_usd=rev)))
    assert sig(qf, "revenue_growth_qoq", 2014, 2) == pytest.approx(0.1)
    assert sig(qf, "revenue_growth_yoy", 2015, 1) == pytest.approx(1.1 ** 4 - 1)
    assert sig(qf, "revenue_accel_qoq", 2015, 1) == pytest.approx(0.0, abs=1e-12)
    assert sig(qf, "revenue_accel_qoq", 2016, 2) == pytest.approx(0.3 - 0.1)
    g_t = rev[9] / rev[5] - 1
    g_t1 = rev[8] / rev[4] - 1
    assert sig(qf, "revenue_accel_yoy", 2016, 2) == pytest.approx(g_t - g_t1)
    assert np.isnan(sig(qf, "revenue_growth_yoy", 2014, 4))      # t-4 not in history
    assert np.isnan(sig(qf, "revenue_accel_yoy", 2015, 1))       # needs t-5


def test_gross_margin_signals():
    rev = [1e9] * 9
    cogs = [5e8, 5e8, 5e8, 5e8, 4e8, 4e8, 4e8, 4e8, 3e8]
    qf = quarterly_signals(make_quarterly(calendar_quarters(9, revenue_usd=rev, cogs_usd=cogs)))
    assert sig(qf, "gross_profit_usd", 2015, 1) == pytest.approx(6e8)
    assert sig(qf, "gross_margin", 2015, 1) == pytest.approx(0.6)
    assert sig(qf, "gross_margin_change_qoq", 2015, 1) == pytest.approx(0.1)
    assert sig(qf, "gross_margin_change_yoy", 2015, 1) == pytest.approx(0.1)
    assert sig(qf, "gross_margin_accel", 2016, 1) == pytest.approx(0.1 - 0.1)  # dGM_yoy: 0.1 -> 0.1 (0.7-0.6)


# --------------------------------------------------------------------------- #
# Fiscal-period alignment
# --------------------------------------------------------------------------- #
def test_lags_use_fiscal_identifiers_not_rows():
    rows = calendar_quarters(9, revenue_usd=[1e9 * (i + 1) for i in range(9)])
    del rows[4]                                                    # 2015Q1 absent
    qf = quarterly_signals(make_quarterly(rows))
    # 2015Q2's previous row is 2014Q4, but t-1 = 2015Q1 is absent -> missing, never compared to 2014Q4
    assert np.isnan(sig(qf, "revenue_growth_qoq", 2015, 2))
    assert "lag_period_absent" in sig(qf, "revenue_growth_qoq", 2015, 2, "__flags")
    # YoY for 2015Q2 uses 2014Q2 (exists) regardless of the gap
    assert sig(qf, "revenue_growth_yoy", 2015, 2) == pytest.approx(6e9 / 2e9 - 1)
    # 2016Q1 YoY: t-4 = 2015Q1 absent
    assert np.isnan(sig(qf, "revenue_growth_yoy", 2016, 1))


def test_52_53_week_fiscal_dates_and_days_in_period():
    rows = [{"fiscal_year": 2015, "fiscal_quarter": q, "fiscal_period_end": d} for q, d in
            zip([1, 2, 3, 4], ["2014-04-27", "2014-07-27", "2014-10-26", "2015-01-25"])]
    qf = quarterly_signals(make_quarterly(rows))
    assert list(qf.df["days_in_period"].iloc[1:]) == [91, 91, 91]


# --------------------------------------------------------------------------- #
# Denominators
# --------------------------------------------------------------------------- #
def test_safe_div_zero_negative_near_zero():
    num = pd.Series([1.0, 1.0, 1.0, 1.0, np.nan])
    den = pd.Series([0.0, -2.0, 0.5, 4.0, 1.0])
    v, f = safe_div(num, den, near_zero=1.0)
    assert np.isnan(v[0]) and f[0] == "zero_denominator"
    assert np.isnan(v[1]) and f[1] == "negative_denominator"
    assert v[2] == 2.0 and f[2] == "near_zero_denominator"     # kept, flagged
    assert v[3] == 0.25 and f[3] == ""
    assert np.isnan(v[4]) and f[4] == ""                         # ordinary missing input
    v, f = safe_div(num, den, abs_denominator=True, require_positive=False)
    assert v[1] == 0.5 and f[1] == ""                            # |E| denominators accept negatives


def test_growth_with_invalid_base_is_missing_and_flagged():
    rev = [1e9, 0.0, 1e9, 1e9, 1e9, 5e5, 1e9]
    qf = quarterly_signals(make_quarterly(calendar_quarters(7, revenue_usd=rev)))
    assert np.isnan(sig(qf, "revenue_growth_qoq", 2014, 3))
    assert "zero_denominator" in sig(qf, "revenue_growth_qoq", 2014, 3, "__flags")
    assert sig(qf, "revenue_growth_qoq", 2015, 3) == pytest.approx(1e9 / 5e5 - 1)
    assert "near_zero_denominator" in sig(qf, "revenue_growth_qoq", 2015, 3, "__flags")


def test_negative_capex_flagged_input_excluded():
    rows = calendar_quarters(6, capex_period_usd=[1e8, 1e8, -5e6, 1e8, 1e8, 1e8],
                             capex_period_negative_flag=[False, False, True, False, False, False])
    qf = quarterly_signals(make_quarterly(rows))
    assert np.isnan(sig(qf, "capex_growth_qoq", 2014, 3))
    assert np.isnan(sig(qf, "capex_growth_qoq", 2014, 4))
    assert "input_capex_period_negative_flagged" in sig(qf, "capex_growth_qoq", 2014, 4, "__flags")


# --------------------------------------------------------------------------- #
# Inventory turnover and DIO
# --------------------------------------------------------------------------- #
def test_inventory_turnover_and_dio():
    inv = [2e8, 3e8, 4e8, 4e8, 5e8, 3e8]
    cogs = [5e8] * 6
    qf = quarterly_signals(make_quarterly(calendar_quarters(6, inventory_usd=inv, cogs_usd=cogs)))
    avg = (3e8 + 2e8) / 2
    days = (pd.Timestamp("2014-06-30") - pd.Timestamp("2014-03-31")).days
    assert sig(qf, "inventory_turnover", 2014, 2) == pytest.approx(5e8 / avg)
    assert sig(qf, "dio_days", 2014, 2) == pytest.approx(avg / 5e8 * days)
    dio = {q: sig(qf, "dio_days", y, q2) for q, (y, q2) in enumerate([(2014, 2), (2014, 3), (2015, 2)])}
    assert sig(qf, "dio_change_qoq", 2014, 3) == pytest.approx(dio[1] - dio[0])
    assert sig(qf, "dio_change_yoy", 2015, 2) == pytest.approx(dio[2] - dio[0])
    assert np.isnan(sig(qf, "dio_days", 2014, 1))                 # needs Inv_{t-1}
    g_inv = 5e8 / 2e8 - 1
    assert sig(qf, "inventory_absorption_gap", 2015, 1) == pytest.approx(0.0 - g_inv)


def test_no_inventory_company_is_missing_not_zero():
    qf = quarterly_signals(make_quarterly(calendar_quarters(6, inventory_usd=np.nan)))
    assert qf.col("inventory_turnover").isna().all() and qf.col("dio_days").isna().all()


# --------------------------------------------------------------------------- #
# CAPEX periodicity
# --------------------------------------------------------------------------- #
def semiannual_rows():
    # TEL-like: FYE March; CAPEX only at fiscal Q2 (H1) and Q4 (H2), 6 months each.
    rows = []
    for i in range(12):
        fy, fq = 2015 + (i // 4), i % 4 + 1
        month = {1: 6, 2: 9, 3: 12, 4: 3}[fq]
        year = fy if fq == 4 else fy - 1
        fpe = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
        reported = fq in (2, 4)
        rows.append({"fiscal_year": fy, "fiscal_quarter": fq, "fiscal_period_end": fpe,
                     "revenue_usd": 1e9 + 1e8 * i,
                     "capex_period_usd": (2e8 + 1e7 * i) if reported else np.nan,
                     "capex_period_months": 6.0 if reported else np.nan,
                     "capex_derivation": ("first_period_of_fiscal_year" if fq == 2 else "ytd_difference") if reported
                     else "missing_reported_value",
                     "capex_reporting_cadence": "semiannual"})
    return rows


def test_semiannual_capex():
    rows = semiannual_rows()
    qf = quarterly_signals(make_quarterly(rows, ric="8035.T"))
    # QoQ and QoQ/YoY acceleration undefined (t-1 never a reported CAPEX period); flagged.
    assert qf.col("capex_growth_qoq").isna().all()
    assert qf.col("capex_accel_yoy").isna().all()
    assert "semiannual_filer_sequential_comparison_undefined" in sig(qf, "capex_growth_qoq", 2016, 2, "__flags")
    # YoY: H1 vs prior H1
    r = {(x["fiscal_year"], x["fiscal_quarter"]): x for x in rows}
    assert sig(qf, "capex_growth_yoy", 2016, 2) == pytest.approx(
        r[(2016, 2)]["capex_period_usd"] / r[(2015, 2)]["capex_period_usd"] - 1)
    # Intensity: 6-month CAPEX over the revenue of the same 6 months (quarters t and t-1).
    expect = r[(2016, 4)]["capex_period_usd"] / (r[(2016, 4)]["revenue_usd"] + r[(2016, 3)]["revenue_usd"])
    assert sig(qf, "capex_intensity", 2016, 4) == pytest.approx(expect)
    assert "semiannual_capex_numerator_6m" in sig(qf, "capex_to_lagged_ppe", 2016, 4, "__flags")


def test_capex_period_length_mismatch_not_compared():
    rows = calendar_quarters(6, capex_period_months=[3.0, 3.0, 3.0, 3.0, 6.0, 3.0])
    qf = quarterly_signals(make_quarterly(rows))
    assert np.isnan(sig(qf, "capex_growth_yoy", 2015, 1))
    assert "capex_period_length_mismatch" in sig(qf, "capex_growth_yoy", 2015, 1, "__flags")


def test_capex_availability_includes_prior_ytd_period():
    rows = calendar_quarters(3)
    rows[0]["bs_cf_available_date"] = pd.Timestamp("2014-12-01")   # prior YTD published very late
    qf = quarterly_signals(make_quarterly(rows))
    assert sig(qf, "capex_growth_qoq", 2014, 2, "__av") == pd.Timestamp("2014-12-01")
    # Standalone CAPEX of 2014Q2 itself depends on the 2014Q1 YTD figure
    assert sig(qf, "capex_intensity", 2014, 2, "__av") == pd.Timestamp("2014-12-01")


# --------------------------------------------------------------------------- #
# Point-in-time availability
# --------------------------------------------------------------------------- #
def test_availability_is_latest_of_all_inputs():
    rows = calendar_quarters(9)
    rows[0]["is_available_date"] = pd.Timestamp("2016-01-15")      # 2014Q1 published late
    qf = quarterly_signals(make_quarterly(rows))
    assert sig(qf, "revenue_growth_yoy", 2015, 1, "__av") == pd.Timestamp("2016-01-15")
    assert sig(qf, "revenue_accel_yoy", 2015, 2, "__av") == pd.Timestamp("2016-01-15")
    # Mixed IS + BS signal takes the later BS date
    q = qf.df
    m = (q["fiscal_year"] == 2014) & (q["fiscal_quarter"] == 3)
    assert sig(qf, "inventory_turnover", 2014, 3, "__av") == q.loc[m, "bs_cf_available_date"].iloc[0]


def test_unknown_availability_propagates():
    rows = calendar_quarters(9)
    rows[4]["pit_eligible"] = False                                 # 2015Q1 has no announcement date
    qf = quarterly_signals(make_quarterly(rows))
    assert pd.isna(sig(qf, "revenue_growth_yoy", 2015, 1, "__av"))
    assert pd.isna(sig(qf, "revenue_growth_qoq", 2015, 2, "__av"))  # uses 2015Q1 as t-1
    assert pd.notna(sig(qf, "revenue_growth_yoy", 2015, 2, "__av"))  # 2015Q2 vs 2014Q2
    a = combine_availability((pd.Series([pd.Timestamp("2020-01-01")]), pd.Series([True])),
                             (pd.Series([pd.NaT]), pd.Series([False])))
    assert a[0] == pd.Timestamp("2020-01-01")                         # absent lag ignored


def test_monthly_alignment_latest_known_state_and_max_age():
    from signal_engineering.alignment import align_quarterly
    rows = calendar_quarters(9, revenue_usd=[1e9 * (1 + 0.1 * i) for i in range(9)])
    rows[5]["is_available_date"] = pd.Timestamp("2016-06-01")       # 2015Q2 published after 2015Q3
    qf = quarterly_signals(make_quarterly(rows))
    grid = pd.DataFrame({"ric": "TEST.O", "month_end": pd.date_range("2015-04-30", "2016-12-31", freq="ME")})
    a = align_quarterly(qf, ["revenue_growth_yoy"], grid)
    a = pd.concat([grid, a], axis=1).set_index("month_end")
    assert (a["revenue_growth_yoy__available_date"].dropna() <= a.index[a["revenue_growth_yoy__available_date"].notna()]).all()
    # 2015Q3 (available 2015-10-30) is current from 2015-10-31; the late 2015Q2 never replaces it
    assert a.loc["2016-06-30", "revenue_growth_yoy__source_period_end"] != pd.Timestamp("2015-06-30")
    assert a.loc["2015-10-31", "revenue_growth_yoy__source_period_end"] == pd.Timestamp("2015-09-30")
    # last period 2016Q1 available 2016-04-30; > 200 days later it is no longer carried
    assert pd.isna(a.loc["2016-12-31", "revenue_growth_yoy"])


# --------------------------------------------------------------------------- #
# Consensus target-period matching
# --------------------------------------------------------------------------- #
def est_rows(spec):
    """spec: list of (as_of, metric, horizon, target, value[, currency])."""
    out = []
    for s in spec:
        as_of, metric, h, tgt, v = s[:5]
        cur = s[5] if len(s) > 5 else "USD"
        out.append({"ric": "TEST.O", "metric": metric, "horizon": h,
                    "horizon_type": "fiscal_year" if h.startswith("FY") else "fiscal_quarter",
                    "as_of_date": pd.Timestamp(as_of), "target_period_end": pd.Timestamp(tgt), "value": v,
                    "currency": cur, "abrupt_scale_change_flag": False, "post_announcement_flag": False,
                    "stddev_unreliable_flag": False})
    return pd.DataFrame(out)


class FlatScale:
    def near_zero(self, ric, date, currency, value, per_share):
        f = pd.Series(False, index=value.index)
        return f, f


def test_revisions_match_same_target_across_horizon_roll():
    e = est_rows([
        ("2024-01-31", "revenue_consensus", "FQ1", "2024-03-31", 100.0),
        ("2024-01-31", "revenue_consensus", "FQ2", "2024-06-30", 110.0),
        ("2024-01-31", "revenue_consensus", "FY1", "2024-12-31", 400.0),
        ("2024-02-29", "revenue_consensus", "FQ1", "2024-03-31", 105.0),
        ("2024-02-29", "revenue_consensus", "FQ2", "2024-06-30", 99.0),
        ("2024-04-30", "revenue_consensus", "FQ1", "2024-06-30", 120.0),    # March snapshot missing
        ("2024-04-30", "revenue_consensus", "FQ2", "2024-09-30", 130.0),
        ("2024-05-31", "revenue_consensus", "FQ1", "2024-06-30", 126.0),    # was FQ1 in April
        ("2024-05-31", "revenue_consensus", "FQ2", "2024-09-30", 130.0),
        ("2024-05-31", "revenue_consensus", "FY1", "2024-06-30", 500.0),    # FY target sharing a quarter end
    ])
    cons = expectations.split_estimates(e)["consensus"]
    r = expectations.consensus_revisions(cons, FlatScale(), Issues()).set_index(["as_of_date", "horizon"])
    assert r.loc[(pd.Timestamp("2024-02-29"), "FQ1"), "revision"] == pytest.approx(0.05)
    assert r.loc[(pd.Timestamp("2024-02-29"), "FQ2"), "revision"] == pytest.approx(-0.1)
    assert np.isnan(r.loc[(pd.Timestamp("2024-04-30"), "FQ1"), "revision"])         # m-1 snapshot missing
    assert "no_previous_month_snapshot" in r.loc[(pd.Timestamp("2024-04-30"), "FQ1"), "flags"]
    assert r.loc[(pd.Timestamp("2024-05-31"), "FQ1"), "revision"] == pytest.approx(0.05)
    assert r.loc[(pd.Timestamp("2024-05-31"), "FQ2"), "revision"] == pytest.approx(0.0)
    # FY1 target 2024-06-30 must not match the April FQ1 estimate for the same date
    assert np.isnan(r.loc[(pd.Timestamp("2024-05-31"), "FY1"), "revision"])


def test_revision_rolled_horizon_uses_previous_fq2():
    e = est_rows([
        ("2024-03-31", "eps_consensus", "FQ1", "2024-03-31", 1.0),
        ("2024-03-31", "eps_consensus", "FQ2", "2024-06-30", -2.0),
        ("2024-04-30", "eps_consensus", "FQ1", "2024-06-30", -1.0),
        ("2024-04-30", "eps_consensus", "FQ2", "2024-09-30", 3.0),
    ])
    cons = expectations.split_estimates(e)["consensus"]
    r = expectations.consensus_revisions(cons, FlatScale(), Issues()).set_index(["as_of_date", "horizon"])
    # -1 vs -2 for the same 2024-06-30 target: (E - E_prev)/|E_prev| = +0.5
    assert r.loc[(pd.Timestamp("2024-04-30"), "FQ1"), "revision"] == pytest.approx(0.5)
    assert "target_absent_in_previous_snapshot" in r.loc[(pd.Timestamp("2024-04-30"), "FQ2"), "flags"]


def test_revision_currency_and_abrupt_flag_excluded():
    e = est_rows([("2024-01-31", "capex_consensus", "FY1", "2024-12-31", 100.0, "EUR"),
                  ("2024-02-29", "capex_consensus", "FY1", "2024-12-31", 101.0, "USD"),
                  ("2024-03-31", "capex_consensus", "FY1", "2024-12-31", 900.0, "USD")])
    e.loc[2, "abrupt_scale_change_flag"] = True
    cons = expectations.split_estimates(e)["consensus"]
    r = expectations.consensus_revisions(cons, FlatScale(), Issues()).set_index("as_of_date")
    assert np.isnan(r.loc["2024-02-29", "revision"]) and "currency_mismatch" in r.loc["2024-02-29", "flags"]
    assert np.isnan(r.loc["2024-03-31", "revision"]) and "abrupt_scale_change_flag" in r.loc["2024-03-31", "flags"]


def test_dispersion_rules():
    e = est_rows([
        ("2024-01-31", "eps_consensus", "FQ1", "2024-03-31", 2.0),
        ("2024-01-31", "eps_stddev", "FQ1", "2024-03-31", 0.2),
        ("2024-01-31", "eps_analyst_count", "FQ1", "2024-03-31", 5.0, None),
        ("2024-02-29", "eps_consensus", "FQ1", "2024-03-31", 2.0),
        ("2024-02-29", "eps_stddev", "FQ1", "2024-03-31", 0.3),
        ("2024-02-29", "eps_analyst_count", "FQ1", "2024-03-31", 1.0, None),
        ("2024-01-31", "revenue_consensus", "FQ1", "2024-03-31", 100.0),
        ("2024-01-31", "revenue_stddev", "FQ1", "2024-03-31", 5.0, None),          # E14: no currency
        ("2024-01-31", "revenue_analyst_count", "FQ1", "2024-03-31", 9.0, None),
    ])
    est = expectations.split_estimates(e)
    d = uncertainty.dispersion(est, FlatScale(), Issues()).set_index(["base", "as_of_date"])
    assert d.loc[("eps", pd.Timestamp("2024-01-31")), "dispersion"] == pytest.approx(0.1)
    assert np.isnan(d.loc[("eps", pd.Timestamp("2024-02-29")), "dispersion"])        # 1 analyst
    assert np.isnan(d.loc[("revenue", pd.Timestamp("2024-01-31")), "dispersion"])    # no stddev currency
    ch = uncertainty.dispersion_change(d.reset_index(), Issues()).set_index(["base", "as_of_date"])
    assert np.isnan(ch.loc[("eps", pd.Timestamp("2024-02-29")), "dispersion_change"])


# --------------------------------------------------------------------------- #
# Historical surprises
# --------------------------------------------------------------------------- #
def actuals(rows):
    return pd.DataFrame([{"ric": "TEST.O", "metric": m, "target_period_end": pd.Timestamp(t), "value": v,
                          "currency": c, "currency_inferred": "USD", "report_date": pd.Timestamp(rd),
                          "available_date": pd.Timestamp(rd) + pd.Timedelta(days=1)} for m, t, v, c, rd in rows])


def test_surprise_uses_latest_strictly_pre_announcement_snapshot():
    e = est_rows([
        ("2024-03-31", "eps_consensus", "FQ1", "2024-03-31", 1.00),
        ("2024-04-30", "eps_consensus", "FQ1", "2024-03-31", 1.10),     # report day itself: excluded
        ("2024-05-31", "eps_consensus", "FQ2", "2024-06-30", 2.00),
        ("2024-06-30", "eps_consensus", "FQ1", "2024-06-30", 2.00),
        ("2024-01-31", "eps_consensus", "FQ1", "2023-12-31", 0.50),     # stale: report 2024-04-15
    ])
    e.loc[1, "post_announcement_flag"] = False
    act = expectations.actual_table(actuals([
        ("eps_actual", "2024-03-31", 1.20, "USD", "2024-04-30"),
        ("eps_actual", "2024-06-30", 1.80, "EUR", "2024-07-25"),        # currency mismatch
        ("eps_actual", "2023-12-31", 0.60, "USD", "2024-04-15"),
        ("eps_actual", "2024-09-30", 1.00, None, "2024-10-25"),         # no consensus, unverified currency
    ]), "eps_actual", Issues())
    cons = expectations.split_estimates(e)["consensus"]
    s = expectations.surprises(cons, act, "eps", FlatScale(), Issues()).set_index("target_period_end")
    q1 = s.loc["2024-03-31"]
    assert q1["as_of_date"] == pd.Timestamp("2024-03-31")              # not the report-day snapshot
    assert q1["surprise"] == pytest.approx((1.20 - 1.00) / 1.00)
    assert np.isnan(s.loc["2024-06-30", "surprise"]) and "currency_mismatch" in s.loc["2024-06-30", "flags"]
    assert np.isnan(s.loc["2023-12-31", "surprise"]) and "pre_announcement_consensus_stale" in s.loc["2023-12-31", "flags"]
    assert np.isnan(s.loc["2024-09-30", "surprise"]) and "no_pre_announcement_consensus" in s.loc["2024-09-30", "flags"]
    assert (s["as_of_date"].dropna() < s.loc[s["as_of_date"].notna(), "report_date"]).all()


def test_expected_growth_requires_available_same_currency_base():
    e = est_rows([("2024-04-30", "revenue_consensus", "FQ1", "2024-06-30", 120.0),
                  ("2024-04-30", "revenue_consensus", "FQ2", "2024-09-30", 150.0),
                  ("2024-04-30", "revenue_consensus", "FY1", "2024-12-31", 500.0)])
    act = expectations.actual_table(actuals([
        ("revenue_actual", "2023-03-31", 90.0, "USD", "2023-04-25"),
        ("revenue_actual", "2023-06-30", 100.0, "USD", "2023-07-25"),
        ("revenue_actual", "2023-09-30", 110.0, "EUR", "2023-10-25"),
        ("revenue_actual", "2023-12-31", 100.0, "USD", "2024-01-25"),
    ]), "revenue_actual", Issues())
    cons = expectations.split_estimates(e)["consensus"]
    q, y = expectations.expected_growth(cons, act, FlatScale(), Issues())
    q = q.set_index("horizon")
    assert q.loc["FQ1", "expected_growth"] == pytest.approx(120 / 100 - 1)
    assert np.isnan(q.loc["FQ2", "expected_growth"]) and "currency_mismatch" in q.loc["FQ2", "flags"]
    assert np.isnan(y["expected_growth"].iloc[0])                     # one base quarter in EUR
    act2 = act.assign(currency="USD")
    q2, y2 = expectations.expected_growth(cons, act2, FlatScale(), Issues())
    assert y2["expected_growth"].iloc[0] == pytest.approx(500 / (90 + 100 + 110 + 100) - 1)


# --------------------------------------------------------------------------- #
# USD total return compounding
# --------------------------------------------------------------------------- #
def momentum_inputs(returns, missing_on=None):
    dates = pd.bdate_range("2023-01-02", "2024-12-31")
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.02, len(dates)) if returns is None else returns, index=dates)
    if missing_on is not None:
        r[pd.Timestamp(missing_on)] = np.nan
    daily = pd.DataFrame({"ric": "TEST.O", "date": dates, "has_price": True, "total_return_usd_decimal": r.values,
                          "trading_gap_flag": False})
    price = 100 * np.cumprod(1 + r.fillna(0).values)
    daily["close_price_usd"] = price
    months = pd.date_range("2023-01-31", "2024-12-31", freq="ME")
    md = [dates[dates <= m].max() for m in months]
    monthly = pd.DataFrame({"ric": "TEST.O", "month_end": months, "market_date": md,
                            "close_price_usd": daily.set_index("date").loc[md, "close_price_usd"].values})
    return monthly, daily, r


def test_total_return_compounding():
    monthly, daily, r = momentum_inputs(None)
    out = growth.market_momentum(monthly, daily, Issues()).set_index("month_end")
    end, start = pd.Timestamp("2024-06-28"), pd.Timestamp("2024-03-29")
    expect = np.prod(1 + r[(r.index > start) & (r.index <= end)]) - 1
    assert out.loc["2024-06-30", "total_return_usd_3m"] == pytest.approx(expect, rel=1e-10)
    s12 = pd.Timestamp("2023-06-30")
    expect12 = np.prod(1 + r[(r.index > s12) & (r.index <= end)]) - 1
    assert out.loc["2024-06-30", "total_return_usd_12m"] == pytest.approx(expect12, rel=1e-10)
    # price return equals TR when price is built from the same returns (no dividends)
    assert out.loc["2024-06-30", "price_return_usd_3m"] == pytest.approx(expect, rel=1e-9)
    assert np.isnan(out.loc["2023-03-31", "total_return_usd_12m"])    # window starts before history


def test_total_return_missing_daily_return_is_not_imputed():
    monthly, daily, r = momentum_inputs(None, missing_on="2024-05-15")
    out = growth.market_momentum(monthly, daily, Issues()).set_index("month_end")
    assert np.isnan(out.loc["2024-06-30", "total_return_usd_3m"])
    assert "missing_daily_return_in_window" in out.loc["2024-06-30", "momentum_flags"]
    assert pd.notna(out.loc["2024-09-30", "total_return_usd_3m"])     # window no longer contains it


# --------------------------------------------------------------------------- #
# Rolling valuation
# --------------------------------------------------------------------------- #
def valuation_inputs(pe, carried=()):
    months = pd.date_range("2015-01-31", periods=len(pe), freq="ME")
    pe_date = pd.Series(months)
    for i in carried:                                                   # month i repeats month i-1's observation
        pe_date[i] = pe_date[i - 1]
    m = pd.DataFrame({"ric": "TEST.O", "month_end": months, "historical_pe": pe, "pe_date": pe_date,
                      "market_cap_usd": 1e10})
    clean = pd.DataFrame({"ric": "TEST.O", "date": months, "repeated_value_flag": False, "extreme_pe_flag": False})
    return m, clean


def test_relative_pe_and_zscore_exclude_current_month():
    pe = [10.0 + i for i in range(40)]
    m, clean = valuation_inputs(pe)
    out = valuation.valuation_signals(m, clean, pd.Series(np.full(40, 5e9)), Issues(), lookback=12, min_obs=6)
    hist = pe[24:36]
    assert out.loc[36, "relative_pe"] == pytest.approx(pe[36] / np.median(hist))
    assert out.loc[36, "pe_zscore"] == pytest.approx((pe[36] - np.mean(hist)) / np.std(hist, ddof=1))
    assert np.isnan(out.loc[5, "relative_pe"])                           # only 5 prior obs < min_obs 6
    assert out.loc[6, "relative_pe"] == pytest.approx(pe[6] / np.median(pe[0:6]))
    assert out.loc[10, "earnings_yield"] == pytest.approx(1 / pe[10])
    assert out.loc[10, "sales_yield"] == pytest.approx(0.5)


def test_carried_forward_pe_not_counted_as_new_observation():
    pe = [10.0, 12.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0]
    m, clean = valuation_inputs(pe, carried=[2])
    out = valuation.valuation_signals(m, clean, pd.Series(np.full(8, 5e9)), Issues(), lookback=6, min_obs=3)
    # window for month 7: months 1..6 = [12, (12 carried), 14, 16, 18, 20] -> distinct obs 12,14,16,18,20
    assert out.loc[7, "pe_window_obs"] == 5
    assert out.loc[7, "relative_pe"] == pytest.approx(22.0 / np.median([12, 14, 16, 18, 20]))
    assert "pe_carried_forward_from_previous_month" in out.loc[2, "valuation_flags"]


# --------------------------------------------------------------------------- #
# Research-period boundaries
# --------------------------------------------------------------------------- #
def test_research_period_boundaries():
    d = pd.Series(pd.to_datetime(["2013-12-31", "2014-01-01", "2014-12-31", "2015-01-01", "2021-12-31",
                                  "2022-01-01", "2026-12-31", "2027-01-01", None]))
    assert list(assign_period(d)) == ["unassigned", "initialization", "initialization", "analysis", "analysis",
                                      "testing", "testing", "unassigned", "unassigned"]


def test_lags_cross_research_period_boundaries():
    rows = calendar_quarters(36, revenue_usd=[1e9 * 1.05 ** i for i in range(36)])   # 2014Q1..2022Q4
    qf = quarterly_signals(make_quarterly(rows))
    long = qf.long()
    x = long[(long["signal"] == "revenue_accel_yoy") & (long["fiscal_year"] == 2022) & (long["fiscal_quarter"] == 1)]
    assert x["value"].notna().all()                                    # uses 2021Q1, 2021Q4, 2020Q4
    assert x["input_fiscal_periods"].iloc[0] == "2022Q1,2021Q4,2021Q1,2020Q4"
    assert x["research_period"].iloc[0] == "testing"
    y = long[(long["signal"] == "revenue_growth_yoy") & (long["fiscal_year"] == 2015) & (long["fiscal_quarter"] == 1)]
    assert y["value"].notna().all() and y["research_period"].iloc[0] == "analysis"   # initialized by 2014
