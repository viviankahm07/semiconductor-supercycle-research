"""Cross-subsector signals (Section 3): synthetic-data tests of alignment, provisional
aggregation, standardization, spreads and combined manufacturing CAPEX."""
import numpy as np
import pandas as pd
import pytest

from signal_engineering.common import Issues
from signal_engineering.cross_subsector import config, manufacturing_capex, timeline
from signal_engineering.cross_subsector.aggregation import ProvisionalEqualWeightAggregator
from signal_engineering.cross_subsector.engine import Leg, Relationship, compute_relationship
from signal_engineering.cross_subsector.interface import SERIES_COLUMNS, ContractError, SeriesPanel, validate_series
from signal_engineering.cross_subsector.standardization import rolling_z

T = pd.Timestamp
TL = pd.date_range("2019-03-31", "2020-12-31", freq="QE-DEC")


def companies(n=3, sub="foundries"):
    return pd.DataFrame({"ric": [f"C{i}" for i in range(n)], "subsector": sub, "fundamentals_currency": "USD"})


def qsig(rows):
    """rows: (ric, fiscal_period_end, available_date, value[, signal])"""
    out = []
    for r in rows:
        ric, fpe, av, v = r[:4]
        sig = r[4] if len(r) > 4 else "revenue_growth_yoy"
        out.append({"ric": ric, "signal": sig, "fiscal_period_end": T(fpe), "fiscal_year": T(fpe).year,
                    "fiscal_quarter": (T(fpe).month - 1) // 3 + 1, "available_date": T(av) if av else pd.NaT,
                    "value": v, "signal_flags": ""})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Temporal alignment
# --------------------------------------------------------------------------- #
def test_timeline_stops_before_data_snapshot():
    tl = timeline.calendar_timeline(T("2026-12-18"))
    assert tl[0] == T("2014-03-31") and tl[-1] == T("2026-09-30")
    assert timeline.calendar_timeline(T("2026-09-30"))[-1] == T("2026-09-30")


def test_asof_uses_only_available_information_and_never_falls_back():
    q = qsig([("C0", "2019-03-31", "2019-04-25", 0.10),      # available after 2019-03-31
              ("C0", "2019-06-30", "2019-07-25", np.nan),    # newer period, value missing
              ("C1", "2018-12-31", "2019-02-01", 0.20)])
    s = timeline.signal_snapshots(q, ["revenue_growth_yoy"], TL[:3], companies(2))
    c0 = s[s["ric"] == "C0"].set_index("obs_date")
    assert c0.loc[T("2019-03-31"), "status"] == timeline.STATUS_NONE          # not yet available
    assert c0.loc[T("2019-06-30"), "value"] == 0.10
    # 2019-09-30: newest period has a missing value -> missing, NOT the older 0.10
    assert np.isnan(c0.loc[T("2019-09-30"), "value"])
    assert c0.loc[T("2019-09-30"), "status"] == timeline.STATUS_MISSING
    assert (s["available_date"].dropna() <= s.loc[s["available_date"].notna(), "obs_date"]).all()


def test_staleness_and_max_age():
    q = qsig([("C0", "2018-12-31", "2019-01-20", 0.1)])
    s = timeline.signal_snapshots(q, ["revenue_growth_yoy"], TL[:4], companies(1)).set_index("obs_date")
    assert s.loc[T("2019-03-31"), "status"] == timeline.STATUS_OK            # 70 days
    assert s.loc[T("2019-06-30"), "status"] == timeline.STATUS_STALE         # 161 days > 135
    assert s.loc[T("2019-06-30"), "repeated_snapshot"]                       # same fiscal period again
    assert s.loc[T("2019-09-30"), "status"] == timeline.STATUS_NONE          # 253 days > 200: not carried


# --------------------------------------------------------------------------- #
# Provisional aggregation
# --------------------------------------------------------------------------- #
def _snap(values_by_obs, n_univ=3):
    rows = []
    for obs, vals in values_by_obs.items():
        for i in range(n_univ):
            v = vals[i] if i < len(vals) else None
            ok = v is not None and not (isinstance(v, float) and np.isnan(v))
            rows.append({"obs_date": T(obs), "ric": f"C{i}", "status": timeline.STATUS_OK if ok else
                         timeline.STATUS_NONE, "value": v if ok else np.nan,
                         "fiscal_period_end": T(obs) - pd.Timedelta(days=40) if ok else pd.NaT,
                         "available_date": T(obs) - pd.Timedelta(days=10) if ok else pd.NaT,
                         "info_age_days": 10, "period_age_days": 40, "stale": False, "repeated_snapshot": False,
                         "company_signal_flags": ""})
    return pd.DataFrame(rows)


def test_equal_weight_mean_ignores_missing_without_zero_fill_and_requires_coverage():
    agg = ProvisionalEqualWeightAggregator()
    s = _snap({"2019-03-31": [0.1, 0.3, None], "2019-06-30": [0.2, None, None]})
    out = agg.aggregate(s, "foundries", "revenue", "g", ["C0", "C1", "C2"]).set_index("obs_date")
    assert out.loc[T("2019-03-31"), "value"] == pytest.approx(0.2)            # not (0.1+0.3+0)/3
    assert out.loc[T("2019-03-31"), "coverage_fraction"] == pytest.approx(2 / 3)
    assert np.isnan(out.loc[T("2019-06-30"), "value"])                         # 1 of 3 < minimum
    assert "insufficient_coverage" in out.loc[T("2019-06-30"), "flags"]
    assert out.loc[T("2019-06-30"), "constituent_set_changed"]
    assert "provisional_aggregation" in out.loc[T("2019-03-31"), "flags"]
    assert out.loc[T("2019-03-31"), "available_date"] == T("2019-03-21")
    validate_series(out.reset_index())


def test_repeat_observation_detected_by_constituent_signature():
    s = _snap({"2019-03-31": [0.1, 0.3]})
    s2 = s.copy()
    s2["obs_date"] = T("2019-06-30")                                           # same fiscal periods again
    out = ProvisionalEqualWeightAggregator().aggregate(pd.concat([s, s2]), "foundries", "revenue", "g",
                                                       ["C0", "C1", "C2"])
    assert out["is_repeat_observation"].tolist() == [False, True]


# --------------------------------------------------------------------------- #
# Standardization
# --------------------------------------------------------------------------- #
def _series(values, repeats=None):
    n = len(values)
    d = pd.date_range("2015-03-31", periods=n, freq="QE-DEC")
    return pd.DataFrame({"obs_date": d, "value": values, "available_date": d - pd.Timedelta(days=5),
                         "is_repeat_observation": repeats if repeats is not None else [False] * n})


def test_z_uses_only_preceding_distinct_observations():
    vals = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 5.0]
    out = rolling_z(_series(vals), lookback=12, min_history=8)
    assert out["z"].iloc[:8].isna().all()
    hist = np.array(vals[:8])
    assert out["z"].iloc[8] == pytest.approx((0.0 - hist.mean()) / hist.std(ddof=1))
    # Changing a later value never changes an earlier z (no look-ahead).
    vals2 = vals[:-1] + [100.0]
    out2 = rolling_z(_series(vals2), lookback=12, min_history=8)
    assert out2["z"].iloc[8] == pytest.approx(out["z"].iloc[8])


def test_repeats_excluded_from_history_and_zero_std_missing():
    vals = [1.0] * 10
    out = rolling_z(_series(vals), lookback=12, min_history=8)
    assert out["z"].isna().all() and "zero_historical_std" in out["z_flags"].iloc[9]
    vals = [0.0, 1.0] * 5
    rep = [False, True] * 5                                                    # every second obs is a repeat
    out = rolling_z(_series(vals, rep), lookback=12, min_history=3)
    assert out["z_n_history"].tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5]


def test_z_window_is_bounded_by_lookback():
    out = rolling_z(_series(list(range(20))), lookback=5, min_history=3)
    assert out["z_n_history"].max() == 5
    assert out["z_mean"].iloc[10] == pytest.approx(np.mean(range(5, 10)))


# --------------------------------------------------------------------------- #
# Spreads and the aggregation interface
# --------------------------------------------------------------------------- #
def _series_rows(sub, metric, form, values, av_offset=5):
    rows = []
    for d, v in zip(TL, values):
        r = {c: np.nan for c in SERIES_COLUMNS}
        r.update({"obs_date": d, "subsector": sub, "metric": metric, "form": form, "value": v,
                  "available_date": d - pd.Timedelta(days=av_offset) if v == v else pd.NaT,
                  "is_repeat_observation": False, "flags": "", "n_constituents": 3, "constituents": "",
                  "coverage_sufficient": True})
        rows.append(r)
    return rows


def _panel(a_vals, b_vals):
    rows = []
    for sub, vals, off in (("chip_design", a_vals, 5), ("foundries", b_vals, 20)):
        rows += _series_rows(sub, "revenue", "g", vals, off)
        rows += _series_rows(sub, "revenue", "a", vals, off)
    df = pd.DataFrame(rows)
    df = pd.concat([rolling_z(g, lookback=4, min_history=2) for _, g in df.groupby(["subsector", "form"])])
    return SeriesPanel(df, TL)


REL = Relationship(name="test_rel", title="t", family="demand_transmission", section="3.1",
                   first=Leg("chip_design", "revenue"), second=Leg("foundries", "revenue"), source="chip_design",
                   receiving="foundries", transforms=("raw", "acceleration", "standardized"), formula="", rationale="")


def test_spread_is_first_minus_second_with_latest_availability():
    a = [0.1, 0.2, np.nan, 0.4, 0.5, 0.6, 0.7, 0.8]
    b = [0.0, 0.1, 0.1, np.nan, 0.2, 0.2, 0.3, 0.3]
    out = compute_relationship(REL, _panel(a, b))
    raw = out[out["transformation"] == "raw"].set_index("obs_date")
    assert raw.loc[TL[0], "value"] == pytest.approx(0.1)
    assert np.isnan(raw.loc[TL[2], "value"]) and "first_input_missing" in raw.loc[TL[2], "signal_flags"]
    assert np.isnan(raw.loc[TL[3], "value"]) and "second_input_missing" in raw.loc[TL[3], "signal_flags"]
    assert raw.loc[TL[0], "available_date"] == TL[0] - pd.Timedelta(days=5)   # later of the two inputs
    z = out[out["transformation"] == "standardized"]
    assert (z.loc[z["value"].notna(), "available_date"] <= z.loc[z["value"].notna(), "obs_date"]).all()


def test_interface_rejects_lookahead():
    rows = _series_rows("foundries", "revenue", "g", [0.1] * len(TL), av_offset=-3)   # available after obs date
    with pytest.raises(ContractError):
        validate_series(pd.DataFrame(rows))


def test_aggregator_is_replaceable():
    """A different aggregation method plugs into the same formulas unchanged."""
    class MedianAggregator(ProvisionalEqualWeightAggregator):
        method = "median_test"

        def aggregate(self, snapshots, subsector, metric, form, universe):
            out = super().aggregate(snapshots, subsector, metric, form, universe)
            med = snapshots[snapshots["status"] == "ok"].groupby("obs_date")["value"].median()
            out["value"] = out["obs_date"].map(med).where(out["value"].notna())
            out["aggregation_method"] = self.method
            return out

    s = _snap({str(d.date()): [0.1, 0.2, 0.9] for d in TL})
    out = MedianAggregator().aggregate(s, "foundries", "revenue", "g", ["C0", "C1", "C2"])
    validate_series(out)
    assert out["value"].iloc[0] == pytest.approx(0.2)


# --------------------------------------------------------------------------- #
# Combined manufacturing CAPEX
# --------------------------------------------------------------------------- #
def _fund(rows):
    out = []
    for ric, fpe, capex, months in rows:
        fpe = T(fpe)
        out.append({"ric": ric, "fiscal_period_end": fpe, "fiscal_year": fpe.year,
                    "fiscal_quarter": (fpe.month - 1) // 3 + 1, "is_available_date": fpe + pd.Timedelta(days=20),
                    "bs_cf_available_date": fpe + pd.Timedelta(days=30), "pit_eligible": True,
                    "capex_reporting_cadence": "quarterly", "capex_period_usd": capex,
                    "capex_period_negative_flag": False, "capex_period_months": months,
                    "capex_derivation": "ytd_difference"})
    return pd.DataFrame(out)


def test_combined_capex_is_matched_monetary_sum_without_zero_fill():
    co = pd.DataFrame({"ric": ["F1", "F2", "F3", "M1", "M2", "M3", "P1", "P2", "P3"],
                       "subsector": ["foundries"] * 3 + ["memory"] * 3 + ["packaging_testing"] * 3,
                       "fundamentals_currency": "USD"})
    quarters = pd.date_range("2018-03-31", "2019-12-31", freq="QE-DEC")
    rows = []
    bases = [100, 10, 1, 50, 5, 3, 20, 2, 4]
    for ric, base in zip(co["ric"], bases):
        for i, q in enumerate(quarters):
            capex = base * (1.1 if q.year == 2019 else 1.0)
            if ric == "F2" and q == T("2019-06-30"):
                capex = np.nan                                                 # missing -> excluded, not zero
            rows.append((ric, q, capex, 3.0))
    series, detail, _ = manufacturing_capex.combined_capex(_fund(rows), co, TL, Issues())
    g = series[series["form"] == "g"].set_index("obs_date")
    # obs 2019-06-30 uses fiscal 2019-03-31 (available +30d): all nine, +10%
    assert g.loc[T("2019-06-30"), "value"] == pytest.approx(0.10)
    # obs 2019-09-30 uses fiscal 2019-06-30: F2 missing -> excluded from BOTH t and t-4 (matched), still +10%
    assert g.loc[T("2019-09-30"), "value"] == pytest.approx(0.10)
    assert g.loc[T("2019-09-30"), "n_constituents"] == 8
    d = detail[(detail["form"] == "g") & (detail["obs_date"] == T("2019-09-30"))].iloc[0]
    assert d["sum_capex_t4_usd"] == pytest.approx(sum(bases) - 10)            # F2 absent from the base too
    assert (series.loc[series["value"].notna(), "available_date"]
            <= series.loc[series["value"].notna(), "obs_date"]).all()


def test_combined_capex_insufficient_subsector_coverage_is_missing():
    co = pd.DataFrame({"ric": ["F1", "F2", "M1", "M2", "P1", "P2"],
                       "subsector": ["foundries"] * 2 + ["memory"] * 2 + ["packaging_testing"] * 2,
                       "fundamentals_currency": "USD"})
    quarters = pd.date_range("2018-03-31", "2019-12-31", freq="QE-DEC")
    rows = [(r, q, 10.0, 3.0 if r not in ("P1", "P2") else 6.0) for r in co["ric"] for q in quarters]
    series, _, _ = manufacturing_capex.combined_capex(_fund(rows), co, TL, Issues())
    g = series[series["form"] == "g"]
    assert g["value"].isna().all()                                             # 6-month periods are not comparable
    assert g["flags"].str.contains("insufficient_coverage:packaging_testing").all()
