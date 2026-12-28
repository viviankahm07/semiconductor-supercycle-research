"""Cross-subsector signals (Section 3): synthetic-data tests of alignment, standardization
(Section 4.1 calendar window), spreads and consumption of the finalized Section 2 inputs.
Aggregation itself (incl. combined manufacturing CAPEX) is tested in test_within_subsector.py."""
import numpy as np
import pandas as pd
import pytest

from signal_engineering.cross_subsector import config, finalized_inputs, timeline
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


def test_z_calendar_window_skips_missing_quarters():
    """Section 4.1: H = valid observations within the preceding L CALENDAR quarters, so a gap shrinks the
    window instead of reaching further back (the earlier rule took the preceding L observations)."""
    vals = [float(i) for i in range(12)]
    vals[8] = vals[9] = np.nan                                                 # two missing quarters
    cal = rolling_z(_series(vals), lookback=6, min_history=3, window_basis="calendar")
    obs = rolling_z(_series(vals), lookback=6, min_history=3, window_basis="observations")
    # obs index 11: calendar window = quarters 5..10 -> valid 5, 6, 7, 10
    assert cal["z_n_history"].iloc[11] == 4
    assert cal["z_mean"].iloc[11] == pytest.approx(np.mean([5, 6, 7, 10]))
    assert obs["z_n_history"].iloc[11] == 6                                    # 3, 4, 5, 6, 7, 10
    assert cal["z_history_start"].iloc[11] == _series(vals)["obs_date"].iloc[5]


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


def _within(sub, signal, values, av_offset=10):
    return pd.DataFrame({
        "obs_date": TL, "subsector": sub, "signal": signal, "value": values,
        "available_date": [d - pd.Timedelta(days=av_offset) if v == v else pd.NaT for d, v in zip(TL, values)],
        "is_repeat_observation": False, "flags": "", "n_valid": 3, "n_eligible": 3, "coverage_fraction": 1.0,
        "coverage_sufficient": [v == v for v in values], "constituents": "A@2019-01-01;B@2019-01-01;C@2019-01-01",
        "constituent_set_changed": False, "new_information_count": 3, "max_info_age_days": 10,
        "mean_info_age_days": 10, "max_period_age_days": 40, "reporting_period_spread_days": 0,
        "dominance_share": 0.5, "dominant_constituent": "A"})


def test_finalized_inputs_are_consumed_unchanged():
    """Section 3 reads the Section 2 aggregates exactly (g <- *_growth_yoy, a <- *_accel_yoy, DIO <- dio_change_yoy)."""
    vals = [0.1, 0.2, np.nan, 0.4, 0.5, 0.6, 0.7, 0.8]
    ws = pd.concat([_within("foundries", "revenue_growth_yoy", vals),
                    _within("foundries", "revenue_accel_yoy", [v / 10 for v in vals]),
                    _within("memory", "dio_change_yoy", [5.0] * len(TL)),
                    _within(config.COMBINED, "capex_growth_yoy", vals)])
    need = [("foundries", "revenue", "g"), ("foundries", "revenue", "a"), ("memory", "dio", "g"),
            (config.COMBINED, "capex", "g")]
    s = finalized_inputs.load_series(ws, need, TL)
    g = s[(s["subsector"] == "foundries") & (s["form"] == "g")]
    np.testing.assert_array_equal(g["value"].to_numpy(), np.array(vals))
    assert not s["aggregation_provisional"].any()
    assert set(s["subsector"]) == {"foundries", "memory", config.COMBINED}
    with pytest.raises(ValueError):                                            # timelines must match
        finalized_inputs.load_series(ws, need, TL[:-1])
    with pytest.raises(ValueError):                                            # required aggregate absent
        finalized_inputs.load_series(ws, [("chip_design", "revenue", "g")], TL)
