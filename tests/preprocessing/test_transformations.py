"""Unit tests for the most important preprocessing transformations (synthetic data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from preprocessing import config
from preprocessing.common import (PipelineError, RunContext, asof_join, assign_period, nearest_month_end,
                                  next_session, safe_merge, write_csv)
from preprocessing.fundamentals import capex_periodicity, derive_capex, fiscal_calendar
from preprocessing.fx import spot_asof
from preprocessing.panels import latest_known_state

T = pd.Timestamp


# --------------------------------------------------------------------------- dates
def test_nearest_month_end_handles_52_53_week_calendars():
    d = pd.Series(pd.to_datetime(["2014-02-01", "2014-01-26", "2026-09-03", "2026-11-01", "2024-03-31"]))
    assert list(nearest_month_end(d)) == [T("2014-01-31"), T("2014-01-31"), T("2026-08-31"),
                                          T("2026-10-31"), T("2024-03-31")]


@pytest.mark.parametrize("fpe,fye,fq,fy", [
    ("2014-04-27", 1, 1, 2015),   # NVIDIA Q1 FY2015
    ("2025-01-26", 1, 4, 2025),   # NVIDIA Q4 FY2025
    ("2024-09-30", 6, 1, 2025),   # Microsoft Q1 FY2025
    ("2025-06-30", 6, 4, 2025),
    ("2025-09-30", 3, 2, 2026),   # Tokyo Electron H1 FY2026
    ("2026-03-31", 3, 4, 2026),
    ("2026-09-03", 8, 4, 2026),   # Micron 53-week FY2026 Q4 (ends after Aug 31)
    ("2026-12-03", 8, 1, 2027),   # Micron Q1 FY2027
    ("2023-12-31", 12, 4, 2023),
])
def test_fiscal_calendar(fpe, fye, fq, fy):
    out = fiscal_calendar(pd.Series([T(fpe)]), pd.Series([fye]))
    assert int(out["fiscal_quarter"].iloc[0]) == fq
    assert int(out["fiscal_year"].iloc[0]) == fy


def test_period_boundaries():
    d = pd.Series(pd.to_datetime(["2013-12-31", "2014-01-01", "2014-12-31", "2015-01-01",
                                  "2021-12-31", "2022-01-01", "2026-12-31", "2027-01-01"]))
    assert assign_period(d).tolist() == [pd.NA, "initialization", "initialization", "analysis",
                                         "analysis", "testing", "testing", pd.NA]


def test_period_follows_availability_not_fiscal_end():
    """A December 2021 quarter reported in February 2022 belongs to testing."""
    cal = {"X": np.array(pd.to_datetime(["2022-02-10", "2022-02-11", "2022-02-14"]).values)}
    avail, _ = next_session(pd.Series([T("2022-02-10")]), pd.Series(["X"]), cal)
    assert assign_period(pd.Series([T("2021-12-31")])).iloc[0] == "analysis"
    assert assign_period(avail).iloc[0] == "testing"


def test_next_session_strictly_after_and_prelisting():
    cal = {"X": np.array(pd.to_datetime(["2021-10-28", "2021-10-29", "2021-11-01", "2021-11-02"]).values)}
    dates = pd.Series(pd.to_datetime(["2021-10-29", "2020-05-01", "2021-10-30"]))
    out, basis = next_session(dates, pd.Series(["X"] * 3), cal)
    assert list(out) == [T("2021-11-01"), T("2021-10-28"), T("2021-11-01")]
    assert basis.iloc[1] == "next_trading_session_after_prelisting_date"


# --------------------------------------------------------------------------- capex
def _capex_frame(values, fpes, fye=12, ric="X"):
    df = pd.DataFrame({"ric": ric, "fiscal_period_end": pd.to_datetime(fpes), "capex_usd": values})
    cal = fiscal_calendar(df["fiscal_period_end"], pd.Series([fye] * len(df)))
    return pd.concat([df, cal], axis=1)


def test_capex_ytd_detection_and_standalone_derivation():
    fpes = ["2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31", "2023-03-31", "2023-06-30"]
    df = _capex_frame([-10, -25, -45, -70, -12, -30], fpes)
    per = capex_periodicity(df)
    assert per["capex_basis"].iloc[0] == "fiscal_ytd_cumulative"
    out = derive_capex(df, per).sort_values("fiscal_period_end")
    assert out["capex_period_usd"].tolist() == [10, 15, 20, 25, 12, 18]
    assert out["capex_ytd_outflow_usd"].tolist() == [10, 25, 45, 70, 12, 30]
    assert (out["capex_usd"] == df["capex_usd"]).all()  # raw preserved


def test_capex_missing_prior_is_not_filled():
    fpes = ["2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30"]
    df = _capex_frame([-10, -25, np.nan, -70, -12, -30, -50], fpes)
    out = derive_capex(df, capex_periodicity(df)).set_index("fiscal_period_end")
    assert np.isnan(out.loc[T("2022-09-30"), "capex_period_usd"])
    assert out.loc[T("2022-09-30"), "capex_derivation"] == "missing_reported_value"
    assert np.isnan(out.loc[T("2022-12-31"), "capex_period_usd"])  # prior YTD missing -> no derivation
    assert out.loc[T("2022-12-31"), "capex_derivation"] == "prior_ytd_missing"


def test_capex_semiannual():
    fpes = ["2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31", "2025-09-30"]
    df = _capex_frame([-100, np.nan, -40, np.nan, -110, -50], fpes, fye=3)
    per = capex_periodicity(df)
    assert per["capex_cadence"].iloc[0] == "semiannual"
    out = derive_capex(df, per).set_index("fiscal_period_end")
    assert out.loc[T("2025-03-31"), "capex_period_usd"] == 70  # FY YTD 110 - H1 40
    assert out.loc[T("2025-03-31"), "capex_period_months"] == 6


def test_standalone_capex_not_labelled_ytd():
    rng = np.random.default_rng(0)
    fpes = pd.date_range("2015-03-31", periods=24, freq="QE")
    df = _capex_frame(-rng.uniform(5, 15, 24), fpes)
    assert capex_periodicity(df)["capex_basis"].iloc[0] == "unverified"


# --------------------------------------------------------------------------- joins
def test_asof_join_never_uses_future_and_respects_max_age():
    left = pd.DataFrame({"ric": ["A", "A", "A"], "month_end": pd.to_datetime(["2020-01-31", "2020-02-29", "2020-09-30"])})
    right = pd.DataFrame({"ric": ["A", "A"], "avail": pd.to_datetime(["2020-02-15", "2020-03-01"]), "v": [1, 2]})
    out = asof_join(left, right, left_on="month_end", right_on="avail", by="ric", max_age_days=60, name="t")
    assert np.isnan(out["v"].iloc[0])        # nothing available yet
    assert out["v"].iloc[1] == 1             # 2020-03-01 value is in the future
    assert np.isnan(out["v"].iloc[2])        # too old -> not carried forward
    assert (out["avail"].dropna() <= out.loc[out["avail"].notna(), "month_end"]).all()


def test_asof_join_rejects_duplicate_right_keys():
    left = pd.DataFrame({"ric": ["A"], "d": [T("2020-01-31")]})
    right = pd.DataFrame({"ric": ["A", "A"], "a": [T("2020-01-01")] * 2, "v": [1, 2]})
    with pytest.raises(PipelineError):
        asof_join(left, right, left_on="d", right_on="a", by="ric", max_age_days=None, name="t")


def test_safe_merge_blocks_row_inflation():
    left = pd.DataFrame({"k": [1, 2]})
    right = pd.DataFrame({"k": [1, 1], "v": [1, 2]})
    with pytest.raises(PipelineError):
        safe_merge(left, right, on="k", how="left", validate="many_to_one", name="t")


def test_latest_known_state_ignores_late_older_periods():
    f = pd.DataFrame({
        "ric": "A",
        "fiscal_period_end": pd.to_datetime(["2017-12-31", "2018-03-31", "2018-06-30", "2018-09-30"]),
        "avail": pd.to_datetime(["2019-03-06", "2018-08-16", "2018-08-16", "2018-11-14"]),
    })
    s = latest_known_state(f, "avail")
    # Two periods released on the same day -> newest kept; the 2017 quarter
    # published in 2019 never replaces the newer 2018-09-30 period.
    assert s["fiscal_period_end"].tolist() == [T("2018-06-30"), T("2018-09-30")]


# --------------------------------------------------------------------------- fx
def test_spot_asof_direction_and_currencies():
    fx = pd.DataFrame({"currency": ["KRW", "KRW"], "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
                       "local_per_usd": [1150.0, 1160.0], "valid_quote": [True, True]})
    keys = pd.DataFrame({"cur": ["KRW", "USD", "EUR", "KRW"],
                         "d": pd.to_datetime(["2020-01-05", "2020-01-05", "2020-01-05", "2020-01-01"])})
    out = spot_asof(fx, keys, "d", "cur", max_age_days=5)
    assert out["fx_local_per_usd"].iloc[0] == 1160.0   # latest on/before, no look-ahead
    assert out["fx_local_per_usd"].iloc[1] == 1.0       # USD never converted
    assert np.isnan(out["fx_local_per_usd"].iloc[2])    # no EUR series
    assert np.isnan(out["fx_local_per_usd"].iloc[3])    # before first quote
    assert 1_000_000 / out["fx_local_per_usd"].iloc[0] == pytest.approx(862.07, rel=1e-4)


# --------------------------------------------------------------------------- io
def test_write_csv_refuses_raw_and_protected(tmp_path):
    ctx = RunContext()
    with pytest.raises(PipelineError):
        write_csv(ctx, pd.DataFrame({"a": [1]}), config.RAW_DIR / "x.csv")
    with pytest.raises(PipelineError):
        write_csv(ctx, pd.DataFrame({"a": [1]}), config.PROCESSED_DIR / "fundamentals" / "x.csv")
