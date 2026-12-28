"""Tests for the exploratory-analysis plotting rules and document preservation (synthetic data only)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from exploratory_analysis import config, plotting  # noqa: E402
from exploratory_analysis import run_exploratory_analysis as runner  # noqa: E402

SUB = "foundries"
RICS = config.SUBSECTORS[SUB]["companies"]


def _data(q_rows, m_rows):
    schema = pd.DataFrame({
        "signal_name": ["gross_margin", "revenue_revision_fq1"],
        "native_calculation_frequency": ["quarterly", "monthly"],
        "source_dataset": ["fundamentals", "ibes_expectations"],
        "mathematical_formula": ["gm", "rev"],
    }).set_index("signal_name")
    companies = pd.DataFrame({"ric": RICS, "company": ["A", "B", "C"], "subsector": SUB}).set_index("ric")
    q = pd.DataFrame(q_rows)
    for c in ("fiscal_period_end", "available_date"):
        q[c] = pd.to_datetime(q[c])
    m = pd.DataFrame(m_rows)
    m["month_end"] = pd.to_datetime(m["month_end"])
    m["expectations_as_of_date"] = m["month_end"]
    m["signal_flags"] = ""
    return {"quarterly": q, "monthly": m, "schema": schema, "companies": companies}


def _q(ric, fy, fq, pe, av, v, period="analysis"):
    return {"ric": ric, "signal": "gross_margin", "fiscal_year": fy, "fiscal_quarter": fq, "fiscal_period_end": pe,
            "available_date": av, "value": v, "signal_flags": "", "research_period": period}


@pytest.fixture
def data():
    q = [
        _q(RICS[0], 2016, 1, "2016-03-31", "2016-04-20", 0.40),
        _q(RICS[0], 2016, 2, "2016-06-30", "2016-07-20", 0.41),
        # 2016 Q3 missing -> must break the line
        _q(RICS[0], 2016, 4, "2016-12-31", "2017-01-20", 0.42),
        _q(RICS[0], 2017, 1, "2017-03-31", "2017-04-20", np.nan),   # invalid -> break
        _q(RICS[0], 2017, 2, "2017-06-30", "2017-07-20", 0.44),
        _q(RICS[0], 2021, 4, "2021-12-31", "2022-01-25", 0.50, period="testing"),  # testing: excluded
        _q(RICS[1], 2019, 1, "2019-03-31", "2019-04-20", 0.30),
    ]
    months = pd.date_range("2021-09-30", "2022-02-28", freq="ME")
    m = []
    for ric in RICS:
        for d in months:
            val = np.nan if (ric == RICS[0] and d == pd.Timestamp("2021-10-31")) else 0.01
            m.append({"ric": ric, "month_end": d, "research_period": "analysis" if d.year < 2022 else "testing",
                      "revenue_revision_fq1": val})
    return _data(q, m)


def test_quarterly_excludes_testing_and_uses_availability(data):
    s = plotting.extract(data, SUB, "gross_margin")
    a = s.companies[0].frame
    assert a["x"].max() <= config.ANALYSIS_END
    assert (a["x"] >= a["fiscal_period_end"]).all()
    assert s.companies[0].n_valid == 4
    assert s.companies[2].n_valid == 0          # company with no data is listed, not dropped


def test_quarterly_line_breaks_at_missing_and_invalid_periods(data):
    s = plotting.extract(data, SUB, "gross_margin")
    x, y = plotting.line_xy(s.companies[0].frame, "quarterly")
    # segments: [Q1,Q2] | [Q4] | [Q2'17]  -> 3 segments, 4 finite points, no values invented
    assert plotting.n_segments(y) == 3
    assert np.isfinite(y).sum() == 4
    assert set(np.round(y[np.isfinite(y)], 2)) == {0.40, 0.41, 0.42, 0.44}


def test_monthly_not_filled_and_no_2022(data):
    s = plotting.extract(data, SUB, "revenue_revision_fq1")
    a = s.companies[0]
    assert a.frame["x"].max() <= config.ANALYSIS_END
    assert a.n_valid == 3                       # Sep, Nov, Dec valid; Oct NaN (not filled)
    x, y = plotting.line_xy(a.frame, "monthly")
    assert np.isfinite(y).sum() == a.n_valid
    assert plotting.n_segments(y) == 2


def test_document_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DOCS_DIR", tmp_path)
    p = runner.doc_path(SUB)
    assert runner.is_blank(p)
    p.write_text("   \n")
    assert runner.is_blank(p)                   # whitespace-only placeholder may be filled
    p.write_text("- [x] Retain\nmy notes\n")
    assert not runner.is_blank(p)               # anything else is preserved
