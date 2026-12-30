"""Signal selection, company standardization and standardized subsector aggregation.

Synthetic tests for the rules; real-output tests (skipped until the pipeline has run)
for decisions, dependencies, panels and spot checks."""
import json

import numpy as np
import pandas as pd
import pytest

from signal_engineering import signal_selection as S
from signal_engineering import standardization as Z
from signal_engineering import subsector_aggregation as A
from signal_engineering import subsector_config as cfg
from signal_engineering.common import assign_period

T = pd.Timestamp


# --------------------------------------------------------------------------- #
# Quarterly standardization
# --------------------------------------------------------------------------- #
def _q(values, avail=None, start_year=2014, ric="X", signal="s"):
    n = len(values)
    fy = [start_year + i // 4 for i in range(n)]
    fq = [i % 4 + 1 for i in range(n)]
    fpe = [pd.Period(f"{y}Q{q}").end_time.normalize() for y, q in zip(fy, fq)]
    av = avail or [d + pd.Timedelta(days=30) for d in fpe]
    return pd.DataFrame({"ric": ric, "signal": signal, "fiscal_year": fy, "fiscal_quarter": fq,
                         "fiscal_period_end": pd.to_datetime(fpe), "available_date": pd.to_datetime(av),
                         "value": values})


def test_quarterly_z_uses_prior_window_and_excludes_current():
    vals = [float(v) for v in [1, 3, 2, 5, 4, 6, 3, 7, 2, 8, 5, 9, 40]]
    out = Z.quarterly_z(_q(vals)).reset_index(drop=True)
    h = np.array(vals[:12])
    assert out.loc[12, "z"] == pytest.approx((40 - h.mean()) / h.std(ddof=1))
    assert out.loc[12, "hist_n"] == 12 and out.loc[12, "hist_last_period"] < out.loc[12, "fiscal_period_end"]
    assert "extreme_z" in out.loc[12, "z_flags"]                     # kept, flagged, not clipped
    assert np.isnan(out.loc[6, "z"]) and "insufficient_history" in out.loc[6, "z_flags"]   # 6 < 8 obs
    assert out.loc[8, "hist_n"] == 8 and np.isfinite(out.loc[8, "z"])


def test_future_observations_do_not_change_past_z():
    vals = list(np.random.default_rng(0).normal(size=20))
    full = Z.quarterly_z(_q(vals)).reset_index(drop=True)
    part = Z.quarterly_z(_q(vals[:14])).reset_index(drop=True)
    np.testing.assert_allclose(full.loc[:13, "z"], part["z"], equal_nan=True)


def test_fixed_fiscal_window_not_last_n_nonnull():
    vals = [1.0, 2, 3, 4, 5, 6, 7, 8, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 9, 10]
    out = Z.quarterly_z(_q(vals)).reset_index(drop=True)
    # window for idx 15 = idx 3..14: valid 4,5,6,7,8 and 9 -> 6 < 8 -> missing (not the last 8 non-null)
    assert out.loc[15, "hist_n"] == 6 and np.isnan(out.loc[15, "z"])


def test_history_excludes_periods_not_yet_available_and_flags_batch_release():
    vals = [float(v) for v in range(1, 14)]
    q = _q(vals)
    q.loc[0:6, "available_date"] = T("2017-05-01")             # pre-IPO periods released together
    q.loc[11, "available_date"] = T("2018-01-15")              # released after period 12's date
    q.loc[12, "available_date"] = T("2017-05-20")
    out = Z.quarterly_z(q).reset_index(drop=True)
    assert out.loc[12, "hist_n"] == 11                          # period 11 not yet available
    assert "batch_release" in out.loc[0, "z_flags"]
    assert (out.loc[out["z"].notna(), "z_available_date"] == out.loc[out["z"].notna(), "available_date"]).all()


def test_near_zero_std_missing_and_missing_current():
    out = Z.quarterly_z(_q([5.0] * 12 + [5.0, np.nan])).reset_index(drop=True)
    assert np.isnan(out.loc[12, "z"]) and "near_zero_historical_std" in out.loc[12, "z_flags"]
    assert np.isnan(out.loc[13, "z"]) and "missing_current" in out.loc[13, "z_flags"]


def test_repeated_monthly_copies_share_one_quarterly_z():
    qz = Z.quarterly_z(_q([float(v) for v in [1, 3, 2, 5, 4, 6, 3, 7, 2, 8, 5, 9, 4]]))
    p = qz.iloc[-1]
    months = pd.to_datetime(["2017-05-31", "2017-06-30", "2017-07-31"])
    m = pd.DataFrame({"ric": "X", "company": "X", "subsector": "memory", "month_end": months,
                      "research_period": "analysis", "is_listed": True, "s": p["value"],
                      "s__source_period_end": p["fiscal_period_end"], "s__available_date": p["available_date"]})
    al = Z.align_quarterly(m, qz, ["s"])
    assert al["z"].nunique() == 1 and (al["hist_n"] == p["hist_n"]).all()


# --------------------------------------------------------------------------- #
# Monthly standardization
# --------------------------------------------------------------------------- #
def test_monthly_z_36_month_window_min_24_no_fill():
    months = pd.date_range("2014-01-31", periods=40, freq="ME")
    v = np.arange(40, dtype=float)
    v[5:20] = np.nan
    out = Z.monthly_z(pd.DataFrame({"ric": "X", "signal": "r", "month_end": months, "value": v})).reset_index(drop=True)
    w = v[3:39]
    assert out.loc[39, "hist_n"] == int(np.isfinite(w).sum())
    assert np.isnan(out.loc[39, "z"]) and "insufficient_history" in out.loc[39, "z_flags"]   # 21 < 24
    full = np.arange(40, dtype=float)
    o2 = Z.monthly_z(pd.DataFrame({"ric": "X", "signal": "r", "month_end": months, "value": full})).reset_index(drop=True)
    assert o2.loc[39, "z"] == pytest.approx((39 - full[3:39].mean()) / full[3:39].std(ddof=1))


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
M = T("2020-06-30")


def _agg(rows, mc_rows):
    zp = pd.DataFrame([{"is_listed": True, "stale": False, **r} for r in rows])
    zp["month_end"] = M
    zp["signal"] = "s"
    zp["raw_value"] = 1.0                                   # every company has an observable raw value
    comp = pd.DataFrame({"ric": zp["ric"], "subsector": "memory"})
    panel = pd.DataFrame(mc_rows)
    panel["month_end"] = M
    mc = A.market_caps(panel)
    c = A.contributions(zp, {"memory": ["s"]}, comp, mc)
    return c, A.aggregate(c).iloc[0]


def test_equal_and_marketcap_weights_renormalize_and_match_contributors():
    rows = [{"ric": "A", "z": 1.0}, {"ric": "B", "z": -1.0}, {"ric": "C", "z": 2.0}, {"ric": "D", "z": np.nan}]
    mcs = [{"ric": "A", "market_cap_usd": 300.0, "market_date": M}, {"ric": "B", "market_cap_usd": 100.0, "market_date": M},
           {"ric": "C", "market_cap_usd": -5.0, "market_date": M}, {"ric": "D", "market_cap_usd": 50.0, "market_date": M}]
    c, a = _agg(rows, mcs)
    assert a["z_equal"] == pytest.approx((1 - 1 + 2) / 3)                      # D missing z -> excluded, not 0
    assert a["z_marketcap"] == pytest.approx(0.75 * 1 + 0.25 * -1)             # C non-positive cap excluded
    assert a["z_equal_matched"] == pytest.approx(0.0)                          # same contributors as market-cap
    assert c["w_marketcap"].sum() == pytest.approx(1.0)
    assert a["contributors_marketcap"] == "A;B" and a["n_eligible"] == 4
    assert a["max_weight_marketcap"] == pytest.approx(0.75) and a["hhi_marketcap"] == pytest.approx(0.625)
    assert a["effective_n_marketcap"] == pytest.approx(1.6) and a["cs_std_z"] == pytest.approx(np.std([1, -1, 2], ddof=1))
    assert "dominant_company_marketcap" in a["flags"]


def test_market_cap_must_be_known_at_cutoff():
    rows = [{"ric": "A", "z": 1.0}, {"ric": "B", "z": -1.0}, {"ric": "C", "z": 3.0}]
    mcs = [{"ric": "A", "market_cap_usd": 100.0, "market_date": M},
           {"ric": "B", "market_cap_usd": 100.0, "market_date": M + pd.Timedelta(days=1)},   # after the cutoff
           {"ric": "C", "market_cap_usd": 100.0, "market_date": M - pd.Timedelta(days=30)}]  # older than 10 days
    c, a = _agg(rows, mcs)
    assert a["n_contrib_marketcap"] == 1 and np.isnan(a["z_marketcap"])
    assert "insufficient_subsector_coverage_marketcap" in a["flags"]
    assert a["z_equal"] == pytest.approx(1.0)


def test_minimum_coverage_pre_ipo_and_stale_exclusion():
    rows = [{"ric": "A", "z": 1.0}, {"ric": "B", "z": 2.0, "is_listed": False}, {"ric": "C", "z": 3.0, "stale": True}]
    mcs = [{"ric": r, "market_cap_usd": 100.0, "market_date": M} for r in "ABC"]
    c, a = _agg(rows, mcs)
    st = c.set_index("ric")["status"]
    assert st["B"] == "not_listed" and st["C"] == "stale_excluded"
    assert a["n_eligible"] == 2 and a["n_contrib_equal"] == 1
    assert np.isnan(a["z_equal"]) and "insufficient_subsector_coverage_equal:1" in a["flags"]
    assert c.loc[c["ric"] == "A", "z"].iat[0] == 1.0                           # the single observation is recorded


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def test_reconcile_uses_table_and_reports_conflicts():
    dec, conf = S.reconcile("d.md", {"a": "Retain", "b": "Deprioritize", "c": "Investigate further"},
                            {"a": ["Retain"], "b": ["Retain"], "c": ["Deprioritize"]})
    assert dec == {"a": "Retain", "b": "Deprioritize", "c": "Deprioritize"}
    assert {x["signal"] for x in conf} == {"b", "c"}


def test_parsers_read_summary_tables_and_checkboxes():
    text = ("**Signal:** `x`\n\n**Decision:**\n- [x] Retain\n- [ ] Deprioritize\n\n---\n"
            "## 6. Final subsector summary\n\n| Signal | Decision | Reasoning |\n|---|---|---|\n| `x` | Retain | r |\n")
    assert S.table_decisions(text, cross=False) == {"x": "Retain"}
    assert S.checkbox_decisions(text) == {"x": ["Retain"]}


# --------------------------------------------------------------------------- #
# Real outputs
# --------------------------------------------------------------------------- #
need = pytest.mark.skipif(not (cfg.OUTPUTS["panel_equal"].exists() and cfg.SELECTION_FILE.exists()),
                          reason="subsector signal outputs not generated")


@need
def test_selection_matches_documents_and_signals_exist():
    sel = S.load()
    rebuilt, _ = S.resolve(pd.read_csv(cfg.INPUTS["schema"]), pd.read_csv(cfg.INPUTS["cross_registry"]))
    assert json.loads(json.dumps(rebuilt, default=str)) == sel
    assert {e["decision"] for e in sel["entries"]} <= {"Retain", "Deprioritize"}
    q = set(pd.read_csv(cfg.INPUTS["quarterly"], usecols=["signal"])["signal"])
    m = set(pd.read_csv(cfg.INPUTS["monthly"], nrows=1).columns)
    for sub, sigs in S.retained_company(sel).items():
        assert all(s in q or s in m for s in sigs), sub
    xs = set(pd.read_csv(cfg.INPUTS["cross_signals"], usecols=["signal"])["signal"])
    assert {e["signal"] for e in S.retained_cross(sel)} <= xs


@need
def test_dependencies_preserved_with_values():
    sel = S.load()
    w = pd.read_csv(cfg.WITHIN_DIR / "quarterly_signals.csv", usecols=["subsector", "signal", "value"])
    have = set(zip(w.loc[w["value"].notna(), "subsector"], w.loc[w["value"].notna(), "signal"]))
    for d in sel["dependencies"]:
        assert tuple(d["within_subsector_aggregate"].split(".")) in have
    assert any(d["standalone_decision"] == "Deprioritize" for d in sel["dependencies"])


@need
def test_final_panels_keys_periods_targets_and_cross_values():
    sel = S.load()
    xs = pd.read_csv(cfg.INPUTS["cross_signals"], parse_dates=["obs_date", "available_date"])
    tgt = {e["signal"]: e["target_subsector"] for e in S.retained_cross(sel)}
    for key in ("panel_equal", "panel_mcap"):
        p = pd.read_csv(cfg.OUTPUTS[key], parse_dates=["month_end"])
        assert not p.duplicated(["subsector", "month_end"]).any()
        assert (p["research_period"] == assign_period(p["month_end"])).all()
        for sig, t in tgt.items():
            col = f"xs__{sig}"
            assert p.loc[p["subsector"] != t, col].isna().all()
            qe = p[(p["subsector"] == t) & p["month_end"].dt.is_quarter_end].set_index("month_end")[col]
            ref = xs[xs["signal"] == sig].set_index("obs_date")["value"].reindex(qe.index)
            np.testing.assert_allclose(qe.to_numpy(float), ref.to_numpy(float), equal_nan=True)
    v = pd.read_csv(cfg.OUTPUTS["final_validation"])
    assert not (v["severity"] == "critical").any()


@need
def test_spot_checks_and_pre_ipo_exclusion():
    sz = pd.read_csv(cfg.OUTPUTS["std_quarterly"], parse_dates=["fiscal_period_end", "available_date"])
    q = pd.read_csv(cfg.INPUTS["quarterly"], parse_dates=["fiscal_period_end", "available_date"], low_memory=False)
    for ric, sig, fpe in [("NVDA.O", "revenue_growth_yoy", "2019-04-28"), ("MU.O", "dio_days", "2019-05-30"),
                          ("2330.TW", "gross_margin", "2020-06-30"), ("ACMR.O", "revenue_growth_yoy", "2021-12-31")]:
        g = q[(q.ric == ric) & (q.signal == sig)].assign(idx=lambda d: d.fiscal_year * 4 + d.fiscal_quarter)
        r = g[g.fiscal_period_end == fpe].iloc[0]
        h = g[(g.idx >= r.idx - 12) & (g.idx < r.idx) & g.value.notna() & (g.available_date <= r.available_date)]
        p = sz[(sz.ric == ric) & (sz.signal == sig) & (sz.fiscal_period_end == fpe)].iloc[0]
        assert p.z == pytest.approx((r.value - h.value.mean()) / h.value.std(ddof=1))
    c = pd.read_csv(cfg.OUTPUTS["contributions"], parse_dates=["month_end"])
    comp = pd.read_csv(cfg.INPUTS["companies"], parse_dates=["first_price_date"]).set_index("ric")
    for ric in ("GFS.O", "ACMR.O", "3711.TW"):
        x = c[(c.ric == ric) & (c.status == "contributing")]
        assert (x.month_end >= comp.loc[ric, "first_price_date"]).all()
    gfs = sz[(sz.ric == "GFS.O") & sz.z.notna()]
    assert gfs.available_date.min() >= comp.loc["GFS.O", "first_price_date"]
