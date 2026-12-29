"""Synthetic tests for the temporal modelling rules (no licensed data needed)."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from conftest import mends, obs, qends, rel
from temporal_modelling import aggregation_comparison as AG
from temporal_modelling import alignment as A
from temporal_modelling import config as cfg
from temporal_modelling import correlation as C
from temporal_modelling import data_loader as L
from temporal_modelling import diagnostics as D
from temporal_modelling import documents as DOC
from temporal_modelling import incremental_information as INC
from temporal_modelling import lead_lag as LL
from temporal_modelling import mechanical_dependence as MD
from temporal_modelling import rolling as RO
from signal_engineering.common import Issues

T = pd.Timestamp


# --------------------------------------------------------------------------- #
# Lag alignment
# --------------------------------------------------------------------------- #
def test_positive_lag_pairs_source_with_later_target():
    s = obs(qends("2016-03-31", 8), range(8))
    t = obs(qends("2016-03-31", 8), np.arange(8) * 10)
    p, _ = A.make_pairs(s, t, 2, 3)
    assert (p["target_ref_date"] == A.shift_months(p["source_ref_date"], 6)).all()
    assert list(p["source_value"]) == [0, 1, 2, 3, 4, 5]
    assert list(p["target_value"]) == [20, 30, 40, 50, 60, 70]


def test_reverse_direction_uses_negative_lag_labels_and_swaps_roles(ar_series):
    x, y = ar_series
    rows, pbl = LL.profile(rel(), x, y, "equal_weighted", "v", "reverse", bootstrap=False)
    assert [r["lag"] for r in rows] == [-1, -2, -4]          # lag 0 duplicate dropped
    p = pbl[-2]
    # reverse pairs are (Y(t), X(t+2)): the "source" column holds the target series
    assert (p["target_ref_date"] == A.shift_months(p["source_ref_date"], 6)).all()
    assert set(p["source_value"]).issubset(set(y["value"]))


def test_synthetic_two_period_lead_is_identified(ar_series):
    x, y = ar_series
    rows, _ = LL.profile(rel(prior=2), x, y, "equal_weighted", "v", bootstrap=False)
    assert LL.strongest(rows)["strongest_lag"] == 2
    r2 = next(r for r in rows if r["lag"] == 2)
    assert r2["pearson"] > 0.9 and r2["lag_role"] == "predetermined"


def test_calendar_lags_do_not_compress_over_missing_observations():
    d = qends("2016-03-31", 10)
    s = obs(d, np.arange(10.0))
    t = obs([x for i, x in enumerate(d) if i != 4], [float(i) for i in range(10) if i != 4])  # target 2017Q1 missing
    p, miss = A.make_pairs(s, t, 1, 3)
    # the source dated 2016Q4 has no target (2017Q1 missing): it is dropped, not paired with 2017Q2
    assert T("2016-12-31") not in set(p["source_ref_date"])
    assert (p["target_value"] - p["source_value"] == 1).all()
    assert miss["target_missing"] == 2                         # 2017Q1 gap + beyond the series end


def test_missing_fiscal_period_is_not_filled():
    d = qends("2016-03-31", 8)
    s = obs(d, [1, 2, np.nan, 4, 5, 6, 7, 8])
    t = obs(d, np.arange(8.0))
    p, _ = A.make_pairs(s, t, 0, 3)
    assert len(p) == 7 and not p["source_value"].isna().any()
    assert T("2016-09-30") not in set(p["source_ref_date"])


def test_shift_months_month_end_arithmetic():
    out = A.shift_months(pd.Series([T("2019-11-30"), T("2020-02-29")]), 3)
    assert list(out) == [T("2020-02-29"), T("2020-05-31")]


# --------------------------------------------------------------------------- #
# Frequency conversion
# --------------------------------------------------------------------------- #
def test_quarter_mean_requires_two_valid_months_and_uses_last_information_date():
    d = mends("2016-01-31", 6)
    m = obs(d, [1.0, 2.0, 3.0, 4.0, np.nan, np.nan], info_lag_days=0)
    q = A.quarter_mean(m.dropna(subset=["value"]))
    assert list(q["date"]) == [T("2016-03-31")]               # Q2 has one valid month only -> missing
    assert q["value"].iloc[0] == pytest.approx(2.0)
    assert q["info_date"].iloc[0] == T("2016-03-31")
    assert q["n_months"].iloc[0] == 3
    qe = A.quarter_end_month(m)
    assert qe["value"].iloc[0] == 3.0


def test_quarterly_to_monthly_one_pair_per_source_release_per_lag():
    s = obs(qends("2016-03-31", 8), np.arange(8.0))
    t = obs(mends("2016-01-31", 30), np.arange(30.0), info_lag_days=0)
    r = rel("QM", lags=(0, 1, 2, 3), prior=1)
    rows, pbl = LL.profile(r, s, t, "equal_weighted", "v", bootstrap=False)
    for k, p in pbl.items():
        assert p["source_ref_date"].is_unique
        assert (p["target_ref_date"] == A.shift_months(p["source_ref_date"], k)).all()
        row = next(x for x in rows if x["lag"] == k)
        assert row["n_pairs"] == row["n_distinct_source"]       # independent obs = source releases
    assert cfg.EFFECTIVE_FREQ["QM"] == "Q"


def test_repeated_quarterly_observations_are_not_counted_twice():
    d = mends("2016-01-31", 12)
    keys = ["A@2015-12-31"] * 6 + ["A@2016-03-31"] * 6       # no new fiscal period for 6 months
    m = obs(d, np.arange(12.0))
    m["contributors"] = keys
    q = A.quarter_states(m)
    # 2016-03-31 new; 2016-06-30 repeat (same period); 2016-09-30 new; 2016-12-31 repeat
    assert list(q["is_new"]) == [True, False, True, False]
    t = obs(q["date"], np.arange(4.0))
    p, miss = A.make_pairs(q, t, 0, 3)
    assert len(p) == 2 and miss["source_repeats_excluded"] == 2


# --------------------------------------------------------------------------- #
# Point-in-time / periods
# --------------------------------------------------------------------------- #
def test_precedence_share_counts_target_contributors_newer_than_source():
    s = obs([T("2018-03-31")], [1.0], info_lag_days=10)        # info 2018-03-21
    t = obs([T("2018-06-30")], [2.0])
    t.at[0, "contrib_info"] = (T("2018-03-01"), T("2018-05-01"), T("2018-06-15"), T("2018-02-01"))
    p, _ = A.make_pairs(s, t, 1, 3)
    assert p["precedence_share"].iloc[0] == pytest.approx(0.5)
    p0, _ = A.make_pairs(s, obs([T("2018-03-31")], [1.0]), 0, 3)
    assert np.isnan(p0["precedence_share"].iloc[0])


def test_validate_pairs_flags_look_ahead_information():
    s = obs(qends("2018-03-31", 3), [1.0, 2.0, 3.0])
    p, _ = A.make_pairs(s, s, 1, 3)
    iss = Issues()
    D.validate_pairs(iss, "X", p, "clean")
    assert not iss.criticals()
    bad = p.copy()
    bad.loc[0, "target_info_date"] = bad.loc[0, "target_ref_date"] + pd.Timedelta(days=5)
    D.validate_pairs(iss, "X", bad, "bad")
    assert any(r["check"] == "information_after_reference_date" for r in iss.criticals())


def test_regressor_known_after_origin_is_rejected():
    p = pd.DataFrame({"source_ref_date": [T("2018-03-31")], "source_info_date": [T("2018-03-20")],
                      "y_own_info_date": [T("2018-04-15")]})
    assert not INC._check_origin(p, ["y_own"])
    p["y_own_info_date"] = T("2018-03-31")
    assert INC._check_origin(p, ["source_value", "y_own"])


def test_pairs_never_cross_into_testing_period():
    d = qends("2020-03-31", 12)                                # through 2022Q4
    s, t = obs(d, np.arange(12.0)), obs(d, np.arange(12.0))
    p, miss = A.make_pairs(s, t, 2, 3)
    assert p["target_ref_date"].max() <= cfg.ANALYSIS_END
    assert p["source_ref_date"].max() == T("2021-06-30")
    assert miss["outside_window"] >= 2


def test_testing_period_values_do_not_change_analysis_results(ar_series):
    x, y = ar_series
    base, _ = LL.profile(rel(), x, y, "equal_weighted", "v")
    x2, y2 = x.copy(), y.copy()
    x2.loc[x2["date"] > cfg.ANALYSIS_END, "value"] = 1e6
    y2.loc[y2["date"] > cfg.ANALYSIS_END, "value"] = -1e6
    alt, _ = LL.profile(rel(), x2, y2, "equal_weighted", "v")
    pd.testing.assert_frame_equal(pd.DataFrame(base), pd.DataFrame(alt))


def test_loader_cut_drops_testing_rows_and_late_availability():
    df = pd.DataFrame({"d": pd.to_datetime(["2021-12-31", "2022-01-31", "2021-09-30"]),
                       "a": pd.to_datetime(["2021-12-15", "2022-01-31", "2022-02-10"])})
    out = L._cut(df, "d", "a")
    assert list(out["d"]) == [T("2021-12-31")]


def test_initialization_observations_are_not_analysis_pairs():
    d = qends("2014-03-31", 12)
    s, t = obs(d, np.arange(12.0)), obs(d, np.arange(12.0))
    p, _ = A.make_pairs(s, t, 1, 3)
    assert p["source_ref_date"].min() >= cfg.ANALYSIS_START
    assert p["source_info_date"].min() >= cfg.ANALYSIS_START


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def test_minimum_sample_requirement_leaves_statistics_missing():
    d = qends("2018-03-31", 11)                                # 11 < 12 pairs at lag 0
    rng = np.random.default_rng(1)
    rows, _ = LL.profile(rel(), obs(d, rng.normal(size=11)), obs(d, rng.normal(size=11)), "equal_weighted", "v")
    r0 = rows[0]
    assert r0["eligible"] is False and "pearson" not in r0 and "insufficient_observations" in r0["skip_reason"]


def test_pearson_and_spearman_match_scipy():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=30), rng.normal(size=30)
    assert C.pearson(x, y) == pytest.approx(stats.pearsonr(x, y)[0])
    assert C.spearman(x, y) == pytest.approx(stats.spearmanr(x, y)[0])
    assert np.isnan(C.pearson([1, 1, 1, 1], [1, 2, 3, 4]))


def test_effective_n_shrinks_for_persistent_series():
    t = np.arange(40.0)
    x, y = np.sin(t / 6), np.sin(t / 6 + 0.3)
    assert C.effective_n(x, y) < 20
    rng = np.random.default_rng(5)
    assert C.effective_n(rng.normal(size=40), rng.normal(size=40)) > 25


def test_block_bootstrap_is_deterministic_and_brackets_estimate():
    rng = np.random.default_rng(9)
    x = rng.normal(size=20)
    y = x + 0.5 * rng.normal(size=20)
    a = C.block_bootstrap(x, y, 4, seed=11)
    b = C.block_bootstrap(x, y, 4, seed=11)
    assert a == b
    assert a["boot_pearson_lo"] < C.pearson(x, y) < a["boot_pearson_hi"]


def test_missing_values_are_excluded_not_zero_filled():
    d = qends("2016-03-31", 16)
    v = np.arange(16.0)
    v[[3, 7]] = np.nan
    p, _ = A.make_pairs(obs(d, v), obs(d, np.arange(16.0) * 2), 0, 3)
    assert len(p) == 14 and (p["source_value"] != 0).sum() >= 13


# --------------------------------------------------------------------------- #
# Rolling
# --------------------------------------------------------------------------- #
def test_rolling_window_uses_calendar_span_and_known_targets_only():
    d = qends("2015-03-31", 28)
    p = pd.DataFrame({"source_ref_date": d, "target_ref_date": d, "target_info_date": d,
                      "source_value": np.arange(28.0), "target_value": np.arange(28.0) ** 1.1})
    p.loc[27, "target_info_date"] = T("2022-02-01")             # outcome not known inside 2021
    w = RO.rolling(p, "Q")
    last = w.iloc[-1]
    assert last["window_end"] == T("2021-12-31")
    assert last["n_pairs"] == 11                                # 12-quarter window minus the unknown target
    assert w["n_pairs"].min() >= cfg.ROLLING["Q"]["min_pairs"]
    assert w["window_end"].min() == T("2017-06-30")             # 2015Q1..2017Q2 = first 10 pairs


def test_rolling_summary_classifies_sign_stability():
    win = pd.DataFrame({"window_end": qends("2019-03-31", 5), "pearson": [0.5, 0.6, -0.1, 0.4, 0.3],
                        "spearman": [0.5, 0.5, 0.5, 0.5, 0.5]})
    s = RO.summarize(win, "positive")
    assert s["pearson_sign_reversals"] == 2 and s["pearson_share_expected"] == pytest.approx(0.8)
    assert s["stability"] == "stable_expected"
    assert RO.summarize(win.iloc[:2], "positive")["stability"] == "insufficient_windows"


# --------------------------------------------------------------------------- #
# Regression / incremental information
# --------------------------------------------------------------------------- #
def test_baseline_and_augmented_share_one_sample_and_recover_beta():
    rng = np.random.default_rng(2)
    n = 40
    d = mends("2016-01-31", n + 1)
    x = rng.normal(size=n + 1)
    y = np.zeros(n + 1)
    for i in range(1, n + 1):
        y[i] = 0.4 * y[i - 1] + 0.8 * x[i - 1] + 0.1 * rng.normal()
    r = rel("MM", lags=(0, 1, 2, 3, 6), prior=1)
    rows = INC.regressions(r, obs(d, x, 0), obs(d, y, 0), "equal_weighted", "v", [1], {})
    b = next(x for x in rows if x["model"] == "baseline")
    a = next(x for x in rows if x["model"] == "augmented")
    assert a["n_obs"] == b["n_obs"]
    assert a["coef_source"] == pytest.approx(0.8, abs=0.1)
    assert a["incremental_adj_r2"] > 0.3 and a["inference"] == "hac"


def test_quarterly_model_above_regressor_cap_withholds_inference():
    rng = np.random.default_rng(4)
    d = qends("2015-03-31", 28)
    x, y = rng.normal(size=28), rng.normal(size=28)
    rows = INC.regressions(rel(), obs(d, x), obs(d, y), "equal_weighted", "v", [1], {})
    dist = next(r for r in rows if r["model"] == "distributed")
    assert dist["inference"] == "withheld_exceeds_quarterly_regressor_cap" and "p_source" not in dist
    aug = next(r for r in rows if r["model"] == "augmented")
    assert aug["inference"] == "hac_indicative_small_sample"


def test_chronological_trains_only_on_targets_known_at_origin(ar_series):
    x, y = ar_series
    summ, fc = INC.chronological(rel(prior=2), x, y, "equal_weighted", "v", 2)
    assert summ["n_forecasts"] > 0
    assert (fc["n_train"] >= cfg.MIN_TRAIN["Q"]).all()
    assert (fc["target_ref_date"] <= cfg.ANALYSIS_END).all()
    assert summ["mae_improvement"] > 0                          # X genuinely leads Y by 2


# --------------------------------------------------------------------------- #
# Mechanical dependence
# --------------------------------------------------------------------------- #
def test_mechanical_diagnostics_detect_own_leg_dependence():
    rng = np.random.default_rng(6)
    n = 28
    d = qends("2015-03-31", n)
    a = rng.normal(size=n)
    b = np.cumsum(rng.normal(size=n)) * 0.5                     # persistent target leg
    s = obs(d, a - b, comps=(a, b))
    y = obs(d, np.r_[b[1:], np.nan] + 0.05 * rng.normal(size=n))   # target(t+1) ~ B(t)
    r = rel(mechanical_dependence={"level": "high", "description": ""}, component_comparison={"components": []},
            source={"level": "cross_subsector", "subsector": "src_sub", "signal": "s"})
    rows = MD.analyse(r, s, y.dropna(subset=["value"]), "equal_weighted", [1])
    row = rows[0]
    assert row["target_own_leg"] == "second"
    assert row["own_leg_explains_imbalance"] is True
    assert row["assessment"].startswith("likely_mechanical")
    assert row["M3_inference"] == "withheld_exceeds_quarterly_regressor_cap"


# --------------------------------------------------------------------------- #
# Aggregation comparison
# --------------------------------------------------------------------------- #
def test_equal_and_market_cap_aggregation_rules():
    c = pd.DataFrame({"month_end": [T("2018-03-31")] * 3, "z": [1.0, 2.0, 4.0],
                      "market_cap_usd": [1.0, 1.0, 2.0]})
    assert A.recompute_values(c, "equal_weighted").iloc[0] == pytest.approx(7 / 3)
    assert A.recompute_values(c, "market_cap_weighted").iloc[0] == pytest.approx((1 + 2 + 8) / 4)
    assert A.recompute_values(c.iloc[:1], "equal_weighted").empty   # below min_contributors


def test_aggregation_comparison_uses_common_dates():
    d = qends("2016-03-31", 16)
    rng = np.random.default_rng(8)
    pe = pd.DataFrame({"source_ref_date": d, "source_value": rng.normal(size=16), "target_value": rng.normal(size=16)})
    pm = pe.iloc[2:].copy()
    rows = AG.compare(rel(), {"equal_weighted": pe, "market_cap_weighted": pm})
    assert all(r["n_common"] == 14 for r in rows)


# --------------------------------------------------------------------------- #
# Multiple testing / Granger / evidence
# --------------------------------------------------------------------------- #
def test_bh_and_holm_match_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = pd.Series([0.001, 0.02, 0.03, 0.2, np.nan, 0.5])
    ok = p.dropna()
    assert np.allclose(D.bh(p).dropna(), multipletests(ok, method="fdr_bh")[1])
    assert np.allclose(D.holm(p).dropna(), multipletests(ok, method="holm")[1])
    assert np.isnan(D.bh(p).iloc[4])


def test_granger_is_skipped_for_quarterly_relationships():
    out = D.granger(rel(), obs(qends("2015-03-31", 28), np.arange(28.0)), obs(qends("2015-03-31", 28),
                                                                             np.arange(28.0)), "equal_weighted")
    assert out[0]["status"] == "skipped" and "40" in out[0]["skip_reason"]


def test_evidence_classes():
    base = {"expected_direction": "positive", "prior_lag_eligible": True, "prior_lag_pearson": 0.7,
            "prior_lag_boot_lo": 0.3, "prior_lag_boot_hi": 0.9, "q_confirmatory_bh": 0.05,
            "rolling_stability": "stable_expected", "economic_prior_lag": 1, "augmented_source_direction": "positive",
            "incremental_adj_r2": 0.05, "mechanical_level": "none"}
    assert D.evidence(base)[0] == "supported"
    assert D.evidence({**base, "q_confirmatory_bh": 0.4})[0] == "inconclusive"
    assert D.evidence({**base, "prior_lag_pearson": -0.7, "prior_lag_boot_lo": -0.9,
                       "prior_lag_boot_hi": -0.3})[0] == "contradicted"
    assert D.evidence({**base, "prior_lag_eligible": False})[0] == "insufficient_data"
    assert D.evidence({**base, "mechanical_level": "high", "component_comparison": True,
                       "imbalance_beats_components": False})[0] == "inconclusive"


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def test_registry_structure():
    reg = cfg.load_registry()
    rels = reg["relationships"]
    assert len(rels) == 52 and len({r["id"] for r in rels}) == 52
    cats = pd.Series([r["category"] for r in rels]).value_counts().to_dict()
    assert cats == {"cross_subsector_imbalance": 19, "within_subsector": 13, "supply_capacity_transmission": 11,
                    "demand_transmission": 9}
    assert sum(r["priority"] == "core" for r in rels) == 14
    for r in rels:
        assert r["economic_prior_lag"] in r["candidate_lags"]
        assert r["frequency_alignment"] in cfg.ALIGNMENT
        assert r["controls"][0] == "target_own_lag"
    assert not any("foundries_to_packaging" in r["source_signal"] for r in rels)
    ids = {r["id"]: r for r in rels}
    assert ids["TR-X02"]["source_variant"] == "standardized" and ids["TR-X11"]["source_variant"] == "standardized"
    assert {d["input"] for d in ids["TR-X09"]["input_dependencies"]} == {"foundries.inventory_growth_yoy"}


def test_registry_parameters_are_read_not_redefined():
    assert cfg.MIN_PAIRS == {"Q": 12, "M": 36}
    assert cfg.ROLLING["Q"] == {"window": 12, "min_pairs": 10} and cfg.ROLLING["M"] == {"window": 36, "min_pairs": 30}
    assert cfg.FDR_Q == 0.10 and cfg.BLOCK == {"Q": 4, "M": 6} and cfg.BOOT_DRAWS == 2000
    assert cfg.PRECEDENCE_THRESHOLD == 0.5 and cfg.GRANGER_MIN_OBS == 40
    assert cfg.hac_bandwidth(16, 1) == 2 and cfg.hac_bandwidth(16, 4) == 3


# --------------------------------------------------------------------------- #
# Documents: researcher content preserved
# --------------------------------------------------------------------------- #
def test_researcher_blocks_and_decisions_are_preserved(tmp_path):
    text = ("x\n<!-- researcher-notes:TR-W02 -->\nMy reasoning.\n<!-- /researcher-notes:TR-W02 -->\n"
            "<!-- decision:TR-W02 -->\n- [x] Retain\n- [ ] Deprioritize\n<!-- /decision:TR-W02 -->\n")
    (tmp_path / "within_subsector.md").write_text(text)
    blocks = DOC.existing_blocks(tmp_path)
    assert blocks[("researcher-notes", "TR-W02")] == "My reasoning."
    assert DOC.decisions_from_blocks(blocks) == {"TR-W02": "Retain"}
    assert "My reasoning." in DOC._block("researcher-notes", "TR-W02", blocks, DOC.BLANK_NOTES)
    assert DOC._block("decision", "TR-W05", blocks, DOC.BLANK_DECISION).count("[ ]") == 2
