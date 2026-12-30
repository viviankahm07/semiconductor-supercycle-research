"""Evaluation, IC, backtest, model comparison and runner-safety tests (synthetic data only)."""
import argparse
import json

import numpy as np
import pandas as pd
import pytest

from conftest import SUBS
from forecasting import backtesting as BT
from forecasting import bayesian_logistic as BL
from forecasting import config as cfg
from forecasting import evaluation as E
from forecasting import model_comparison as MC
from forecasting import model_config as mc
from forecasting import run_model_estimation as RME
from forecasting import run_out_of_sample as ROOS
from test_forecasting_models import FEATS, TINY, _master_from, make_dataset


# --------------------------------------------------------------------------- #
# Probability metrics
# --------------------------------------------------------------------------- #
def test_brier_log_loss_accuracy_and_auc_known_values():
    y, p = [1, 0, 1, 0], [0.9, 0.2, 0.6, 0.7]
    assert E.brier_score(y, p) == pytest.approx((0.01 + 0.04 + 0.16 + 0.49) / 4)
    assert E.log_loss(y, p) == pytest.approx(-(np.log(0.9) + np.log(0.8) + np.log(0.6) + np.log(0.3)) / 4)
    assert E.accuracy(y, p) == pytest.approx(0.75)
    assert E.roc_auc(y, p) == pytest.approx(0.75)                       # 3 of 4 positive-negative pairs ordered
    assert E.brier_score(y, [0.5] * 4) == pytest.approx(0.25)
    assert E.log_loss(y, [0.5] * 4) == pytest.approx(np.log(2))
    assert E.accuracy([1, 0], [0.5, 0.5]) == pytest.approx(0.5)         # 0.5 is not a positive call
    assert E.roc_auc([1, 0, 1, 0], [0.5] * 4) == pytest.approx(0.5)     # ties get average ranks
    assert np.isfinite(E.log_loss([1, 0], [0.0, 1.0]))                  # clipped, not infinite
    assert E.log_loss([1], [0.0]) == pytest.approx(-np.log(mc.EVAL["probability_clip"]))


def test_single_class_subsets_are_reported_not_crashed():
    m = E.probability_metrics([1, 1, 1], [0.6, 0.7, 0.4])
    assert m["single_class"] and np.isnan(m["roc_auc"]) and "single-class" in m["note"]
    assert m["brier_score"] == pytest.approx((0.16 + 0.09 + 0.36) / 3)
    assert not E.probability_metrics([1, 0], [0.6, 0.4])["single_class"]


def test_calibration_bins_partition_every_forecast():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.0, 0.19, 0.2, 0.55, 1.0, 0.95])
    t = E.calibration_table(y, p)
    assert t["n"].tolist() == [2, 1, 1, 0, 2] and t["n"].sum() == len(y)
    assert t.loc[0, "observed_frequency"] == 0 and t.loc[4, "observed_frequency"] == pytest.approx(0.5)
    assert t.loc[4, "mean_probability"] == pytest.approx(0.975) and np.isnan(t.loc[3, "observed_frequency"])


# --------------------------------------------------------------------------- #
# Information coefficient
# --------------------------------------------------------------------------- #
def _forecasts(dates, probs_by_date, rets_by_date, model="m"):
    rows = []
    for t, p, r in zip(dates, probs_by_date, rets_by_date):
        for s, pi, ri in zip(SUBS, p, r):
            rows.append({"model": model, "subsector": s, "month_end": t, "probability_mean": pi,
                         "forward_relative_return_3m": ri, "outperformance_target": int(ri > 0)})
    return pd.DataFrame(rows)


def test_ic_is_a_per_date_rank_correlation_and_icir_is_mean_over_sd():
    dates = pd.date_range("2022-01-31", periods=4, freq="ME")
    up, down = [0.1, 0.2, 0.3, 0.4, 0.5], [0.5, 0.4, 0.3, 0.2, 0.1]
    rets = [-0.02, -0.01, 0.0, 0.01, 0.5]                               # the outlier does not move a rank IC
    df = _forecasts(dates, [up, down, up, [0.3] * 5], [rets] * 4)
    df = df[~((df["month_end"] == dates[2]) & df["subsector"].isin(SUBS[:2]))]   # 3 subsectors only
    ic = E.ic_by_date(df)
    assert ic["ic_spearman"].iloc[0] == pytest.approx(1.0) and ic["ic_spearman"].iloc[1] == pytest.approx(-1.0)
    assert ic["ic_pearson"].iloc[0] < 1.0
    assert ic["valid"].tolist() == [True, True, False, False]
    assert ic["reason"].tolist()[2:] == ["fewer_than_4_subsectors", "constant_forecasts"]
    s = E.ic_summary(ic)
    assert (s["n_forecast_dates"], s["n_valid_ic_dates"]) == (4, 2)
    assert s["mean_ic"] == pytest.approx(0.0) and s["pct_positive_ic"] == pytest.approx(0.5)
    v = pd.DataFrame({"ic_spearman": [0.5, 0.1, 0.3], "ic_pearson": [0.4, 0.2, 0.3], "valid": True})
    s = E.ic_summary(v)
    assert s["mean_ic"] == pytest.approx(0.3) and s["std_ic"] == pytest.approx(0.2)
    assert s["icir"] == pytest.approx(1.5) and s["pct_positive_ic"] == 1.0


def test_bootstrap_resamples_whole_dates_in_blocks():
    dates = pd.date_range("2022-01-31", periods=12, freq="ME")
    res = E.block_bootstrap_dates(np.repeat(dates, 5), n_resamples=50, block=3, seed=1)
    u = np.sort(dates.to_numpy())
    pos = {d: i for i, d in enumerate(u)}
    for r in res:
        assert len(r) == 12 and set(r) <= set(u)
        idx = [pos[d] for d in r]
        for b in range(0, 12, 3):                                       # consecutive dates inside each block (circular)
            assert [(idx[b] + k) % 12 for k in range(3)] == idx[b:b + 3]
    again = E.block_bootstrap_dates(np.repeat(dates, 5), n_resamples=50, block=3, seed=1)
    assert all(np.array_equal(a, b) for a, b in zip(res, again))
    rng = np.random.default_rng(0)
    df = _forecasts(dates, rng.random((12, 5)), rng.normal(size=(12, 5)))
    seen = []

    def stat(g):                                                        # every resample keeps complete cross-sections
        seen.append(g.groupby("month_end").size().tolist())
        return E.brier_score(g["outperformance_target"], g["probability_mean"])

    bi = E.bootstrap_interval(df, stat, n_resamples=40, block=3, seed=2)
    assert all(x == [5] * 12 for x in seen) and bi["n_valid_resamples"] == 40
    assert bi["low"] <= E.brier_score(df["outperformance_target"], df["probability_mean"]) + 0.2 and bi["low"] < bi["high"]


def test_nonoverlapping_phases_use_every_third_month():
    dates = pd.date_range("2022-01-31", periods=9, freq="ME")
    df = _forecasts(dates, [[0.5] * 5] * 9, [[0.1] * 5] * 9)
    ph = E.nonoverlapping_phases(df, lambda g: sorted(g["month_end"].dt.month.unique().tolist()))
    assert [p["n_dates"] for p in ph] == [3, 3, 3]
    assert sorted(p["value"] for p in ph) == [[1, 4, 7], [2, 5, 8], [3, 6, 9]]


# --------------------------------------------------------------------------- #
# Portfolio construction and backtest
# --------------------------------------------------------------------------- #
def _returns(dates, by_sub, status=None):
    rows = []
    for i, t in enumerate(dates):
        for s in SUBS:
            rows.append({"subsector": s, "formation_date": t, "subsector_return": by_sub[s][i],
                         "return_status": (status or {}).get((s, i), "complete"),
                         "execution_start_min": t + pd.Timedelta(days=1), "execution_end_max": t + pd.Timedelta(days=31)})
    sr = pd.DataFrame(rows)
    ok = sr.groupby("formation_date")["return_status"].apply(lambda x: (x == "complete").all())
    bm = sr.groupby("formation_date")["subsector_return"].mean().rename("benchmark_return").reset_index()
    bm["return_status"] = np.where(bm["formation_date"].map(ok), "complete", "incomplete")
    return sr, bm


def _pred(dates, probs, model="m"):
    return pd.DataFrame([{"model": model, "subsector": s, "month_end": t, "probability_mean": p}
                         for t, row in zip(dates, probs) for s, p in zip(SUBS, row)])


def test_top_two_selection_and_deterministic_tie_break():
    p = pd.Series([0.2, 0.9, 0.6, 0.6, 0.1], index=SUBS)
    assert BT.select(p, 2, SUBS) == ["memory", "foundries"]             # tie on 0.6: fixed subsector order decides
    assert BT.select(p, 2, SUBS[::-1]) == ["memory", "packaging_testing"]
    assert BT.select(pd.Series(0.5, index=SUBS), 2, SUBS) == SUBS[:2]


def test_backtest_weights_returns_turnover_and_costs():
    dates = pd.date_range("2022-01-31", periods=3, freq="ME")
    rets = {"chip_design": [0.10, 0.00, 0.02], "memory": [0.20, -0.10, 0.04], "foundries": [0.00, 0.05, 0.06],
            "packaging_testing": [-0.05, 0.03, 0.08], "equipment": [0.05, 0.02, 0.10]}
    sr, bm = _returns(dates, rets)
    probs = [[0.9, 0.8, 0.1, 0.2, 0.3],                                 # chip_design + memory
             [0.9, 0.1, 0.8, 0.2, 0.3],                                 # chip_design + foundries: half the book trades
             [0.1, 0.2, 0.3, 0.9, 0.8]]                                 # packaging + equipment: all of it trades
    m, w = BT.run_backtest(_pred(dates, probs), sr, bm, cost_bps=[0, 10, 25])
    assert m["selected"].tolist() == ["chip_design;memory", "chip_design;foundries", "packaging_testing;equipment"]
    assert m["portfolio_return"].tolist() == pytest.approx([0.15, 0.025, 0.09])
    assert m["benchmark_return"].tolist() == pytest.approx([0.06, 0.0, 0.06])
    assert m["active_return"].tolist() == pytest.approx([0.09, 0.025, 0.03])
    assert m["turnover_one_way"].tolist() == pytest.approx([1.0, 0.5, 1.0])
    assert m["notional_traded"].tolist() == pytest.approx([1.0, 1.0, 2.0])   # buys + sells; first month is the initial buy
    assert m["portfolio_return_net_0bps"].tolist() == pytest.approx(m["portfolio_return"].tolist())
    assert m["portfolio_return_net_10bps"].tolist() == pytest.approx([0.15 - 0.001, 0.025 - 0.001, 0.09 - 0.002])
    assert m["portfolio_return_net_25bps"].iloc[2] == pytest.approx(0.09 - 0.005)
    assert (m["execution_start"] > m["formation_date"]).all()           # traded after the forecast date
    g = w[w["formation_date"] == dates[1]].set_index("subsector")
    assert g["weight"].to_dict() == {"chip_design": 0.5, "memory": 0.0, "foundries": 0.5, "packaging_testing": 0.0, "equipment": 0.0}
    assert g.loc["memory", "previous_weight"] == 0.5
    assert w.groupby("formation_date")["weight"].sum().tolist() == pytest.approx([1.0] * 3)


def test_backtest_requires_complete_forecasts_and_realised_returns():
    dates = pd.date_range("2022-01-31", periods=3, freq="ME")
    rets = {s: [0.01, 0.02, 0.03] for s in SUBS}
    sr, bm = _returns(dates, rets, status={("memory", 2): "window_beyond_data_end"})
    pred = _pred(dates, [[0.9, 0.8, 0.1, 0.2, 0.3]] * 3)
    pred = pred[~((pred["month_end"] == dates[1]) & (pred["subsector"] == "equipment"))]
    m, _ = BT.run_backtest(pred, sr, bm)
    assert m["status"].tolist() == ["ok", "incomplete_forecast_coverage", "missing_constituent_return:memory"]
    assert m["portfolio_return"].notna().tolist() == [True, False, False]
    s = BT.performance_metrics(m)
    assert (s["n_months"], s["n_months_skipped"]) == (1, 2)


def test_monthly_compounding_information_ratio_and_drawdown():
    assert BT.compound([0.10, -0.10, 0.05]) == pytest.approx(1.1 * 0.9 * 1.05 - 1)
    assert BT.max_drawdown([0.10, -0.20, 0.05, -0.10]) == pytest.approx(0.8 * 1.05 * 0.9 - 1)
    assert BT.max_drawdown([0.01, 0.02]) == 0.0
    assert BT.max_drawdown([-0.5]) == pytest.approx(-0.5)               # a loss in the first month counts
    a = np.array([0.02, -0.01, 0.03, 0.00])
    assert BT.information_ratio(a) == pytest.approx(a.mean() / a.std(ddof=1))
    assert np.isnan(BT.information_ratio([0.01, 0.01]))
    dates = pd.date_range("2022-01-31", periods=4, freq="ME")
    port, bench = np.array([0.04, -0.02, 0.05, 0.01]), np.array([0.02, -0.01, 0.02, 0.01])
    m = pd.DataFrame({"formation_date": dates, "status": "ok", "portfolio_return": port, "benchmark_return": bench,
                      "turnover_one_way": [1.0, 0.5, 0.0, 0.5], "notional_traded": [1.0, 1.0, 0.0, 1.0]})
    for c in (0, 25):
        m[f"portfolio_return_net_{c}bps"] = m["portfolio_return"] - m["notional_traded"] * c / 1e4
    s = BT.performance_metrics(m, 0)
    act = port - bench
    assert s["cumulative_return"] == pytest.approx(np.prod(1 + port) - 1)
    assert s["relative_wealth"] == pytest.approx(np.prod(1 + port) / np.prod(1 + bench))
    assert s["annualized_return"] == pytest.approx(np.prod(1 + port) ** (12 / 4) - 1)
    assert s["annualized_volatility"] == pytest.approx(port.std(ddof=1) * np.sqrt(12))
    assert s["mean_active_return"] == pytest.approx(act.mean()) and s["tracking_error"] == pytest.approx(act.std(ddof=1))
    assert s["information_ratio"] == pytest.approx(act.mean() / act.std(ddof=1))
    assert s["information_ratio_annualized"] == pytest.approx(np.sqrt(12) * s["information_ratio"])
    assert s["max_drawdown"] == pytest.approx(-0.02)
    assert s["mean_turnover_one_way"] == pytest.approx(0.5)
    assert s["mean_turnover_one_way_ex_initial"] == pytest.approx(1 / 3)
    net = BT.performance_metrics(m, 25)
    assert net["cumulative_return"] < s["cumulative_return"]
    assert net["mean_active_return"] == pytest.approx(act.mean() - 0.0025 * 3 / 4)
    assert BT.backtest_summary(m, [0, 25])["transaction_cost_bps"].tolist() == [0, 25]


# --------------------------------------------------------------------------- #
# Model comparison on identical rows
# --------------------------------------------------------------------------- #
def test_models_are_compared_on_their_common_rows_only():
    dates = pd.date_range("2022-01-31", periods=6, freq="ME")
    rng = np.random.default_rng(3)
    rets = rng.normal(size=(6, 5))
    a = _forecasts(dates, rng.random((6, 5)), rets, "traditional")
    b = _forecasts(dates, rng.random((6, 5)), rets, "model_1")
    b = b[~((b["month_end"] == dates[0]) | ((b["month_end"] == dates[1]) & (b["subsector"] == "memory")))]
    pred = pd.concat([a, b], ignore_index=True)
    common = MC.common_rows(pred, ["traditional", "model_1"])
    ka = set(map(tuple, common[common["model"] == "traditional"][["subsector", "month_end"]].to_numpy()))
    kb = set(map(tuple, common[common["model"] == "model_1"][["subsector", "month_end"]].to_numpy()))
    assert ka == kb and len(ka) == 24
    t = MC.compare(pred, ["traditional", "model_1"], "x", bootstrap=False).set_index("model")
    assert t["own_rows"].to_dict() == {"traditional": 30, "model_1": 24}
    assert t["common_rows"].tolist() == [24, 24] and t["common_dates"].tolist() == [5, 5]
    ca, cb = common[common["model"] == "traditional"], common[common["model"] == "model_1"]
    ba = E.brier_score(ca["outperformance_target"], ca["probability_mean"])
    bb = E.brier_score(cb["outperformance_target"], cb["probability_mean"])
    assert t.loc["traditional", "brier_score"] == pytest.approx(ba) and t.loc["model_1", "brier_score"] == pytest.approx(bb)
    assert t.loc["model_1", "reference_model"] == "traditional"
    assert t.loc["model_1", "delta_brier"] == pytest.approx(bb - ba)
    assert MC.common_rows(pred, ["traditional", "model_9"]).empty
    assert MC.ordered({"model_2", "naive", "traditional"}, ["naive", "traditional", "model_1", "model_2"]) == ["naive", "traditional", "model_2"]


# --------------------------------------------------------------------------- #
# Runner safety: dry runs, development runs, testing approval
# --------------------------------------------------------------------------- #
def _snapshot():
    out = {}
    for base in (cfg.OUT_DIR, cfg.DOC_DIR):
        for p in base.rglob("*"):
            if p.is_file():
                st = p.stat()
                out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out


def test_estimation_dry_run_writes_nothing(capsys):
    if not mc.DATASET_RUN_METADATA.exists():
        pytest.skip("dataset-stage outputs not available")
    before = _snapshot()
    code = RME.main(["--dry-run"])
    assert code == 0 and _snapshot() == before
    out = capsys.readouterr().out
    assert "nothing sampled, nothing written" in out and "common_primary__model_3" in out


def test_partial_and_development_runs_never_target_consolidated_outputs():
    ns = lambda **k: argparse.Namespace(**{"model": None, "skip_validation": False, **k})  # noqa: E731
    prod = dict(mc.PRODUCTION_SAMPLER)
    assert RME.run_tag(ns(), prod) is None                              # only this writes consolidated outputs
    assert RME.run_tag(ns(model=["model_1"]), prod) == "model_1"
    assert RME.run_tag(ns(skip_validation=True), prod) == "novalidation"
    assert RME.run_tag(ns(), {**prod, "draws": 300}) is not None
    assert RME.run_tag(ns(), {**prod, "target_accept": 0.95}) is not None
    assert cfg.OUT_DIR in mc.DEV_DIR.parents and mc.DEV_DIR.name == "dev_runs"
    ignored = {x.strip() for x in cfg.GITIGNORE.read_text().splitlines()}
    assert "data/forecasting/" in ignored and "project-notes/forecasting-analysis/figures/" in ignored


@pytest.fixture
def no_testing_data(monkeypatch):
    """Any attempt to read or build testing-period data fails the test."""
    def boom(*a, **k):
        raise AssertionError("testing-period data must not be read")
    monkeypatch.setattr(ROOS, "load_testing_inputs", boom)
    monkeypatch.setattr(ROOS, "build_testing", boom)


def test_out_of_sample_refuses_without_explicit_approval(no_testing_data, capsys):
    before = _snapshot()
    assert ROOS.main([]) == ROOS.EXIT_REFUSED
    assert "--approve-testing" in capsys.readouterr().out
    assert ROOS.main(["--dry-run"]) in (0, ROOS.EXIT_NOT_READY)        # checks saved models only
    assert _snapshot() == before
    assert ROOS.APPROVAL_FLAG == "--approve-testing"


def test_out_of_sample_refuses_models_that_are_not_ready(no_testing_data, monkeypatch, capsys):
    monkeypatch.setattr(ROOS, "preflight", lambda **k: (["common_primary__model_3: did not pass the convergence screen"], {}))
    before = _snapshot()
    assert ROOS.main(["--approve-testing"]) == ROOS.EXIT_NOT_READY
    assert "not ready" in capsys.readouterr().out and _snapshot() == before


@pytest.fixture(scope="module")
def saved_models(tmp_path_factory):
    """A tiny synthetic estimation run saved in the production layout."""
    root = tmp_path_factory.mktemp("run")
    df = make_dataset(start="2018-01-31", months=40)
    fits = {}
    for model, fid in ROOS.required_fits().items():
        feats = FEATS[:2] if model == "traditional" else FEATS
        scaler = BL.fit_scaler(df, feats)
        design = BL.build_design(df, feats, scaler)
        idata, *_ = BL.sample_posterior(design, mc.PRIORS, TINY, 5)
        b = BL.make_bundle(fid, model, fid.split("__")[0], design, scaler, df, mc.PRIORS, TINY, 5)
        fits[fid] = BL.save_fit(b, idata, root / "models", root / "posteriors")
    from forecasting import baselines as B
    B.beta_bernoulli_fit(df).assign(sample="common_primary").to_csv(root / "models" / "beta_bernoulli_posterior.csv", index=False)
    meta = {"consolidated_run": True, "production_settings": True, "run_utc": "synthetic",
            "readiness": {"ready_for_out_of_sample_testing": True, "checks": {}},
            "fits": {fid: {"convergence_passed": True, "posterior_sha256": b["posterior_sha256"]} for fid, b in fits.items()}}
    (root / "diagnostics").mkdir()
    (root / "diagnostics" / mc.RUN_METADATA).write_text(json.dumps(meta))
    return root, df, meta


def test_preflight_requires_converged_production_fits_with_intact_posteriors(saved_models, tmp_path):
    root, _, meta = saved_models
    assert ROOS.preflight(root)[0] == []
    assert "no estimation run found" in ROOS.preflight(tmp_path)[0][0]
    import shutil
    work = tmp_path / "copy"
    shutil.copytree(root, work)
    mf = work / "diagnostics" / mc.RUN_METADATA

    def problems(**change):
        m = json.loads(json.dumps(meta))
        for k, v in change.items():
            if k == "fit":
                m["fits"]["common_primary__model_2"].update(v)
            elif k == "ready":
                m["readiness"]["ready_for_out_of_sample_testing"] = v
            else:
                m[k] = v
        mf.write_text(json.dumps(m))
        return " | ".join(ROOS.preflight(work)[0])

    assert "development run" in problems(consolidated_run=False)
    assert "production sampler" in problems(production_settings=False)
    assert "not marked ready" in problems(ready=False)
    assert "common_primary__model_2: did not pass the convergence screen" in problems(fit={"convergence_passed": False})
    assert problems() == ""
    nc = work / "posteriors" / "common_primary__model_1.nc"
    nc.write_bytes(nc.read_bytes() + b"x")
    assert "common_primary__model_1: posterior file differs" in problems()
    nc.unlink()
    assert "common_primary__model_1: posterior file missing" in problems()


def _synthetic_testing_build(train):
    """Analysis rows (as saved) plus 2022 testing rows, with targets and monthly returns."""
    new = make_dataset(start="2022-01-31", months=10, seed=4)
    full = pd.concat([train, new], ignore_index=True)
    master = _master_from(full, FEATS)
    master.loc[(master["subsector"] == "equipment") & (master["month_end"] == "2022-03-31"),
               ["customer_capex_revision", "customer_capex_revision__status"]] = [np.nan, "missing"]
    tg = full[["subsector", "month_end", "label_available_date", "forward_relative_return_3m", "outperformance_target"]].copy()
    tg["label_eligible"] = tg["month_end"] <= "2022-07-31"              # last three windows not yet realised
    tg["missing_label_reason"] = np.where(tg["label_eligible"], "", "window_beyond_data_end")
    dates = pd.DatetimeIndex(sorted(new["month_end"].unique()))
    rng = np.random.default_rng(8)
    sr, bm = _returns(dates, {s: rng.normal(0.01, 0.05, len(dates)) for s in SUBS},
                      status={(s, len(dates) - 1): "window_beyond_data_end" for s in SUBS})
    return {"master": master, "targets": tg, "subsector_returns": sr, "benchmark": bm}, new


def test_testing_pipeline_end_to_end_on_synthetic_data(saved_models, tmp_path, monkeypatch):
    root, train, _ = saved_models
    monkeypatch.setitem(mc.EVAL["bootstrap"], "n_resamples", 60)       # speed only
    built, new = _synthetic_testing_build(train)
    fits = ROOS.load_models(root)
    hashes = {p.name: p.read_bytes() for p in (root / "posteriors").glob("*.nc")}
    order = []
    res = ROOS.run_testing(built["master"], built["targets"], built["subsector_returns"], built["benchmark"], fits,
                           ROOS.load_beta_posterior(root),
                           on_forecasts=lambda p, b: order.append((len(p), set(p.columns) & set(ROOS.PR.OUTCOME_COLS))))
    pred = res["predictions"]
    assert order == [(len(pred), set())]                                # forecasts existed before any outcome was read
    assert pred["month_end"].min() == pd.Timestamp("2022-01-31")        # analysis rows are never forecast here
    assert set(pred["model"]) == {"naive", "beta_bernoulli", "traditional", "model_1", "model_2", "model_3", "model_3_s11_extension"}
    n = pred.groupby("model").size()
    assert n["naive"] == n["traditional"] == 50 and n["model_3"] == 49  # one row lacks an applicable feature
    assert len(res["not_possible"]) == 4 and set(res["not_possible"]["missing_features"]) == {"customer_capex_revision"}
    assert len(res["resolved"]) + len(res["unresolved"]) == len(pred)
    assert res["resolved"]["month_end"].max() == pd.Timestamp("2022-07-31")
    assert res["unresolved"]["month_end"].min() == pd.Timestamp("2022-08-31")
    comp = res["evaluation"]["comparison"]
    prim = comp[comp["comparison"] == "testing_primary_common"]
    assert prim["model"].tolist() == ROOS.MODEL_ORDER and prim["common_rows"].nunique() == 1
    assert prim["common_rows"].iloc[0] == 34                            # 7 resolved months x 5 minus the incomplete row
    assert prim.set_index("model").loc["naive", "brier_score"] == pytest.approx(0.25)
    assert set(comp["comparison"]) == {"testing_primary_common", "testing_s11_common"}
    assert set(res["evaluation"]["ic_summary"]["model"]) == set(ROOS.MODEL_ORDER)
    assert res["evaluation"]["calibration"].groupby("model")["n"].sum().eq(34).all()
    mo = res["backtest"]["monthly"]
    m3 = mo[mo["model"] == "model_3"].set_index("formation_date")
    assert m3.loc["2022-03-31", "status"] == "incomplete_forecast_coverage"
    assert m3.loc["2022-10-31", "status"].startswith("missing_constituent_return")
    assert (m3["status"] == "ok").sum() == 8
    summ = res["backtest"]["summary"]
    assert set(summ["scope"]) == {"own_months", "common_months"} and set(summ["transaction_cost_bps"]) == {0, 10, 25}
    assert summ[(summ["scope"] == "common_months")]["n_months"].eq(8).all()
    # nothing was refitted or updated
    assert {p.name: p.read_bytes() for p in (root / "posteriors").glob("*.nc")} == hashes
    # outcomes cannot change forecasts: flip every realised outcome and forecast again
    flipped = built["targets"].assign(outperformance_target=lambda d: 1 - d["outperformance_target"],
                                      forward_relative_return_3m=lambda d: -d["forward_relative_return_3m"])
    res2 = ROOS.run_testing(built["master"], flipped, built["subsector_returns"], built["benchmark"], fits,
                            ROOS.load_beta_posterior(root))
    pd.testing.assert_frame_equal(res2["predictions"], pred)

    # the same run through the command, redirected to a temporary output tree
    out = (tmp_path / "data" / "forecasting").resolve()
    (out / "datasets").mkdir(parents=True)
    saved = built["master"][built["master"]["month_end"] <= cfg.ANALYSIS_END]
    saved.to_csv(out / "datasets" / "forecasting_master.csv", index=False)
    monkeypatch.setattr(cfg, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(cfg, "OUT_DIR", out)
    monkeypatch.setattr(cfg, "DOC_DIR", tmp_path.resolve() / "notes")
    monkeypatch.setitem(cfg.SUBDIRS, "datasets", out / "datasets")
    monkeypatch.setattr(mc, "TESTING_DOC_FILE", tmp_path.resolve() / "notes" / "out-of-sample-results.md")
    monkeypatch.setattr(mc, "TESTING_FIG_DIR", tmp_path.resolve() / "notes" / "figures")
    monkeypatch.setattr(ROOS, "check_gitignore", lambda: None)
    monkeypatch.setattr(ROOS, "preflight", lambda **k: ([], {"run_utc": "synthetic"}))
    monkeypatch.setattr(ROOS, "load_models", lambda models=None: fits)
    beta = ROOS.load_beta_posterior(root)
    monkeypatch.setattr(ROOS, "load_beta_posterior", lambda: beta)
    monkeypatch.setattr(ROOS, "load_testing_inputs", lambda: {})
    monkeypatch.setattr(ROOS, "build_testing", lambda data, issues: built)
    for fid in {b["posterior_file"] for b, _, _ in fits.values()}:
        (out / "posteriors").mkdir(exist_ok=True)
        (out / "posteriors" / fid).write_bytes((root / "posteriors" / fid).read_bytes())
    assert ROOS.main(["--approve-testing"]) == 0
    meta = json.loads((out / "diagnostics" / "testing_run_metadata.json").read_text())
    assert meta["posteriors_unchanged"] and meta["point_in_time_check"]["features_changed"] == {}
    assert (meta["n_forecasts"], meta["n_not_possible"]) == (len(pred), 4)
    pd.testing.assert_frame_equal(pd.read_csv(out / "predictions" / "testing_predictions.csv", parse_dates=["month_end", "forecast_date"]),
                                  pred, check_exact=False, rtol=1e-8)
    for f in ("evaluation/testing_model_comparison.csv", "evaluation/testing_ic_summary.csv",
              "evaluation/testing_calibration.csv", "backtests/testing_backtest_monthly.csv",
              "backtests/testing_backtest_summary.csv", "backtests/testing_backtest_weights.csv",
              "predictions/testing_predictions_unresolved.csv"):
        assert (out / f).exists(), f
    doc = mc.TESTING_DOC_FILE.read_text()
    assert "Long-only top-2 backtest" in doc and len(meta["figures"]) == 3
    # a researcher's notes survive a rerun
    mc.TESTING_DOC_FILE.write_text(doc.replace(ROOS.REP.existing_notes(doc), "my interpretation"))
    assert ROOS.main(["--approve-testing", "--no-figures"]) == 0
    assert "my interpretation" in mc.TESTING_DOC_FILE.read_text()


def test_point_in_time_check_catches_analysis_features_that_move(saved_models):
    from signal_engineering.common import Issues
    _, train, _ = saved_models
    built, _ = _synthetic_testing_build(train)
    saved = built["master"][built["master"]["month_end"] <= cfg.ANALYSIS_END].copy()
    issues = Issues()
    r = ROOS.point_in_time_check(built["master"], saved, issues)
    assert r["features_changed"] == {} and not issues.criticals() and r["analysis_rows_compared"] == len(saved)
    moved = built["master"].copy()
    moved.loc[moved["month_end"] == "2020-06-30", "revenue_growth"] += 0.01
    r = ROOS.point_in_time_check(moved, saved, issues)
    assert r["features_changed"] == {"revenue_growth": 5}
    assert [c["check"] for c in issues.criticals()] == ["analysis_features_changed_by_later_data"]
