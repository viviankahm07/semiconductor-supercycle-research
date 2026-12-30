"""Bayesian model, prediction and validation tests on synthetic data (tiny sampler settings)."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit

from conftest import SUBS
from forecasting import baselines as B
from forecasting import bayesian_logistic as BL
from forecasting import chronological_validation as CV
from forecasting import config as cfg
from forecasting import estimation as EST
from forecasting import features as F
from forecasting import model_config as mc
from forecasting import posterior_diagnostics as PD
from forecasting import predict as PR
from forecasting import priors as PRI

TINY = {"chains": 2, "tune": 150, "draws": 150, "target_accept": 0.9, "cores": 1, "max_treedepth": 10}
FEATS = ["momentum_3m", "earnings_yield", "revenue_growth", "customer_capex_revision", "supplier_equipment_growth"]
ONE_SUBSECTOR = {"customer_capex_revision": "equipment", "supplier_equipment_growth": "memory"}


def make_dataset(start="2016-01-31", months=30, feats=FEATS, seed=0, signal=1.5):
    """Complete-case dataset layout: outcomes, design values (inapplicable = 0), audit columns."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in pd.date_range(start, periods=months, freq="ME"):
        for s in SUBS:
            r = {"subsector": s, "month_end": t, "forecast_origin": t, "research_period": "analysis",
                 "label_available_date": t + pd.offsets.MonthEnd(3) + pd.Timedelta(days=2)}
            for f in feats:
                app = ONE_SUBSECTOR.get(f, s) == s
                loc, scale = (5.0, 3.0) if f in cfg.CONTROL_FEATURES else (0.0, 1.0)
                r[f] = rng.normal(loc, scale) if app else 0.0
                r[BL.AUDIT + f] = app
            eta = signal * r["revenue_growth"] if "revenue_growth" in feats else 0.0
            r["outperformance_target"] = int(rng.random() < expit(eta))
            r["forward_relative_return_3m"] = (r["outperformance_target"] - 0.5) * rng.random() * 0.2
            r["label_eligible"] = True
            rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def fitted():
    df = make_dataset()
    scaler = BL.fit_scaler(df, FEATS)
    design = BL.build_design(df, FEATS, scaler)
    idata, runtime, msgs = BL.sample_posterior(design, mc.PRIORS, TINY, 123)
    bundle = BL.make_bundle("synthetic__fit", "synthetic", "synthetic", design, scaler, df, mc.PRIORS, TINY, 123)
    return df, scaler, design, idata, bundle


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def test_beta_bernoulli_posterior_and_predictive_probability():
    train = pd.DataFrame({"subsector": ["memory"] * 10 + ["equipment"] * 4,
                          "outperformance_target": [1] * 3 + [0] * 7 + [1] * 4})
    post = B.beta_bernoulli_fit(train).set_index("subsector")
    m = post.loc["memory"]
    assert (m["n"], m["k"], m["posterior_a"], m["posterior_b"]) == (10, 3, 4, 8)
    assert m["posterior_mean"] == pytest.approx(4 / 12)
    assert m["posterior_predictive_probability"] == pytest.approx((1 + 3) / (2 + 10))
    assert m["ci_low"] == pytest.approx(stats.beta(4, 8).ppf(0.05))
    assert m["ci_high"] == pytest.approx(stats.beta(4, 8).ppf(0.95))
    assert post.loc["equipment", "posterior_mean"] == pytest.approx(5 / 6)
    assert post.loc["foundries", "posterior_mean"] == pytest.approx(0.5)      # no data: the prior mean
    rows = pd.DataFrame({"subsector": ["memory", "equipment"], "month_end": pd.Timestamp("2020-01-31")})
    pred = B.beta_bernoulli_predict(post.reset_index(), rows)
    assert pred["probability_mean"].tolist() == pytest.approx([4 / 12, 5 / 6])
    assert (B.naive_predict(rows)["probability_mean"] == 0.5).all()


# --------------------------------------------------------------------------- #
# Design, indexing and scaling
# --------------------------------------------------------------------------- #
def test_logistic_probabilities_and_intercept_indexing():
    alpha = np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
    beta = np.array([[1.0, -1.0], [0.5, 0.0]])
    X = np.array([[1.0, 2.0], [0.0, 0.0], [3.0, 1.0]])
    idx = np.array([4, 0, 2])
    p = PR.probability_draws(alpha, beta, X, idx)
    assert p.shape == (2, 3)
    assert p[0] == pytest.approx(expit([4 + 1 - 2, 0, 2 + 3 - 1]))
    assert p[1] == pytest.approx(expit([1 + 0.5, 1, 1 + 1.5]))
    # the forecast is the mean over draws, not the sigmoid of the mean coefficients
    s = PR.summarize(p)
    assert s["probability_mean"].tolist() == pytest.approx(p.mean(axis=0))
    assert not np.allclose(s["probability_mean"], expit(alpha.mean(0)[idx] + X @ beta.mean(0)))


def test_design_orders_features_and_subsectors_and_keeps_structural_zeros():
    df = make_dataset(months=4).sample(frac=1, random_state=1)        # shuffled input
    order = ["supplier_equipment_growth", "momentum_3m", "revenue_growth", "earnings_yield"]
    scaler = BL.fit_scaler(df, order)
    d = BL.build_design(df, order, scaler)
    assert d.features == order and d.subsectors == cfg.SUBSECTORS
    assert [cfg.SUBSECTORS[i] for i in d.sub_idx] == d.obs["subsector"].tolist()
    assert d.obs["month_end"].is_monotonic_increasing
    j = order.index("supplier_equipment_growth")
    not_memory = d.obs["subsector"].ne("memory").to_numpy()
    assert (d.X[not_memory, j] == 0).all() and not d.applicable[not_memory, j].any()
    assert (d.X[~not_memory, j] != 0).all()
    raw = df.sort_values(["month_end", "subsector"])["revenue_growth"].to_numpy()
    assert d.X[:, order.index("revenue_growth")] == pytest.approx(raw)   # point-in-time z-scores are not rescaled
    model = BL.build_model(d)
    assert list(model.coords["feature"]) == order and list(model.coords["subsector"]) == cfg.SUBSECTORS
    assert {v.name for v in model.free_RVs} == {"alpha", "beta"}        # five intercepts, no global intercept
    assert model.initial_point()["alpha"].shape == (5,)


def test_design_rejects_missing_values_and_nonzero_inapplicable_cells():
    df = make_dataset(months=3)
    scaler = BL.fit_scaler(df, FEATS)
    bad = df.copy()
    bad.loc[bad["subsector"] == "memory", "revenue_growth"] = np.nan
    with pytest.raises(ValueError, match="applicable-but-missing"):
        BL.build_design(bad, FEATS, scaler)
    bad = df.copy()
    bad.loc[bad["subsector"] == "foundries", "customer_capex_revision"] = 0.3
    with pytest.raises(ValueError, match="inapplicable"):
        BL.build_design(bad, FEATS, scaler)
    with pytest.raises(ValueError, match="scaler"):
        BL.build_design(df, FEATS, None)


def test_scaler_uses_training_rows_only_and_refuses_look_ahead():
    df = make_dataset(months=24)
    cut = pd.Timestamp("2017-01-31")
    train, later = df[df["label_available_date"] <= cut], df[df["month_end"] >= cut]
    s1 = BL.fit_scaler(train, FEATS)
    assert s1.mean["momentum_3m"] == pytest.approx(train["momentum_3m"].mean())
    assert s1.std["earnings_yield"] == pytest.approx(train["earnings_yield"].std(ddof=1))
    wild = later.copy()
    wild[["momentum_3m", "earnings_yield"]] = 1e6                      # later rows cannot move the scaler
    s2 = BL.fit_scaler(pd.concat([train]), FEATS)
    assert s1.to_dict() == s2.to_dict()
    d = BL.build_design(wild, FEATS, s1, origin=wild["month_end"].min(), with_labels=False)
    assert d.X[:, 0] == pytest.approx((1e6 - s1.mean["momentum_3m"]) / s1.std["momentum_3m"])
    full = BL.fit_scaler(df, FEATS)                                    # fitted with later information
    with pytest.raises(ValueError, match="refit"):
        BL.build_design(later, FEATS, full, origin=later["month_end"].min(), with_labels=False)
    assert F.TrainingScaler.from_dict(json.loads(s1.dumps())).to_dict() == s1.to_dict()


# --------------------------------------------------------------------------- #
# Priors
# --------------------------------------------------------------------------- #
def test_prior_predictive_matches_the_configured_priors():
    df = make_dataset(months=12)
    design = BL.build_design(df, FEATS, BL.fit_scaler(df, FEATS))
    a = PRI.sample_prior(design, mc.PRIORS, 1500, 7)
    b = PRI.sample_prior(design, mc.PRIORS, 1500, 7)
    assert a["alpha"].shape == (1500, 5) and a["beta"].shape == (1500, len(FEATS)) and a["p"].shape == (1500, design.n)
    assert np.array_equal(a["p"], b["p"])                              # reproducible from the seed
    assert a["alpha"].std() == pytest.approx(mc.PRIORS.intercept_sd, rel=0.08)
    assert a["beta"].std() == pytest.approx(mc.PRIORS.coefficient_sd, rel=0.08)
    assert abs(a["alpha"].mean()) < 0.06 and abs(a["beta"].mean()) < 0.03   # sign-neutral
    assert a["p"] == pytest.approx(PR.probability_draws(a["alpha"], a["beta"], design.X, design.sub_idx))
    assert set(np.unique(a["y"])) <= {0, 1}
    t = PRI.summarize_prior("f", "m", design, a, mc.PRIORS)
    assert t["group"].tolist() == ["all"] + cfg.SUBSECTORS
    allrow = t.iloc[0]
    assert allrow["share_extreme"] == pytest.approx(((a["p"] < 0.05) | (a["p"] > 0.95)).mean())
    assert 0.4 < allrow["probability_median"] < 0.6
    wide = mc.Priors.from_config({"intercept": {"distribution": "normal", "mean": 0, "sd": 1},
                                   "coefficient": {"distribution": "normal", "mean": 0, "sd": 3}})
    w = PRI.summarize_prior("f", "m", design, PRI.sample_prior(design, wide, 1500, 7), wide)
    assert w.iloc[0]["share_extreme"] > allrow["share_extreme"]


# --------------------------------------------------------------------------- #
# Posterior: estimation, diagnostics, persistence, prediction
# --------------------------------------------------------------------------- #
def test_posterior_recovers_signal_and_has_named_coordinates(fitted):
    df, scaler, design, idata, bundle = fitted
    assert list(idata.posterior["feature"].values) == FEATS
    assert list(idata.posterior["subsector"].values) == cfg.SUBSECTORS
    coef = PD.coefficient_summary(bundle, idata, mc.PRIORS).set_index("parameter")
    assert len(coef) == 5 + len(FEATS)
    r = coef.loc["beta[revenue_growth]"]
    assert r["posterior_mean"] > 0.4 and r["prob_positive"] > 0.99      # true slope 1.5, shrunk by the prior
    assert r["prob_positive"] + r["prob_negative"] == pytest.approx(1.0)
    assert r["ci_low"] < r["posterior_median"] < r["ci_high"]
    assert coef.loc["beta[customer_capex_revision]", "applicable_subsectors"] == "equipment"
    assert bundle["applicable_rows_per_feature"]["supplier_equipment_growth"] == 30
    diag = PD.mcmc_diagnostics("synthetic__fit", idata, TINY)
    assert {"r_hat", "ess_bulk", "ess_tail", "mcse_mean"} <= set(diag.columns)
    screen = PD.convergence_screen(diag, [])
    assert set(screen) >= {"passed", "n_divergences"}
    corr = PD.correlation_matrix(bundle, idata)
    assert corr.shape == (10, 10) and np.allclose(np.diag(corr), 1.0)


def test_convergence_screen_flags_bad_diagnostics_and_warnings(fitted):
    *_, idata, bundle = fitted
    diag = PD.mcmc_diagnostics("synthetic__fit", idata, TINY)
    good = diag.assign(pass_r_hat=True, pass_ess=True, pass_mcse=True, n_divergences=0)
    assert PD.convergence_screen(good, [])["passed"]
    assert not PD.convergence_screen(good.assign(pass_r_hat=False), [])["passed"]
    assert not PD.convergence_screen(good.assign(pass_ess=False), [])["passed"]
    assert not PD.convergence_screen(good.assign(n_divergences=3), [])["passed"]
    assert "3 divergent transitions" in PD.convergence_screen(good.assign(n_divergences=3), [])["reasons"]
    # thresholds come from the config; sampler warnings are kept, never dropped
    assert (diag["pass_r_hat"] == (diag["r_hat"] < mc.CONVERGENCE["rhat_max"])).all()
    assert (diag["pass_ess"] == ((diag["ess_bulk"] >= 400) & (diag["ess_tail"] >= 400))).all()
    assert PD.convergence_screen(good, ["UserWarning: from the sampler"])["notes"] == ["UserWarning: from the sampler"]


def test_same_seed_gives_identical_posterior_draws(fitted):
    df, scaler, design, idata, _ = fitted
    again, *_ = BL.sample_posterior(design, mc.PRIORS, TINY, 123)
    a1, b1 = BL.posterior_arrays(idata)
    a2, b2 = BL.posterior_arrays(again)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)


def test_posterior_saves_and_loads_without_refitting(fitted, tmp_path):
    df, scaler, design, idata, bundle = fitted
    saved = BL.save_fit(bundle, idata, tmp_path / "models", tmp_path / "posteriors")
    assert saved["posterior_file"] == "synthetic__fit.nc" and len(saved["posterior_sha256"]) == 64
    b2, idata2, scaler2 = BL.load_fit("synthetic__fit", tmp_path / "models", tmp_path / "posteriors")
    for x, y in zip(BL.posterior_arrays(idata), BL.posterior_arrays(idata2)):
        assert np.array_equal(x, y)
    assert b2["features"] == FEATS and b2["subsectors"] == cfg.SUBSECTORS
    assert b2["training_observations"] == design.obs_ids()
    assert b2["label_availability_cutoff"] == str(df["label_available_date"].max().date())
    assert scaler2.to_dict() == scaler.to_dict()
    p1 = PR.predict_rows(bundle, idata, scaler, df, PR.IN_SAMPLE, in_sample=True)
    p2 = PR.predict_rows(b2, idata2, scaler2, df, PR.IN_SAMPLE, in_sample=True)
    assert np.allclose(p1["probability_mean"], p2["probability_mean"], atol=1e-12)
    # an alias resolves to the aliased posterior
    (tmp_path / "models" / "other__fit.json").write_text(json.dumps(
        {"fit_id": "other__fit", "model": "synthetic", "sample": "other", "alias_of": "synthetic__fit"}))
    b3, idata3, _ = BL.load_fit("other__fit", tmp_path / "models", tmp_path / "posteriors")
    assert b3["fit_id"] == "other__fit" and b3["posterior_sha256"] == saved["posterior_sha256"]
    # a modified posterior file is refused
    nc = tmp_path / "posteriors" / "synthetic__fit.nc"
    nc.write_bytes(nc.read_bytes() + b"x")
    with pytest.raises(ValueError, match="hash"):
        BL.load_fit("synthetic__fit", tmp_path / "models", tmp_path / "posteriors")


def test_posterior_predictive_probabilities_use_every_draw(fitted):
    df, scaler, design, idata, bundle = fitted
    pred = PR.predict_rows(bundle, idata, scaler, df, PR.IN_SAMPLE, in_sample=True)
    alpha, beta = BL.posterior_arrays(idata)
    assert alpha.shape[0] == TINY["chains"] * TINY["draws"]
    p = expit(alpha[:, design.sub_idx] + beta @ design.X.T)
    assert pred["probability_mean"].to_numpy() == pytest.approx(p.mean(axis=0))
    assert pred["probability_median"].to_numpy() == pytest.approx(np.median(p, axis=0))
    assert pred["probability_p05"].to_numpy() == pytest.approx(np.quantile(p, 0.05, axis=0))
    assert (pred["probability_p05"] <= pred["probability_median"]).all()
    assert (pred["probability_median"] <= pred["probability_p95"]).all()
    assert pred["interval_width"].to_numpy() == pytest.approx(pred["probability_p95"] - pred["probability_p05"])
    assert pred[["subsector", "month_end"]].reset_index(drop=True).equals(design.obs.reset_index(drop=True))
    assert not set(PR.OUTCOME_COLS) & set(pred.columns)
    ppc, fitted_p = PD.posterior_predictive(bundle, idata, design, 5)
    assert fitted_p == pytest.approx(p.mean(axis=0))
    freq = ppc[(ppc["statistic"] == "outperformance_frequency") & (ppc["group"] == "all")].iloc[0]
    assert freq["observed"] == pytest.approx(design.y.mean())
    assert freq["replicated_p05"] <= freq["replicated_mean"] <= freq["replicated_p95"]


def _master_from(df, feats):
    """Master-table layout (values + status + applicable columns) from a dataset frame."""
    m = df[["subsector", "month_end"]].copy()
    for f in feats:
        app = df[BL.AUDIT + f].astype(bool)
        m[f] = df[f].where(app)
        m[f"{f}__status"] = np.where(app, F.OBSERVED, F.INAPPLICABLE)
        m[f"{f}__applicable"] = app
    return m


def test_predict_master_ignores_labels_and_reports_missing_features(fitted):
    df, scaler, design, idata, bundle = fitted
    new = make_dataset(start="2022-01-31", months=4, seed=9)
    m = _master_from(new, FEATS)
    m.loc[(m["subsector"] == "memory") & (m["month_end"] == "2022-02-28"), ["revenue_growth", "revenue_growth__status"]] = [np.nan, F.MISSING]
    a, bad = PR.predict_master(bundle, idata, scaler, m.assign(outperformance_target=1, forward_relative_return_3m=0.5))
    b, _ = PR.predict_master(bundle, idata, scaler, m.assign(outperformance_target=0, forward_relative_return_3m=-9.0))
    assert a.equals(b)                                                  # outcomes cannot influence a forecast
    assert len(a) == 19 and len(bad) == 1
    assert bad.iloc[0]["missing_features"] == "revenue_growth" and not bad.iloc[0]["features_complete"]
    assert (a["prediction_type"] == PR.TESTING).all() and a["features_complete"].all()
    # outcomes are attached afterwards; unrealised windows stay unresolved and carry no outcome
    tg = new[["subsector", "month_end", "outperformance_target", "forward_relative_return_3m", "label_available_date"]].copy()
    tg["label_eligible"] = tg["month_end"] < "2022-04-30"
    resolved, unresolved = PR.match_outcomes(a, tg)
    assert len(resolved) == 14 and len(unresolved) == 5
    assert "outperformance_target" not in unresolved and "forward_relative_return_3m" not in unresolved
    assert resolved["probability_mean"].tolist() == a[a["month_end"] < "2022-04-30"]["probability_mean"].tolist()


# --------------------------------------------------------------------------- #
# Chronological validation
# --------------------------------------------------------------------------- #
SPEC = {"folds": [{"name": "early", "validation_start": "2016-03-31", "validation_end": "2016-06-30"},
                  {"name": "late", "validation_start": "2018-01-31", "validation_end": "2018-06-30"}],
        "requirements": {"min_training_rows": 60, "min_training_dates": 12, "require_both_classes_in_training": True,
                         "require_nonconstant_applicable_features": True,
                         "min_training_rows_per_validated_subsector": 6}}


def test_validation_folds_purge_by_label_availability_and_skip_infeasible_folds():
    df = make_dataset(months=30)
    early, late = CV.plan_folds(df, FEATS, SPEC)
    assert early.status == "skipped" and any("training rows" in r for r in early.reasons)
    assert late.status == "run"
    lo = pd.Timestamp("2018-01-31")
    assert (late.train["label_available_date"] <= lo).all()
    assert late.train["month_end"].max() == pd.Timestamp("2017-09-30")   # Oct-Dec origins are purged: labels not yet known
    assert late.validation["month_end"].min() == lo and late.validation["month_end"].max() == pd.Timestamp("2018-06-30")
    s = late.summary()
    assert s["training_rows"] == len(late.train) and s["validation_rows"] == 30
    # a subsector with too little training history is not validated
    thin = df[~((df["subsector"] == "packaging_testing") & (df["month_end"] < "2017-07-31"))]
    late2 = CV.plan_folds(thin, FEATS, SPEC)[1]
    assert late2.excluded_subsectors == {"packaging_testing": 3}
    assert "packaging_testing" not in set(late2.validation["subsector"]) and late2.status == "run"
    # one-class training labels make the fold infeasible
    one = df.assign(outperformance_target=1)
    assert any("one class" in r for r in CV.plan_folds(one, FEATS, SPEC)[1].reasons)


def test_validation_fold_fits_on_training_rows_and_scores_later_rows(monkeypatch):
    feats = ["momentum_3m", "earnings_yield", "revenue_growth"]
    monkeypatch.setitem(cfg.MODELS, "tiny_model", feats)
    df = make_dataset(months=30, feats=feats)
    fold = CV.plan_folds(df, feats, SPEC)[1]
    seen = []
    pred, records = CV.run_fold(fold, ["tiny_model"], mc.PRIORS, TINY, 1, on_fit=lambda *a: seen.append(a[0]))
    assert seen == ["validation_late__tiny_model"]
    assert set(pred["model"]) == {"naive", "beta_bernoulli", "tiny_model"}
    assert (pred["prediction_type"] == PR.VALIDATION).all()
    assert pred.groupby("model").size().eq(len(fold.validation)).all()   # identical rows for every model
    b = records[0]["bundle"]
    assert b["n_training_rows"] == len(fold.train)
    assert pd.Timestamp(b["label_availability_cutoff"]) <= fold.validation_start
    assert pd.Timestamp(b["scaler"]["information_end"]) <= fold.validation_start
    assert b["scaler"]["mean"]["momentum_3m"] == pytest.approx(fold.train["momentum_3m"].mean())
    assert pred["outperformance_target"].notna().all()
    assert (pred[pred["model"] == "naive"]["probability_mean"] == 0.5).all()


# --------------------------------------------------------------------------- #
# Analysis-period isolation
# --------------------------------------------------------------------------- #
def test_estimation_refuses_datasets_reaching_beyond_the_analysis_period(tmp_path):
    from forecasting import dataset as D
    df = make_dataset(start="2019-01-31", months=30)                    # labels through early 2021: fine
    names = set(D.DATASET_FILES.values()) | {D.COMMON_PRIMARY_FILE, D.COMMON_S11_FILE}
    for n in names:
        df.to_csv(tmp_path / n, index=False)
    assert len(EST.load_datasets(tmp_path)) == len(names)
    late = pd.concat([df, make_dataset(start="2022-01-31", months=2)], ignore_index=True)
    late.to_csv(tmp_path / D.COMMON_PRIMARY_FILE, index=False)
    with pytest.raises(ValueError, match="beyond the analysis period"):
        EST.load_datasets(tmp_path)
    edge = df.copy()
    edge.loc[edge.index[-1], "label_available_date"] = pd.Timestamp("2022-01-04")   # analysis origin, later label
    df.to_csv(tmp_path / D.COMMON_PRIMARY_FILE, index=False)
    edge.to_csv(tmp_path / D.COMMON_S11_FILE, index=False)
    with pytest.raises(ValueError, match="beyond the analysis period"):
        EST.load_datasets(tmp_path)


def test_testing_period_rows_cannot_change_posterior_or_diagnostics(fitted):
    """The fit sees only its training design: whatever testing-period rows exist elsewhere,
    estimation from the analysis rows returns the same draws and diagnostics."""
    df, scaler, design, idata, bundle = fitted
    universe_a = pd.concat([df, make_dataset(start="2022-01-31", months=12, seed=1)], ignore_index=True)
    universe_b = pd.concat([df, make_dataset(start="2022-01-31", months=12, seed=2, signal=-8.0)
                            .assign(momentum_3m=1e5)], ignore_index=True)
    out = []
    for u in (universe_a, universe_b):
        train = u[u["label_available_date"] <= cfg.ANALYSIS_END]
        sc = BL.fit_scaler(train, FEATS)
        d = BL.build_design(train, FEATS, sc)
        fit, *_ = BL.sample_posterior(d, mc.PRIORS, TINY, 123)
        out.append((sc.to_dict(), BL.posterior_arrays(fit), PD.mcmc_diagnostics("f", fit, TINY)))
    assert out[0][0] == out[1][0] == scaler.to_dict()
    for x, y, z in zip(out[0][1], out[1][1], BL.posterior_arrays(idata)):
        assert np.array_equal(x, y) and np.array_equal(x, z)
    pd.testing.assert_frame_equal(out[0][2], out[1][2])


def test_fit_plan_and_seeds_are_deterministic():
    assert mc.fit_id("common_primary", "model_3") == "common_primary__model_3"
    assert mc.fit_seed("common_primary__model_3") == mc.fit_seed("common_primary__model_3")
    assert mc.fit_seed("common_primary__model_3") != mc.fit_seed("common_primary__model_2")
    assert mc.is_production(mc.PRODUCTION_SAMPLER)
    assert not mc.is_production({**mc.PRODUCTION_SAMPLER, "draws": 300})
    assert mc.PRODUCTION_SAMPLER["chains"] == 4 and mc.PRODUCTION_SAMPLER["tune"] == 1000
    assert mc.PRODUCTION_SAMPLER["draws"] == 2000 and mc.PRODUCTION_SAMPLER["target_accept"] == 0.9
    assert (mc.PRIORS.intercept_sd, mc.PRIORS.coefficient_sd) == (1.0, 0.5)
    assert mc.ABLATION_CHAIN == ["traditional", "model_1", "model_2", "model_3"]
    assert "model_3_s11_extension" not in mc.ABLATION_CHAIN
    assert [len(cfg.MODELS[m]) for m in mc.ABLATION_CHAIN + ["model_3_s11_extension"]] == [2, 8, 11, 13, 14]
    for a, b in zip(mc.ABLATION_CHAIN, mc.ABLATION_CHAIN[1:]):          # nested feature sets, registry order
        assert cfg.MODELS[b][:len(cfg.MODELS[a])] == cfg.MODELS[a]
