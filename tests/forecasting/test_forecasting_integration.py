"""Integration tests on the real (analysis-period) inputs. Skipped when the data are absent."""
import numpy as np
import pandas as pd

from forecasting import config as cfg
from forecasting import data_loader as L
from forecasting import dataset as D
from forecasting import diagnostics as G
from forecasting import features as F
from forecasting import pipeline as P

REQUIRED_TARGET_COLS = ["subsector", "month_end", "forecast_origin", "forward_return_start_date",
                        "forward_return_end_date", "label_available_date", "forward_subsector_return_3m",
                        "forward_benchmark_return_3m", "forward_relative_return_3m", "outperformance_target",
                        "label_eligible", "missing_label_reason"]


def test_registry_validates_and_schema(real_run):
    data, res, issues = real_run
    assert not issues.criticals()
    assert list(res["targets"].columns[:2]) == ["subsector", "month_end"]
    assert set(REQUIRED_TARGET_COLS) <= set(res["targets"].columns)
    m = res["master"]
    assert len(m) == 84 * 5 and set(m["subsector"]) == set(cfg.SUBSECTORS)
    assert m["month_end"].min() == pd.Timestamp("2015-01-31") and m["month_end"].max() == pd.Timestamp("2021-12-31")
    for name, model in D.DATASET_FILES.items():
        d = res["datasets"][model]
        feats = cfg.MODELS[name]
        assert set(REQUIRED_TARGET_COLS) <= set(d.columns)
        assert [c for c in d.columns if c in cfg.FEATURE_ORDER] == feats
        assert {c for c in d.columns if "applicable" in c} == {f"audit_applicable__{f}" for f in feats}
        assert d[feats].notna().all().all() and d["label_eligible"].all()
        assert set(d["outperformance_target"].unique()) <= {0, 1}
    assert len(F.feature_schema(res["maps"])) == 14


def test_no_label_uses_testing_period_returns(real_run):
    _, res, _ = real_run
    tg = res["targets"]
    e = tg[tg["label_eligible"]]
    assert (e["label_available_date"] <= cfg.ANALYSIS_END).all()
    assert (e["research_period"] == "analysis").all()
    assert e["month_end"].max() == pd.Timestamp("2021-08-31")
    assert (e["forward_return_start_date"] > e["month_end"]).all()
    assert res["company_returns"]["execution_end"].max() <= cfg.DATA_END


def test_model_samples_nested_and_common_sample(real_run):
    _, res, _ = real_run
    m = res["master"]
    order = cfg.PRIMARY_MODELS
    for a, b in zip(order, order[1:]):
        assert (m[f"eligible__{a}"] | ~m[f"eligible__{b}"]).all()             # b eligible -> a eligible
    assert (m["eligible__common_primary"] == m["eligible__model_3"]).all()
    assert len(res["datasets"][D.COMMON_PRIMARY_FILE]) == int(m["eligible__common_primary"].sum())


def test_source_availability_violation_is_detected(real_run):
    from signal_engineering.common import Issues
    data, res, _ = real_run
    clean = G.pit_checks(res, data, Issues())
    assert (clean["result"] == "pass").all()
    bad = dict(res)
    prov = res["provenance"].copy()
    i = prov.index[prov["status"].eq(F.OBSERVED)][0]
    prov.loc[i, "max_source_available_date"] = prov.loc[i, "month_end"] + pd.Timedelta(days=5)
    bad["provenance"] = prov
    issues = Issues()
    out = G.pit_checks(bad, data, issues).set_index("check")
    assert out.loc["feature_source_available_by_origin", "n_violations"] == 1
    assert issues.criticals()


def perturb_testing_period(raw: dict) -> dict:
    """Change every testing-period value (and late-available values) in the uncut inputs."""
    end = cfg.ANALYSIS_END
    out = {k: (v.copy() if isinstance(v, pd.DataFrame) else v) for k, v in raw.items()}
    d = out["daily"]
    late = d["date"] > end
    d.loc[late, cfg.RETURN_COL] = -0.5
    d.loc[late.to_numpy() & (np.arange(len(d)) % 3 == 0), ["is_trading_observation", "has_price"]] = False
    for name, col in [("company_monthly", "month_end"), ("panel", "month_end"), ("std_monthly", "month_end"),
                      ("agg_diagnostics", "month_end")]:
        x = out[name]
        late = x[col] > end
        num = x.select_dtypes("number").columns
        x.loc[late, num] = x.loc[late, num] * -7 + 3
    cs = out["cross_signals"]
    late = (cs["obs_date"] > end) | (cs["available_date"] > end)
    cs.loc[late, "value"] = 999.0
    return out


def test_testing_period_changes_cannot_change_analysis_outputs(real_run):
    from signal_engineering.common import Issues
    _, res, _ = real_run
    raw = L.load_inputs(cut_inputs=False)
    assert raw["daily"]["date"].max() > cfg.ANALYSIS_END                    # the uncut data does contain testing rows
    res2 = P.build(L.cut_all(perturb_testing_period(raw), cfg.DATA_END), Issues())
    pd.testing.assert_frame_equal(res["master"], res2["master"])
    pd.testing.assert_frame_equal(res["targets"], res2["targets"])
    for k in res["datasets"]:
        pd.testing.assert_frame_equal(res["datasets"][k], res2["datasets"][k])
    pd.testing.assert_frame_equal(res["provenance"], res2["provenance"])


def _snapshot():
    files = []
    for root in (cfg.OUT_DIR, cfg.DOC_DIR):
        if root.exists():
            files += [p for p in sorted(root.rglob("*")) if p.is_file()]
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in files}


def test_dry_run_writes_nothing(real_run, capsys):
    from forecasting import run_dataset_preparation as RUN
    before = _snapshot()
    code = RUN.main(["--dry-run"])
    assert code in (0, 1)
    assert _snapshot() == before
    assert "GATE:" in capsys.readouterr().out
