import numpy as np
import pandas as pd
import pytest

from conftest import SUBS
from forecasting import config as cfg
from forecasting import dataset as D
from forecasting import diagnostics as G
from forecasting import features as F

MONTHS = pd.date_range("2018-01-31", periods=6, freq="ME")
MAPS = F.mapping_rows()


def col(feature, subsector):
    r = MAPS[(MAPS["feature"] == feature) & (MAPS["subsector"] == subsector)].iloc[0]
    return r["panel_row_subsector"], r["source_column"], r["multiplier"]


def synthetic_panel(seed=0):
    rng = np.random.default_rng(seed)
    cols = sorted(MAPS.loc[MAPS["applicable"] & MAPS["source_column"].str.match("ws__|xs__"), "source_column"].unique())
    rows = []
    for s in SUBS + ["end_market_demand"]:
        for t in MONTHS:
            rows.append({"subsector": s, "month_end": t, **{c: rng.normal() for c in cols}})
    return pd.DataFrame(rows)


def empty_agg():
    return pd.DataFrame(columns=["subsector", "signal", "month_end", "flags", "n_contrib_equal", "n_eligible",
                                 "contributors_equal", "n_stale_excluded"])


def empty_cross():
    return pd.DataFrame(columns=["signal", "obs_date", "value", "signal_flags", "available_date"])


def run_panel(panel, agg=None, cross=None):
    return F.panel_features(panel, MAPS, MONTHS, agg if agg is not None else empty_agg(),
                            cross if cross is not None else empty_cross())


def test_registry_feature_counts_and_nesting():
    sizes = {k: len(v) for k, v in cfg.MODELS.items()}
    assert sizes == {"traditional": 2, "model_1": 8, "model_2": 11, "model_3": 13, "model_3_s11_extension": 14}
    order = cfg.PRIMARY_MODELS + cfg.EXTENSION_MODELS
    for a, b in zip(order, order[1:]):
        assert set(cfg.MODELS[a]) <= set(cfg.MODELS[b])
    assert "customer_capex_acceleration" not in cfg.MODELS["model_3"]


def test_feature_extraction_uses_exact_columns_and_multiplier():
    panel = synthetic_panel()
    long = run_panel(panel).set_index(["subsector", "month_end", "feature"])
    p = panel.set_index(["subsector", "month_end"])
    t = MONTHS[2]
    src, c, mult = col("inventory_efficiency", "memory")
    assert mult == -1
    assert long.loc[("memory", t, "inventory_efficiency"), "value"] == pytest.approx(-p.loc[(src, t), c])
    src, c, _ = col("revenue_growth", "foundries")
    assert long.loc[("foundries", t, "revenue_growth"), "value"] == pytest.approx(p.loc[("foundries", t), c])


def test_temporal_feature_reads_source_subsector_at_same_month_end():
    panel = synthetic_panel()
    long = run_panel(panel).set_index(["subsector", "month_end", "feature"])
    p = panel.set_index(["subsector", "month_end"])
    for feat, target, source in [("customer_capex_revision", "equipment", "memory"),
                                 ("supplier_equipment_growth", "memory", "equipment"),
                                 ("customer_capex_acceleration", "equipment", "memory")]:
        src, c, _ = col(feat, target)
        assert src == source
        for t in MONTHS:
            r = long.loc[(target, t, feat)]
            assert r["value"] == pytest.approx(p.loc[(source, t), c])       # same month-end, no lag shift
            assert r["source_row_month_end"] == t


def test_cross_subsector_feature_read_from_receiving_row():
    panel = synthetic_panel()
    long = run_panel(panel).set_index(["subsector", "month_end", "feature"])
    src, c, _ = col("demand_capacity_gap", "memory")
    assert src == "memory" and c.startswith("xs__") and c.endswith("series_z")
    t = MONTHS[0]
    assert long.loc[("memory", t, "demand_capacity_gap"), "value"] == pytest.approx(panel.set_index(["subsector", "month_end"]).loc[("memory", t), c])


def test_applicability_masks_follow_registry():
    long = run_panel(synthetic_panel())
    st = long.groupby(["feature", "subsector"])["status"].first().unstack()
    for f in cfg.FEATURE_ORDER:
        if f in cfg.CONTROL_FEATURES:
            continue
        for s in SUBS:
            applicable = s in cfg.FEATURES[f]["mappings"]
            assert (st.loc[f, s] == F.INAPPLICABLE) == (not applicable), (f, s)
    assert st.loc["capex_growth", "chip_design"] == F.INAPPLICABLE
    assert st.loc["supplier_equipment_growth", "memory"] == F.OBSERVED


def test_genuine_missing_stays_missing_with_reason():
    panel = synthetic_panel()
    _, c, _ = col("revenue_growth", "memory")
    t = MONTHS[3]
    panel.loc[(panel["subsector"] == "memory") & (panel["month_end"] == t), c] = np.nan
    signal = MAPS[(MAPS["feature"] == "revenue_growth") & (MAPS["subsector"] == "memory")]["source_signal"].iloc[0]
    agg = pd.DataFrame([{"subsector": "memory", "signal": signal, "month_end": t,
                         "flags": "insufficient_subsector_coverage_equal:1", "n_contrib_equal": 1, "n_eligible": 3,
                         "contributors_equal": "X", "n_stale_excluded": 2}])
    long = run_panel(panel, agg=agg).set_index(["subsector", "month_end", "feature"])
    r = long.loc[("memory", t, "revenue_growth")]
    assert r["status"] == F.MISSING and np.isnan(r["value"])
    assert r["reason"].startswith("insufficient_subsector_coverage(1/3")
    # neighbours are untouched (no ffill / bfill)
    assert long.loc[("memory", MONTHS[2], "revenue_growth"), "status"] == F.OBSERVED
    assert long.loc[("memory", MONTHS[4], "revenue_growth"), "value"] != long.loc[("memory", MONTHS[2], "revenue_growth"), "value"]


def test_traditional_controls_minimum_rule_and_no_zero_fill():
    rows = []
    for k, (ey, mom, flags) in enumerate([(0.05, 0.1, ""), (np.nan, 0.2, ""),
                                          (0.07, 0.3, "total_return_usd_3m:window_contains_trading_gap"),
                                          (np.nan, np.nan, "")]):
        rows.append({"ric": f"C{k}", "company": f"C{k}", "subsector": "memory", "month_end": MONTHS[0],
                     "is_listed": True, "eligible_for_market_analysis": True, "market_date": MONTHS[0],
                     "pe_available_date": MONTHS[0], "total_return_usd_3m": mom,
                     "total_return_usd_3m__window_start": MONTHS[0] - pd.offsets.MonthEnd(3),
                     "total_return_usd_3m__window_end": MONTHS[0], "earnings_yield": ey, "signal_flags": flags})
    cm = pd.DataFrame(rows)
    comp = cm[["ric", "company", "subsector"]].drop_duplicates()
    out, audit = F.traditional_controls(cm, comp, MONTHS[:1], subsectors=["memory"])
    o = out.set_index("feature")
    # 4 eligible -> need max(2, 2) = 2 valid
    assert o.loc["earnings_yield", "min_required"] == 2
    assert o.loc["earnings_yield", "value"] == pytest.approx(0.06)           # missing EY excluded, never 0
    assert o.loc["earnings_yield", "n_valid"] == 2
    assert o.loc["momentum_3m", "value"] == pytest.approx(0.15)              # flagged window excluded
    assert "C2:flag:window_contains_trading_gap" in o.loc["momentum_3m", "exclusions"]
    cm.loc[cm["ric"] == "C0", "earnings_yield"] = np.nan
    out2, _ = F.traditional_controls(cm, comp, MONTHS[:1], subsectors=["memory"])
    r = out2.set_index("feature").loc["earnings_yield"]
    assert r["status"] == F.MISSING and np.isnan(r["value"])


# --------------------------------------------------------------------------- #
# master / model datasets
# --------------------------------------------------------------------------- #
def toy_master():
    rows = []
    for s in SUBS:
        for t in MONTHS:
            rows.append({"subsector": s, "month_end": t})
    tg = pd.DataFrame(rows)
    for c in D.TARGET_KEEP:
        tg[c] = np.nan
    tg["forecast_origin"] = tg["month_end"]
    tg["label_eligible"] = True
    tg["missing_label_reason"] = ""
    tg["outperformance_target"] = (np.arange(len(tg)) % 2).astype(int)
    tg["label_available_date"] = tg["month_end"] + pd.offsets.MonthEnd(3)
    long = []
    for f in cfg.FEATURE_ORDER:
        for r in rows:
            app = f in cfg.CONTROL_FEATURES or r["subsector"] in cfg.FEATURES[f]["mappings"]
            long.append({**r, "feature": f, "value": 1.0 if app else np.nan,
                         "status": F.OBSERVED if app else F.INAPPLICABLE})
    long = pd.DataFrame(long)
    return tg, long


def test_model_eligibility_and_inapplicable_encoding():
    tg, long = toy_master()
    t = MONTHS[1]
    long.loc[(long["subsector"] == "memory") & (long["month_end"] == t) & (long["feature"] == "demand_capacity_gap"),
             ["value", "status"]] = [np.nan, F.MISSING]
    tg.loc[(tg["subsector"] == "chip_design") & (tg["month_end"] == t), ["label_eligible", "missing_label_reason"]] = [False, "x"]
    m = D.master(tg, F.wide(long))
    r = m[(m["subsector"] == "memory") & (m["month_end"] == t)].iloc[0]
    assert r["eligible__model_1"] and not r["eligible__model_2"] and not r["eligible__model_3"]
    assert "missing_features:demand_capacity_gap" in r["exclusion_reason__model_2"]
    c = m[(m["subsector"] == "chip_design") & (m["month_end"] == t)].iloc[0]
    assert not c["eligible__traditional"] and c["exclusion_reason__traditional"].startswith("label:")
    sets = D.all_datasets(m)
    m2 = sets["model_2_dataset.csv"]
    chip = m2[m2["subsector"] == "chip_design"]
    assert (chip["capex_growth"] == 0).all()                                 # inapplicable -> 0
    assert not chip["audit_applicable__capex_growth"].any()
    assert m2[cfg.MODELS["model_2"]].notna().all().all()
    assert len(sets["model_1_dataset.csv"]) == len(m) - 1                    # only the label row lost
    assert len(m2) == len(m) - 2


def test_common_sample_is_intersection_and_s11_kept_separate():
    tg, long = toy_master()
    long.loc[(long["subsector"] == "equipment") & (long["month_end"] == MONTHS[0]) &
             (long["feature"] == "customer_capex_acceleration"), ["value", "status"]] = [np.nan, F.MISSING]
    m = D.master(tg, F.wide(long))
    prim = m[[f"eligible__{x}" for x in cfg.PRIMARY_MODELS]].all(axis=1)
    assert (m["eligible__common_primary"] == prim).all()
    sets = D.all_datasets(m)
    assert len(sets[D.COMMON_PRIMARY_FILE]) == len(m)                        # S11 gap does not shrink primary
    assert len(sets[D.COMMON_S11_FILE]) == len(m) - 1
    assert not [c for c in sets[D.COMMON_PRIMARY_FILE] if c == "customer_capex_acceleration"]


def test_training_scaler_has_no_look_ahead():
    d = pd.DataFrame({"month_end": pd.date_range("2018-01-31", periods=12, freq="ME"),
                      "momentum_3m": np.arange(12, dtype=float), "earnings_yield": np.arange(12, dtype=float) ** 2})
    d["label_available_date"] = d["month_end"] + pd.offsets.MonthEnd(3)
    train = d["month_end"] <= "2018-06-30"
    sc = F.TrainingScaler(cfg.CONTROL_FEATURES).fit(d, train)
    assert sc.mean["momentum_3m"] == pytest.approx(d.loc[train, "momentum_3m"].mean())
    assert sc.std["momentum_3m"] == pytest.approx(d.loc[train, "momentum_3m"].std(ddof=1))
    full = F.TrainingScaler(cfg.CONTROL_FEATURES).fit(d)
    assert full.mean["momentum_3m"] != sc.mean["momentum_3m"]                # later rows would change it
    # later data cannot leak into the frozen scaler
    d2 = d.copy()
    d2.loc[~train, "momentum_3m"] *= 100
    assert F.TrainingScaler(cfg.CONTROL_FEATURES).fit(d2, train).to_dict() == sc.to_dict()
    # a scaler fitted on information through 2018-09 cannot be reused for an earlier origin
    with pytest.raises(ValueError):
        sc.transform(d, origin="2018-08-31")
    sc.transform(d, origin="2018-09-30")
    assert F.TrainingScaler.from_dict(sc.to_dict()).to_dict() == sc.to_dict()


def gate_inputs(months_per_sub, classes=(0, 1)):
    rows = []
    for s, n in months_per_sub.items():
        for k, t in enumerate(pd.date_range("2017-01-31", periods=n, freq="ME")):
            rows.append({"subsector": s, "month_end": t, "eligible__common_primary": True,
                         "outperformance_target": classes[k % len(classes)]})
    m = pd.DataFrame(rows)
    stats = pd.DataFrame([{"sample": "common_primary", "feature": f, "subsector": "pooled", "n": 10,
                           "constant": False, "near_constant": False} for f in cfg.MODELS["model_3"]])
    rank = pd.DataFrame([{"model": "common_primary:model_3", "full_column_rank": True,
                          "single_subsector_features": ""}])
    pit = pd.DataFrame([{"check": "x", "result": "pass", "severity_if_violated": "critical"}])
    cov = pd.DataFrame(columns=["model"])
    return m, cov, stats, rank, pit


def test_gate_calculations():
    from signal_engineering.common import Issues
    ok = G.coverage_gate(*gate_inputs({s: 30 for s in SUBS}), Issues())
    assert ok["passed"] and ok["status"] == "ready_for_researcher_review"
    short = G.coverage_gate(*gate_inputs({**{s: 30 for s in SUBS}, "memory": 23}), Issues())
    assert not short["passed"] and short["criteria"]["min_complete_months_per_subsector"]["failing"] == ["memory"]
    one = G.coverage_gate(*gate_inputs({s: 30 for s in SUBS}, classes=(1,)), Issues())
    assert not one["criteria"]["both_classes_per_subsector"]["pass"]
    m, cov, stats, rank, pit = gate_inputs({s: 30 for s in SUBS})
    stats.loc[0, "constant"] = True
    assert not G.coverage_gate(m, cov, stats, rank, pit, Issues())["passed"]
    pit.loc[0, "result"] = "FAIL"
    assert not G.coverage_gate(*gate_inputs({s: 30 for s in SUBS})[:4], pit, Issues())["passed"]
