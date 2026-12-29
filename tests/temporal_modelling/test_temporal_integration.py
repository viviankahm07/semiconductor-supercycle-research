"""Integration tests on the real signal files (skipped when the licensed data is absent)."""
import json

import numpy as np
import pandas as pd
import pytest

from signal_engineering.common import Issues
from temporal_modelling import alignment as A
from temporal_modelling import config as cfg
from temporal_modelling import documents as DOC
from temporal_modelling import pipeline as P

HAVE_DATA = all(p.exists() for p in cfg.INPUTS.values())
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="signal files not present (licensed data)")
SUBSET = ["TR-W02", "TR-D03", "TR-S11", "TR-X01"]


@pytest.fixture(scope="module")
def data():
    from temporal_modelling import data_loader as L
    A.clear_cache()
    return L.load_inputs()


@pytest.fixture(scope="module")
def evaluated(data):
    iss = Issues()
    rels = P.select(cfg.REGISTRY, ids=SUBSET)
    return rels, P.evaluate(data, rels, iss), iss


@needs_data
def test_loaded_inputs_exclude_testing_period(data):
    for k in ("panel_equal", "panel_mcap", "master", "contrib", "diagnostics"):
        assert data[k]["month_end"].max() <= cfg.ANALYSIS_END
    assert data["cross"]["obs_date"].max() <= cfg.ANALYSIS_END
    assert data["cross"]["available_date"].max() <= cfg.ANALYSIS_END


@needs_data
def test_registry_and_aggregates_validate_on_real_data(data):
    iss = Issues()
    P.validate_registry(cfg.REGISTRY, data, iss)
    P.validate_aggregates(data, P.select(cfg.REGISTRY, ids=SUBSET + ["TR-W05", "TR-D08"]), iss)
    assert not iss.criticals(), iss.criticals()


@needs_data
def test_all_pairs_are_point_in_time_and_inside_analysis(evaluated):
    _, res, iss = evaluated
    al = res["aligned"]
    assert not iss.criticals()
    assert (al["source_info_date"] <= al["source_ref_date"]).all()
    assert (al["target_info_date"] <= al["target_ref_date"]).all()
    for c in ("source_ref_date", "target_ref_date", "source_info_date", "target_info_date"):
        assert al[c].between(cfg.ANALYSIS_START, cfg.ANALYSIS_END).all()
    lead = al[(al["direction"] == "forward") & (al["lag"] > 0)]
    assert (lead["source_ref_date"] < lead["target_ref_date"]).all()


@needs_data
def test_repeats_cannot_inflate_independent_counts(evaluated):
    _, res, _ = evaluated
    ll = res["lead_lag"]
    q = ll[ll["alignment"].isin(["QQ", "MQ"])]
    assert (q["n_pairs"] == q["n_distinct_source"]).all()
    assert q["n_pairs"].max() <= 28                              # at most 28 calendar quarters in 2015-2021
    qm = ll[ll["alignment"] == "QM"]
    assert (qm["n_pairs"] == qm["n_distinct_source"]).all() and qm["n_pairs"].max() <= 28
    cov = res["coverage"]
    s11 = cov[(cov["relationship_id"] == "TR-S11") & (cov["method"] == "equal_weighted")].iloc[0]
    assert s11["qm_monthly_pairs_pooled_lags"] > s11["qm_distinct_source_releases"]


@needs_data
def test_core_relationships_get_reverse_direction_and_both_methods(evaluated):
    _, res, _ = evaluated
    ll = res["lead_lag"]
    for rid in ("TR-W02", "TR-D03", "TR-X01"):
        g = ll[ll["relationship_id"] == rid]
        assert (g["direction"] == "reverse").any()
        assert set(g["method"]) == {"equal_weighted", "market_cap_weighted", "matched_equal_weighted"}
    assert not (ll[ll["relationship_id"] == "TR-S11"]["direction"] == "reverse").any()   # secondary


@needs_data
def test_mechanical_comparison_for_imbalance(evaluated):
    _, res, _ = evaluated
    m = res["mechanical"]
    x = m[(m["relationship_id"] == "TR-X01") & (m["lag"] == 1) & (m["method"] == "equal_weighted")].iloc[0]
    assert x["target_own_leg"] == "second" and pd.notna(x["M4_adj_r2"]) and pd.notna(x["M1_adj_r2"])


@needs_data
def test_results_are_deterministic(data, evaluated):
    rels, res, _ = evaluated
    res2 = P.evaluate(data, rels, Issues())
    pd.testing.assert_frame_equal(res["lead_lag"], res2["lead_lag"])
    pd.testing.assert_frame_equal(res["regression"], res2["regression"])


@needs_data
def test_dry_run_writes_nothing(tmp_path):
    from temporal_modelling import run_temporal_analysis as RUN
    rc = RUN.main(["--dry-run", "--relationship-id", "TR-W02", "--output-dir", str(tmp_path / "out"),
                   "--doc-dir", str(tmp_path / "docs")])
    assert rc == 0
    assert not (tmp_path / "out").exists() and not (tmp_path / "docs").exists()


@needs_data
def test_partial_run_outputs_and_does_not_touch_consolidated(tmp_path):
    from temporal_modelling import run_temporal_analysis as RUN
    out = tmp_path / "out"
    rc = RUN.main(["--relationship-id", "TR-W02", "--output-dir", str(out), "--doc-dir", str(tmp_path / "docs")])
    assert rc == 0
    part = out / "partial" / "TR-W02"
    for f in ("master_relationship_results.csv", "lead_lag_results.csv", "aligned_observations.csv",
              "validation_issues.csv", "output_schema.csv", "run_metadata.json", "skipped_relationships.csv"):
        assert (part / f).exists(), f
    assert not (out / "master_relationship_results.csv").exists()
    assert not (tmp_path / "docs").exists()                     # documents are written by full runs only
    meta = json.loads((part / "run_metadata.json").read_text())
    assert meta["run_type"] == "partial" and meta["testing_period_read"] is False
    assert meta["protected_files_unchanged"] is True
    m = pd.read_csv(part / "master_relationship_results.csv")
    assert list(m["relationship_id"]) == ["TR-W02"]
    from temporal_modelling import selection as SEL
    sel = SEL.load()
    if sel is None:
        assert m["final_decision"].isna().all()
    else:                                                       # decisions come from the selection file
        assert m["final_decision"].tolist() == [SEL.decisions(sel)["TR-W02"]]
        assert not (part / "relationship_selection_summary.csv").exists()   # full runs only


@needs_data
def test_documents_preserve_researcher_text(evaluated, tmp_path):
    from temporal_modelling import run_temporal_analysis as RUN
    rels, res, iss = evaluated
    tables = RUN.build_tables(rels, res, iss, None, {})
    master = tables["master_relationship_results.csv"]
    DOC.write_docs(rels, master, res, {}, iss.frame(), {}, False, tmp_path)
    f = tmp_path / "within_subsector.md"
    text = f.read_text()
    assert "- [ ] Retain\n- [ ] Deprioritize" in text and "[x]" not in text
    text = text.replace("<!-- researcher-notes:TR-W02 -->\n" + DOC.BLANK_NOTES,
                        "<!-- researcher-notes:TR-W02 -->\nRevisions lead CAPEX.")
    text = text.replace("<!-- decision:TR-W02 -->\n- [ ] Retain", "<!-- decision:TR-W02 -->\n- [x] Retain")
    f.write_text(text)
    blocks = DOC.existing_blocks(tmp_path)
    DOC.write_docs(rels, master, res, {}, iss.frame(), blocks, False, tmp_path)
    new = f.read_text()
    assert "Revisions lead CAPEX." in new and "- [x] Retain" in new
    assert DOC.decisions_from_blocks(DOC.existing_blocks(tmp_path)) == {"TR-W02": "Retain"}


FULL = cfg.OUT_DIR / "master_relationship_results.csv"


@pytest.mark.skipif(not FULL.exists(), reason="full temporal run not present")
def test_full_run_traces_all_52_relationships():
    m = pd.read_csv(FULL)
    assert len(m) == 52 and set(m["relationship_id"]) == {r["id"] for r in cfg.REGISTRY["relationships"]}
    ok = m["analysis_eligibility"].eq("evaluated") | m["analysis_eligibility"].str.startswith("skipped:")
    assert ok.all()
    sk = pd.read_csv(cfg.OUT_DIR / "skipped_relationships.csv")
    not_eval = set(m.loc[~m["prior_lag_eligible"], "relationship_id"])
    assert not_eval <= set(sk["relationship_id"]) if len(sk) else not not_eval
    al = pd.read_csv(cfg.OUT_DIR / "aligned_observations.csv", parse_dates=["source_ref_date", "target_ref_date",
                                                                           "source_info_date", "target_info_date"])
    assert al["target_ref_date"].max() <= cfg.ANALYSIS_END and al["source_ref_date"].min() >= cfg.ANALYSIS_START
    meta = json.loads((cfg.OUT_DIR / "run_metadata.json").read_text())
    assert meta["protected_files_unchanged"] is True and meta["validation"]["critical"] == 0
