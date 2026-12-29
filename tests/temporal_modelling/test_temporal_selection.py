"""Final relationship selection: config, master, summary CSV and documents must agree."""
import copy
import re

import pandas as pd
import pytest

from temporal_modelling import config as cfg
from temporal_modelling import documents as DOC
from temporal_modelling import selection as SEL

SEL_DATA = SEL.load()
pytestmark = pytest.mark.skipif(SEL_DATA is None, reason="selection file not present")
MASTER = cfg.OUT_DIR / "master_relationship_results.csv"
SUMMARY = cfg.OUT_DIR / "relationship_selection_summary.csv"
needs_full = pytest.mark.skipif(not MASTER.exists(), reason="full temporal run not present")
REG = {r["id"]: r for r in cfg.REGISTRY["relationships"]}
EXPECTED = {"within_subsector": (8, 5), "demand_transmission": (0, 9),
            "supply_capacity_transmission": (3, 8), "cross_subsector_imbalance": (0, 19)}


@pytest.fixture
def sel():
    return copy.deepcopy(SEL_DATA)


# --------------------------------------------------------------------------- #
# The selection file itself
# --------------------------------------------------------------------------- #
def test_selection_validates_against_registry(sel):
    assert SEL.validate(sel, cfg.REGISTRY) == []


def test_counts_and_approved_ids(sel):
    rels = sel["relationships"]
    assert len(rels) == 52 and {r["id"] for r in rels} == set(REG)
    ret = {r["id"] for r in rels if r["final_decision"] == "Retain"}
    assert ret == SEL.APPROVED_RETAINED and len(ret) == 11
    assert sum(r["final_decision"] == "Deprioritize" for r in rels) == 41
    for cat, (k, d) in EXPECTED.items():
        rr = [r for r in rels if r["category"] == cat]
        assert (sum(r["final_decision"] == "Retain" for r in rr), sum(r["final_decision"] == "Deprioritize" for r in rr)) == (k, d)
    basis = [r["retained_basis"] for r in rels if r["final_decision"] == "Retain"]
    assert basis.count("statistically_supported") == 6 and basis.count("exploratory") == 5
    assert sel["research_priorities"] == {
        "high": ["TR-W03", "TR-W04", "TR-W05", "TR-W08", "TR-W13", "TR-S05"],
        "secondary": ["TR-W02", "TR-S07", "TR-S11"], "tentative": ["TR-W06", "TR-W11"]}
    assert sel["selection_used_analysis_period_only"] is True
    assert sel["research_periods"]["analysis"] == {"start": "2015-01-01", "end": "2021-12-31"}
    assert sel["primary_aggregation_method"] == "equal_weighted"


def test_lags_and_signals_unchanged_from_registry(sel):
    for r in sel["relationships"]:
        g = REG[r["id"]]
        assert (r["predetermined_lag"], r["lag_units"], r["expected_direction"]) == \
               (g["economic_prior_lag"], g["lag_units"], g["expected_direction"])
        assert r["source"]["signal"] == g["source_signal"] and r["target"]["signal"] == g["target_signal"]
        assert r["aggregation_method"] == "equal_weighted"


@pytest.mark.skipif(not cfg.INPUTS["panel_equal"].exists(), reason="signal panel not present")
def test_retained_relationships_reference_existing_panel_columns(sel):
    cols = set(pd.read_csv(cfg.INPUTS["panel_equal"], nrows=0).columns)
    cross = set(pd.read_csv(cfg.INPUTS["cross_signals"], nrows=0).columns) if cfg.INPUTS["cross_signals"].exists() else set()
    for r in sel["relationships"]:
        if r["final_decision"] != "Retain":
            continue
        for role in ("source", "target"):
            s = REG[r["id"]][role]
            col = (s.get("panel_columns") or {}).get("equal_weighted") or s.get("panel_column")
            assert col in cols | cross, f"{r['id']} {role}: {col}"


def test_validator_catches_conflicts(sel):
    bad = copy.deepcopy(sel)
    e = next(r for r in bad["relationships"] if r["id"] == "TR-W05")
    e["predetermined_lag"] = 2                                       # lag change
    bad["relationships"][1]["final_decision"] = "Deprioritize"     # TR-W02 dropped
    errs = SEL.validate(bad, cfg.REGISTRY)
    assert any("predetermined_lag" in x for x in errs) and any("approved list" in x for x in errs)
    bad = copy.deepcopy(sel)
    next(r for r in bad["relationships"] if r["id"] == "TR-X09")["research_priority"] = "high"
    assert any("deprioritized relationship has a priority" in x for x in SEL.validate(bad, cfg.REGISTRY))
    bad = copy.deepcopy(sel)
    bad["relationships"].append(copy.deepcopy(bad["relationships"][0]))
    assert any("duplicate" in x for x in SEL.validate(bad, cfg.REGISTRY))


def test_every_relationship_has_two_to_five_bullets(sel):
    for r in sel["relationships"]:
        assert 2 <= len(SEL.bullets(r)) <= 5, r["id"]
        assert r["economic_rationale"] and r["limitations"]


def test_deprioritized_text_does_not_claim_absence(sel):
    bad = re.compile(r"\b(proves?|no (economic )?relationship exists|does not exist)\b", re.I)
    for r in sel["relationships"]:
        if r["final_decision"] == "Deprioritize":
            assert not bad.search(" ".join(SEL.bullets(r))), r["id"]


# --------------------------------------------------------------------------- #
# Consistency with the saved outputs and documents
# --------------------------------------------------------------------------- #
@needs_full
def test_evidence_classes_match_master(sel):
    m = pd.read_csv(MASTER)
    assert SEL.validate(sel, cfg.REGISTRY, m) == []
    assert (m["statistical_evidence_class"] == "supported").sum() == 6
    assert (m["statistical_evidence_class"] == "inconclusive").sum() == 46


@needs_full
def test_master_and_summary_csv_match_selection(sel):
    b = SEL.by_id(sel)
    m = pd.read_csv(MASTER).set_index("relationship_id")
    for rid, e in b.items():
        assert m.loc[rid, "final_decision"] == e["final_decision"]
        assert m.loc[rid, "researcher_notes"] == SEL.notes_text(e)
    s = pd.read_csv(SUMMARY, keep_default_na=False).set_index("relationship_id")
    assert len(s) == 52
    for rid, e in b.items():
        assert s.loc[rid, "final_decision"] == e["final_decision"]
        assert s.loc[rid, "research_priority"] == (e["research_priority"] or "")
        assert int(s.loc[rid, "predetermined_lag"]) == e["predetermined_lag"]
        assert float(s.loc[rid, "prior_lag_pearson"]) == pytest.approx(float(m.loc[rid, "prior_lag_pearson"]))


@needs_full
def test_documents_match_selection(sel):
    blocks = DOC.existing_blocks(cfg.DOC_DIR)
    assert DOC.decisions_from_blocks(blocks) == SEL.decisions(sel)
    for (kind, rid), body in SEL.blocks(sel).items():
        assert blocks[(kind, rid)] == body
    for (kind, rid), body in blocks.items():
        if kind == "decision":
            assert len(re.findall(r"- \[[xX]\]", body)) == 1, rid
    for cat, fname in DOC.DOCS.items():
        if cat == "overview":
            continue
        text = (cfg.DOC_DIR / fname).read_text()
        for r in sel["relationships"]:
            if r["category"] == cat:
                row = next(ln for ln in text.splitlines() if ln.startswith(f"| {r['id']} |"))
                assert row.endswith(f"| {r['final_decision']} |")
                assert row.count("|") == 14, row                 # 13 columns: one Decision cell only
    ov = (cfg.DOC_DIR / "overview.md").read_text()
    sec = ov[ov.index("## Retained Relationships"):ov.index("## Main Economic Findings")]
    assert set(re.findall(r"^\| (TR-[A-Z]\d+) \|", sec, re.M)) == SEL.APPROVED_RETAINED
    for h in ("## Summary of Results", "## Main Economic Findings", "## Research Limitations",
              "## Implications for Probabilistic Forecasting"):
        assert h in ov


# --------------------------------------------------------------------------- #
# Rerun preservation (synthetic documents; no recalculation)
# --------------------------------------------------------------------------- #
def _fake_doc(rids):
    rows = [DOC.SUMMARY_HEAD, DOC.SUMMARY_RULE]
    rows += [f"| {r} | secondary | a → b | 1 q | + | 15 | +0.10 | [-0.1, +0.2] | unstable | +0.00 | +0.10 | inconclusive |"
             for r in rids]
    body = []
    for r in rids:
        body += [f"## {r}", "- generated line +0.123", "", f"<!-- researcher-notes:{r} -->", DOC.BLANK_NOTES,
                 f"<!-- /researcher-notes:{r} -->", "", f"<!-- decision:{r} -->", DOC.BLANK_DECISION,
                 f"<!-- /decision:{r} -->", ""]
    return "\n".join(["# T", ""] + rows + [""] + body)


def test_patch_category_is_idempotent_and_keeps_generated_text(sel):
    rids = ["TR-W01", "TR-W02"]
    text = _fake_doc(rids)
    merged = SEL.blocks(sel)
    once = DOC.patch_category_text(text, merged, set(rids))
    twice = DOC.patch_category_text(once, merged, set(rids))
    assert once == twice
    assert "- generated line +0.123" in once
    assert once.count("| Decision |") == 1 and "| inconclusive | Deprioritize |" in once
    assert DOC.decisions_from_blocks({k: v for k, v in merged.items() if k[1] in rids}) == \
           {"TR-W01": "Deprioritize", "TR-W02": "Retain"}
    assert SEL.notes_markdown(SEL.by_id(sel)["TR-W02"]) in once


def test_selection_overrides_stale_checkboxes(sel):
    stale = {("decision", "TR-W02"): "- [ ] Retain\n- [x] Deprioritize"}
    merged = {**stale, **SEL.blocks(sel)}
    assert DOC.decisions_from_blocks(merged)["TR-W02"] == "Retain"


def test_master_rerun_takes_decisions_and_notes_from_selection(sel):
    m = pd.DataFrame({"relationship_id": list(REG), "final_decision": "", "researcher_notes": "", "x": 1.5})
    out = SEL.apply_to_master(m, sel)
    assert out["x"].equals(m["x"])
    assert (out["final_decision"] == "Retain").sum() == 11
    assert set(out.loc[out["final_decision"] == "Retain", "relationship_id"]) == SEL.APPROVED_RETAINED
