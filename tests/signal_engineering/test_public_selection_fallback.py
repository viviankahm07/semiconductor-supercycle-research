"""Public-repository fallback of the signal selection: without the private exploratory documents the
committed config/signal_selection.json is validated and used unchanged. No licensed data is needed;
the schema and the cross-subsector registry are built from code."""
import copy
import json
import logging

import pandas as pd
import pytest

from signal_engineering import run_cross_subsector_signals as xs_run
from signal_engineering import run_subsector_signals as runner
from signal_engineering import schema as schema_mod
from signal_engineering import signal_selection as S
from signal_engineering import subsector_config as cfg
from signal_engineering.common import SignalError
from signal_engineering.cross_subsector import dependencies
from signal_engineering.within_subsector import catalog
from signal_engineering.within_subsector import config as ws

COMMITTED = json.loads(cfg.SELECTION_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def schema():
    return schema_mod.schema_frame()


@pytest.fixture(scope="module")
def registry():
    empty = pd.DataFrame({"signal": [], "research_period": [], "value": [], "obs_date": []})
    return dependencies.registry(xs_run.all_relationships(), empty)


@pytest.fixture
def docs(tmp_path, monkeypatch):
    """Point every stage at an empty document directory."""
    d = tmp_path / "exploratory"
    d.mkdir()
    monkeypatch.setattr(cfg, "DOC_FILES", {s: d / f"{s}.md" for s in cfg.SUBSECTORS})
    monkeypatch.setattr(cfg, "CROSS_DOC", d / "cross_subsector.md")
    monkeypatch.setattr(ws, "EXPLORATORY_DOCS", d)
    return d


def _entries(level, target=None):
    return [e for e in COMMITTED["entries"] if e["level"] == level and target in (None, e["target_subsector"])]


def _subsector_doc(sub, blank=False, flip=None):
    rows = "".join(f"| `{e['signal']}` | {'' if blank else (flip or {}).get(e['signal'], e['decision'])} | |\n"
                   for e in _entries("company", sub))
    return f"## 6. Final subsector summary\n\n| Signal | Decision | Reasoning |\n|---|---|---|\n{rows}"


def _write_docs(d, blank=False, flip=None):
    for sub in cfg.SUBSECTORS:
        (d / f"{sub}.md").write_text(_subsector_doc(sub, blank, flip), encoding="utf-8")
    rows = "".join(f"| `{e['signal']}` | Retain | {'' if blank else e['decision']} | |\n"
                   for e in _entries("cross_subsector"))
    (d / "cross_subsector.md").write_text(
        "### 5.1 Decision table\n\n| Signal | Preliminary recommendation | Researcher decision | Reasoning |\n"
        f"|---|---|---|---|\n{rows}", encoding="utf-8")


def _decisions(sel):
    return {(e["level"], e["target_subsector"], e["signal"]): e["decision"] for e in sel["entries"]}


def test_committed_selection_is_valid_and_used_unchanged_without_documents(docs, schema, registry):
    assert S.validate_committed(COMMITTED, schema, registry) == []
    sel, source = S.resolve(schema, registry)
    assert source == S.FROM_COMMITTED and sel == COMMITTED


def test_blank_templates_do_not_replace_committed_decisions(docs, schema, registry):
    _write_docs(docs, blank=True)
    assert not S.documents_available()
    sel, source = S.resolve(schema, registry)
    assert source == S.FROM_COMMITTED and sel == COMMITTED


def test_documents_take_precedence_when_available(docs, schema, registry):
    old = {e["signal"]: e["decision"] for e in _entries("company", "memory")}["capex_growth_yoy"]
    new = "Deprioritize" if old == "Retain" else "Retain"
    _write_docs(docs, flip={"capex_growth_yoy": new})
    sel, source = S.resolve(schema, registry)
    assert source == S.FROM_DOCUMENTS
    assert _decisions(sel)[("company", "memory", "capex_growth_yoy")] == new
    assert catalog.researcher_decisions("memory")["capex_growth_yoy"] == new


def test_documents_reproduce_every_committed_decision(docs, schema, registry):
    _write_docs(docs)
    assert _decisions(S.resolve(schema, registry)[0]) == _decisions(COMMITTED)


def test_incomplete_documents_fail_instead_of_mixing_sources(docs, schema, registry):
    (docs / "memory.md").write_text(_subsector_doc("memory"), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        S.resolve(schema, registry)
    with pytest.raises(FileNotFoundError):
        catalog.researcher_decisions("equipment")


def test_within_subsector_stage_uses_committed_decisions(docs):
    for sub in cfg.SUBSECTORS:
        assert catalog.researcher_decisions(sub) == {e["signal"]: e["decision"] for e in _entries("company", sub)}
    sel = catalog.select("memory", xs_run.all_relationships(), {"revenue_revision_fq1"})
    assert "retained_company_signal" in sel.monthly["revenue_revision_fq1"]


@pytest.mark.parametrize("corrupt, message", [
    (lambda s: s["entries"][0].update(decision="Maybe"), "is not one of"),
    (lambda s: s["entries"].append(dict(s["entries"][0])), "duplicate entry"),
    (lambda s: s["entries"][0].update(signal="not_a_signal"), "not in the signal schema"),
    (lambda s: s.pop("dependencies"), "missing sections"),
    (lambda s: s["dependencies"].pop(), "dependencies differ"),
    (lambda s: s["entries"].remove(next(e for e in s["entries"] if e["level"] == "cross_subsector")),
     "without a committed decision"),
])
def test_invalid_committed_selection_is_rejected(docs, tmp_path, monkeypatch, schema, registry, corrupt, message):
    bad = copy.deepcopy(COMMITTED)
    corrupt(bad)
    f = tmp_path / "signal_selection.json"
    f.write_text(json.dumps(bad), encoding="utf-8")
    monkeypatch.setattr(cfg, "SELECTION_FILE", f)
    with pytest.raises(SignalError, match=message):
        S.resolve(schema, registry)


def test_missing_documents_and_missing_committed_selection_fail(docs, tmp_path, monkeypatch, schema, registry):
    monkeypatch.setattr(cfg, "SELECTION_FILE", tmp_path / "absent.json")
    with pytest.raises(SignalError, match="no committed selection"):
        S.resolve(schema, registry)


@pytest.mark.parametrize("source, rewritten", [(S.FROM_COMMITTED, False), (S.FROM_DOCUMENTS, True)])
def test_runner_rewrites_the_selection_only_when_built_from_documents(tmp_path, monkeypatch, source, rewritten):
    """Full write path of run() with stubbed calculations."""
    f = tmp_path / "config" / "signal_selection.json"
    f.parent.mkdir()
    f.write_text("original", encoding="utf-8")
    panel = pd.DataFrame(columns=["subsector", "month_end", "research_period"])
    agg = pd.DataFrame({c: pd.Series(dtype=float) for c in (
        "z_equal", "z_marketcap", "n_contrib_equal", "n_contrib_marketcap", "max_weight_marketcap")})
    agg = agg.assign(subsector="", signal="", research_period="", month_end=pd.NaT)
    sch = pd.DataFrame({"signal_name": [], "native_calculation_frequency": [], "units": []})
    res = {"sel": COMMITTED, "sel_source": source, "qz": pd.DataFrame(), "zp": pd.DataFrame(), "c": pd.DataFrame(),
           "agg": agg, "xm": None, "pans": {"equal": panel, "mcap": panel}}
    contributions = ["subsector_agg", "signal", "month_end", "ric", "research_period", "status", "eligible",
                     "raw_value", "z", "z_flags", "stale", "market_cap_usd", "market_cap_age_days", "w_equal",
                     "w_marketcap", "w_equal_matched", "contribution_z_equal", "contribution_z_marketcap",
                     "contribution_z_equal_matched"]
    res["c"] = pd.DataFrame(columns=contributions)
    res["qz"] = pd.DataFrame(columns=runner.QZ_COLS)
    res["zp"] = pd.DataFrame(columns=runner.ZP_COLS)
    monkeypatch.setattr(cfg, "SELECTION_FILE", f)
    monkeypatch.setattr(cfg, "PROTECTED", [])
    monkeypatch.setattr(cfg, "OUTPUTS", {k: tmp_path / v.name for k, v in cfg.OUTPUTS.items()})
    monkeypatch.setattr(runner, "load", lambda: {"schema": sch})
    monkeypatch.setattr(runner, "compute", lambda data: res)
    monkeypatch.setattr(runner, "validate", lambda *a: None)
    monkeypatch.setattr(runner, "write_csv", lambda *a, **k: None)
    monkeypatch.setattr(runner, "std_coverage", lambda zp: pd.DataFrame())
    monkeypatch.setattr(runner.agg_mod, "master_long", lambda a: a)
    monkeypatch.setattr(runner, "schema_rows", lambda *a: [{"column": "x"}])
    assert runner.run(dry_run=False) == 0
    assert (f.read_text(encoding="utf-8") != "original") is rewritten
    if rewritten:
        assert json.loads(f.read_text(encoding="utf-8")) == COMMITTED
    logging.getLogger("subsector_signals").handlers.clear()


def test_runner_reports_an_invalid_selection_as_a_failed_run(monkeypatch):
    def fail(dry_run):
        raise SignalError("invalid committed selection")
    monkeypatch.setattr(runner, "run", fail)
    assert runner.main([]) == 1
