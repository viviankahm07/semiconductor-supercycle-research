"""Cross-subsector exploratory runner: analysis-period filtering, selection, document validation
and preservation (synthetic data, plus a smoke test on the real outputs when they exist)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from exploratory_analysis import cross_subsector_config as cfg  # noqa: E402
from exploratory_analysis import cross_subsector_notes as notes  # noqa: E402
from exploratory_analysis import cross_subsector_plotting as P  # noqa: E402
from exploratory_analysis import run_cross_subsector_analysis as runner  # noqa: E402

T = pd.Timestamp


def test_analysis_only_drops_testing_rows_and_blanks_late_availability():
    df = pd.DataFrame({
        "obs_date": [T("2016-03-31"), T("2016-06-30"), T("2022-03-31"), T("2021-12-31")],
        "research_period": ["analysis", "analysis", "testing", "analysis"],
        "value": [1.0, 2.0, 3.0, 4.0],
        "available_date": [T("2016-02-01"), T("2016-07-15"), T("2022-02-01"), T("2022-01-10")]})
    out = P.analysis_only(df, "available_date").set_index("obs_date")
    assert T("2022-03-31") not in out.index
    assert out.loc[T("2016-03-31"), "value"] == 1.0
    assert np.isnan(out.loc[T("2016-06-30"), "value"])        # available after its observation date
    assert np.isnan(out.loc[T("2021-12-31"), "value"])        # available in the testing period


def test_selection_by_section_family_and_relationship():
    reg = pd.DataFrame({"relationship": ["dt_a", "inv_b", "equip_c"],
                        "family": ["demand_transmission", "demand_inventory_growth_gap",
                                   "equipment_demand_transmission"]})
    assert runner.select(reg, ["supply_demand_imbalances"], None) == ["inv_b"]
    assert runner.select(reg, ["equipment_demand_transmission"], None) == ["equip_c"]
    assert runner.select(reg, None, ["dt_a"]) == ["dt_a"]
    assert runner.select(reg, ["capacity_investment"], ["dt_a"]) == []


def test_document_validation_rejects_third_decision_option_and_testing_dates():
    block = "**Signal:** `x`\n**Decision:**\n- [ ] Retain\n- [ ] Investigate further\n- [ ] Deprioritize\n"
    errs = runner.validate_document(block + "value at 2023-03-31")
    assert any("Retain/Deprioritize" in e for e in errs)
    assert any("testing-period dates" in e for e in errs)
    assert not any("testing-period" in e for e in runner.validate_document(notes.RECONCILIATION["date"]))


def test_every_relationship_has_notes_and_two_option_recommendations():
    assert len(notes.NOTES) == len(cfg.HYPOTHESES) == 26
    for rel, n in notes.NOTES.items():
        assert n["obs"]
        assert {r for r, _ in n["rec"].values()} <= runner.ALLOWED_DECISIONS


@pytest.mark.skipif(not cfg.INPUTS["signals"].exists(), reason="cross-subsector outputs not generated")
def test_existing_document_is_never_rewritten(tmp_path, monkeypatch):
    doc = tmp_path / "cross_subsector.md"
    doc.write_text("my notes\n- [x] Retain\n", encoding="utf-8")
    monkeypatch.setattr(cfg, "DOC", doc)
    monkeypatch.setattr(cfg, "PROTECTED_DIRS", [])
    monkeypatch.setattr(cfg, "PROTECTED_FILES", [])
    runner.main(["--docs-only"])
    assert doc.read_text(encoding="utf-8") == "my notes\n- [x] Retain\n"


@pytest.mark.skipif(not cfg.INPUTS["signals"].exists(), reason="cross-subsector outputs not generated")
def test_loaded_data_is_analysis_period_only_and_config_valid():
    data = P.load_data()
    assert runner.validate_config(data) == []
    assert data["signals"]["obs_date"].max() <= cfg.ANALYSIS_END
    assert (data["signals"]["research_period"] == "analysis").all()
