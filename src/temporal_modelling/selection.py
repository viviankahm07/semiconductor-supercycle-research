"""Final relationship selection: config/temporal_relationship_selection.json.

The selection file is the persistent source of truth for researcher decisions, research
priorities and interpretation text. The pipeline never writes it; it only reads it and
applies it to the master results table (final_decision, researcher_notes), the category
documents (interpretation and decision blocks) and relationship_selection_summary.csv.
No statistic is read from or written to this file except the evidence class, which is
checked against the master table for consistency.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from temporal_modelling import config as cfg

SELECTION_FILE = cfg.TEMPORAL_SELECTION_FILE
DECISIONS = ("Retain", "Deprioritize")
PRIORITIES = ("high", "secondary", "tentative")
APPROVED_RETAINED = {"TR-W02", "TR-W03", "TR-W04", "TR-W05", "TR-W06", "TR-W08", "TR-W11", "TR-W13",
                     "TR-S05", "TR-S07", "TR-S11"}


def load(path: Path = SELECTION_FILE) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def by_id(sel: dict) -> dict[str, dict]:
    return {r["id"]: r for r in sel["relationships"]}


def decisions(sel: dict | None) -> dict[str, str]:
    return {} if not sel else {r["id"]: r["final_decision"] for r in sel["relationships"]}


def validate(sel: dict, registry: dict, master: pd.DataFrame | None = None,
             signals: set[tuple[str, str]] | None = None) -> list[str]:
    """Return a list of errors (empty = consistent)."""
    err: list[str] = []
    reg = {r["id"]: r for r in registry["relationships"]}
    rels = sel.get("relationships", [])
    ids = [r["id"] for r in rels]
    if len(ids) != len(set(ids)):
        err.append("duplicate relationship ids")
    if set(ids) != set(reg):
        err.append(f"ids differ from registry: missing {sorted(set(reg) - set(ids))}, extra {sorted(set(ids) - set(reg))}")
    retained = {r["id"] for r in rels if r.get("final_decision") == "Retain"}
    if retained != APPROVED_RETAINED:
        err.append(f"retained set differs from the approved list: {sorted(retained ^ APPROVED_RETAINED)}")
    pri = sel.get("research_priorities", {})
    pri_ids = [i for k in PRIORITIES for i in pri.get(k, [])]
    if sorted(pri_ids) != sorted(retained):
        err.append("research_priorities do not list exactly the retained relationships")
    for r in rels:
        rid = r["id"]
        g = reg.get(rid)
        if r.get("final_decision") not in DECISIONS:
            err.append(f"{rid}: invalid decision {r.get('final_decision')!r}")
        if r.get("final_decision") == "Retain":
            if r.get("research_priority") not in PRIORITIES:
                err.append(f"{rid}: retained without a valid priority")
            elif rid not in pri.get(r["research_priority"], []):
                err.append(f"{rid}: priority conflicts with research_priorities")
        elif r.get("research_priority") is not None:
            err.append(f"{rid}: deprioritized relationship has a priority")
        n = len(r.get("statistical_rationale", [])) + 2
        if not (r.get("statistical_rationale") and r.get("decision_rationale") and 3 <= n <= 5):
            err.append(f"{rid}: interpretation must have 2-5 bullets with a decision rationale")
        if g is None:
            continue
        checks = {"category": g["category"], "predetermined_lag": g["economic_prior_lag"], "lag_units": g["lag_units"],
                  "expected_direction": g["expected_direction"], "primary_variant": g["source_variant"]}
        for k, v in checks.items():
            if r.get(k) != v:
                err.append(f"{rid}: {k} {r.get(k)!r} != registry {v!r}")
        for role in ("source", "target"):
            for k in ("subsector", "signal", "variant"):
                if r[role].get(k) != g[f"{role}_{k}"]:
                    err.append(f"{rid}: {role}.{k} differs from registry")
        if r.get("aggregation_method") != cfg.PRIMARY_METHOD:
            err.append(f"{rid}: aggregation method {r.get('aggregation_method')} is not the primary method")
        if signals is not None and r.get("final_decision") == "Retain":
            for role in ("source", "target"):
                s = g[role]
                if s["level"] != "cross_subsector" and (r[role]["subsector"], r[role]["signal"]) not in signals:
                    err.append(f"{rid}: {role} signal {r[role]['subsector']}.{r[role]['signal']} not in the signal panel")
    c = sel.get("counts", {})
    sup = {r["id"] for r in rels if r.get("final_decision") == "Retain" and r.get("statistical_evidence_class") == "supported"}
    if (c.get("retained"), c.get("deprioritized")) != (len(retained), len(ids) - len(retained)):
        err.append("counts.retained / deprioritized inconsistent")
    if (c.get("retained_statistically_supported"), c.get("retained_exploratory")) != (len(sup), len(retained) - len(sup)):
        err.append("counts of supported / exploratory retained inconsistent")
    for cat, v in c.get("by_category", {}).items():
        rr = [r for r in rels if r["category"] == cat]
        if v != {"retained": sum(r["final_decision"] == "Retain" for r in rr),
                 "deprioritized": sum(r["final_decision"] == "Deprioritize" for r in rr)}:
            err.append(f"counts.by_category.{cat} inconsistent")
    for r in rels:
        want = None if r["final_decision"] == "Deprioritize" else \
            ("statistically_supported" if r.get("statistical_evidence_class") == "supported" else "exploratory")
        if r.get("retained_basis") != want:
            err.append(f"{r['id']}: retained_basis inconsistent")
    if master is not None and not master.empty:
        m = master.set_index("relationship_id")
        for r in rels:
            if r["id"] in m.index and m.loc[r["id"], "statistical_evidence_class"] != r.get("statistical_evidence_class"):
                err.append(f"{r['id']}: evidence class differs from master "
                           f"({r.get('statistical_evidence_class')} vs {m.loc[r['id'], 'statistical_evidence_class']})")
    return err


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def bullets(entry: dict) -> list[str]:
    out = list(entry["statistical_rationale"])
    out.append("Limitations: " + "; ".join(entry["limitations"]) + ".")
    out.append(entry["decision_rationale"])
    return out


def notes_markdown(entry: dict) -> str:
    return "\n".join(f"- {b}" for b in bullets(entry))


def notes_text(entry: dict) -> str:
    """Single-line researcher note for the master CSV."""
    return " ".join(bullets(entry))


def decision_markdown(entry: dict) -> str:
    if entry["final_decision"] == "Retain":
        return f"- [x] Retain — research priority: {entry['research_priority']}\n- [ ] Deprioritize"
    return "- [ ] Retain\n- [x] Deprioritize"


def blocks(sel: dict | None) -> dict[tuple[str, str], str]:
    if not sel:
        return {}
    out = {}
    for e in sel["relationships"]:
        out[("researcher-notes", e["id"])] = notes_markdown(e)
        out[("decision", e["id"])] = decision_markdown(e)
    return out


def apply_to_master(master: pd.DataFrame, sel: dict | None) -> pd.DataFrame:
    """Set final_decision / researcher_notes from the selection; every other column untouched."""
    if not sel:
        return master
    b = by_id(sel)
    m = master.copy()
    m["final_decision"] = m["relationship_id"].map(lambda i: b[i]["final_decision"] if i in b else "").astype(object)
    m["researcher_notes"] = m["relationship_id"].map(lambda i: notes_text(b[i]) if i in b else "").astype(object)
    return m


SUMMARY_STATS = ["n_matched_pairs", "prior_lag_pearson", "prior_lag_spearman", "prior_lag_boot_lo", "prior_lag_boot_hi",
                 "q_confirmatory_bh", "rolling_stability", "incremental_adj_r2", "chrono_n_forecasts",
                 "chrono_mae_improvement", "mcw_pearson"]


def summary_frame(sel: dict, master: pd.DataFrame) -> pd.DataFrame:
    m = master.set_index("relationship_id")
    rows = []
    for e in sel["relationships"]:
        r = m.loc[e["id"]] if e["id"] in m.index else None
        row = {"relationship_id": e["id"], "category": e["category"], "registry_priority": e["registry_priority"],
               "source_subsector": e["source"]["subsector"], "source_signal": e["source"]["signal"],
               "target_subsector": e["target"]["subsector"], "target_signal": e["target"]["signal"],
               "frequency_alignment": e["frequency_alignment"], "primary_variant": e["primary_variant"],
               "aggregation_method": e["aggregation_method"], "predetermined_lag": e["predetermined_lag"],
               "lag_units": e["lag_units"], "expected_direction": e["expected_direction"],
               "statistical_evidence_class": e["statistical_evidence_class"], "final_decision": e["final_decision"],
               "retained_basis": e["retained_basis"] or "", "research_priority": e["research_priority"] or ""}
        for c in SUMMARY_STATS:
            row[c] = None if r is None else r.get(c)
        row["decision_rationale"] = e["decision_rationale"]
        row["limitations"] = "; ".join(e["limitations"])
        rows.append(row)
    return pd.DataFrame(rows)
