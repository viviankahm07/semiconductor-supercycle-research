"""Consolidated signal selection: researcher decisions from the exploratory documents.

The seven exploratory analysis documents are the authoritative source and are only
read. For each signal the decision in the document's final summary table is
compared with the ticked checkbox in its signal block; when they disagree, or a
checkbox is missing or multiple, the table decision is used provisionally and
the conflict is reported (SA-12). Only Retain and Deprioritize are valid.

Company-level decisions are subsector-specific: one entry per (signal, subsector).
Cross-subsector decisions are variant-specific (raw / acceleration / standardized).
A dependency map lists every company-level / within-subsector input of a retained
cross-subsector signal, with its standalone decision, so deprioritized inputs are
kept.

Public fallback: the exploratory documents are private. When none of them records a
decision (absent, or only the blank templates written by the exploratory runner), the
committed config/signal_selection.json is validated and used unchanged. It is never
rebuilt from data and never overwritten in that case.
"""
from __future__ import annotations

import json
import re

import pandas as pd

from signal_engineering import subsector_config as cfg
from signal_engineering.common import SignalError

VALID = ("Retain", "Deprioritize")
FROM_DOCUMENTS, FROM_COMMITTED = "exploratory_documents", "committed_selection"
SUB_TABLE_RE = re.compile(r"^\|\s*`([a-z0-9_]+)`\s*\|\s*([^|]*?)\s*\|", re.M)
CROSS_TABLE_RE = re.compile(r"^\|\s*`([a-z0-9_]+)`\s*\|\s*[^|]*?\|\s*([^|]*?)\s*\|", re.M)
BLOCK_RE = re.compile(r"^\*\*Signal:\*\* `([a-z0-9_]+)`", re.M)
TICK_RE = re.compile(r"^- \[[xX]\] (.+?)\s*$", re.M)
DEP_RE = re.compile(r"([a-z_]+)\.([a-z0-9_]+)")


# --------------------------------------------------------------------------- #
# Parsing (read-only)
# --------------------------------------------------------------------------- #
def _summary_section(text: str, cross: bool) -> str:
    """Text of the final summary section (## 6. for subsectors, ### 5.1 for cross-subsector)."""
    head = r"^### 5\.1 " if cross else r"^## 6\. "
    m = re.search(head, text, re.M)
    if not m:
        return ""
    rest = text[m.end():]
    nxt = re.search(r"^### " if cross else r"^## ", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


def table_decisions(text: str, cross: bool) -> dict[str, str]:
    rx = CROSS_TABLE_RE if cross else SUB_TABLE_RE
    return {m.group(1): m.group(2).strip() for m in rx.finditer(_summary_section(text, cross))}


def checkbox_decisions(text: str) -> dict[str, list[str]]:
    out = {}
    starts = [(m.start(), m.group(1)) for m in BLOCK_RE.finditer(text)]
    for k, (pos, sig) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(text)
        block = text[pos:end].split("\n---")[0]
        out[sig] = TICK_RE.findall(block)
    return out


def reconcile(doc: str, table: dict[str, str], boxes: dict[str, list[str]]) -> tuple[dict, list[dict]]:
    """-> ({signal: decision or None}, conflicts)."""
    dec, conflicts = {}, []
    for sig in sorted(set(table) | set(boxes)):
        t, b = table.get(sig), boxes.get(sig)
        chosen, issue = None, None
        if t in VALID:
            chosen = t
            if b is None:
                issue = "no signal block / checkboxes"
            elif len(b) != 1:
                issue = f"{len(b)} checkboxes ticked {b}"
            elif b[0] != t:
                issue = f"summary table '{t}' but checkbox '{b[0]}'"
        elif b and len(b) == 1 and b[0] in VALID:
            chosen = b[0]
            issue = f"summary table entry missing or invalid ({t!r}); checkbox '{b[0]}' used"
        else:
            issue = f"no valid decision (table {t!r}, checkboxes {b})"
        dec[sig] = chosen
        if issue:
            conflicts.append({"document": doc, "signal": sig, "table": t, "checkboxes": b, "used": chosen,
                              "issue": issue})
    return dec, conflicts


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def _std_company(sig: str, freq: str, decision: str) -> str:
    if decision != "Retain":
        return "not standardized (deprioritized; raw values kept in the existing datasets)"
    if sig in cfg.ALREADY_STANDARDIZED:
        return "none: already standardized at company level (existing methodology kept)"
    if freq.startswith("quarterly"):
        return (f"company rolling z over the previous {cfg.Q_LOOKBACK} fiscal quarters (min {cfg.Q_MIN_OBS} valid, "
                f"ddof {cfg.DDOF}, distinct native quarterly observations available before use)")
    return (f"company rolling z over the previous {cfg.M_LOOKBACK} calendar months (min {cfg.M_MIN_OBS} valid, "
            f"ddof {cfg.DDOF}, prior month-ends only)")


def _std_cross(transformation: str, decision: str) -> str:
    if decision != "Retain":
        return "not used (deprioritized; kept in data/signals/cross_subsector)"
    if transformation == "standardized":
        return "already standardized (Section 4.1 leg-level z spread); not standardized again"
    return (f"raw value kept; series-level z added over the preceding {cfg.XS_LOOKBACK} calendar quarters "
            f"(min {cfg.XS_MIN_OBS}, prior observations only)")


def expand_dependency(sub: str, sig: str) -> list[tuple[str, str]]:
    from signal_engineering.within_subsector import config as ws
    if sub == ws.COMBINED:
        return [(m, sig) for m in ws.MANUFACTURING_SUBSECTORS]
    return [(sub, sig)]


def build(schema: pd.DataFrame, registry: pd.DataFrame, texts: dict[str, str] | None = None) -> dict:
    texts = texts or {k: p.read_text(encoding="utf-8") for k, p in {**cfg.DOC_FILES,
                                                                    "cross_subsector": cfg.CROSS_DOC}.items()}
    sch = schema.set_index("signal_name")
    entries, conflicts, company_dec = [], [], {}
    for sub in cfg.SUBSECTORS:
        dec, conf = reconcile(f"{sub}.md", table_decisions(texts[sub], False), checkbox_decisions(texts[sub]))
        conflicts += conf
        for sig, d in dec.items():
            company_dec[(sub, sig)] = d
            if sig not in sch.index:
                conflicts.append({"document": f"{sub}.md", "signal": sig, "table": d, "checkboxes": None,
                                  "used": d, "issue": "signal not in company-level signal_schema.csv"})
                continue
            r = sch.loc[sig]
            freq = str(r["native_calculation_frequency"])
            entries.append({
                "signal": sig, "level": "company", "variant": None, "family": r["signal_category"],
                "subsectors": [sub], "source_subsector": None, "target_subsector": sub,
                "decision": d, "economic_interpretation": r["economic_interpretation"],
                "native_frequency": "quarterly" if freq.startswith("quarterly") else freq,
                "units": r["units"], "standardization": _std_company(sig, freq, d),
                "availability": r["availability_methodology"], "source_document": f"{sub}.md"})
    reg = registry.set_index("signal_name")
    dec, conf = reconcile("cross_subsector.md", table_decisions(texts["cross_subsector"], True),
                          checkbox_decisions(texts["cross_subsector"]))
    conflicts += conf
    for sig, d in dec.items():
        if sig not in reg.index:
            conflicts.append({"document": "cross_subsector.md", "signal": sig, "table": d, "checkboxes": None,
                              "used": d, "issue": "signal not in cross-subsector signal_dependencies.csv"})
            continue
        r = reg.loc[sig]
        entries.append({
            "signal": sig, "level": "cross_subsector", "variant": r["transformation"], "family": r["family"],
            "subsectors": [r["receiving_subsector"]], "source_subsector": r["source_subsector"],
            "target_subsector": r["receiving_subsector"], "decision": d,
            "economic_interpretation": f"{r['economic_hypothesis']} {r['interpretation']}",
            "native_frequency": "quarterly (calendar quarter-end observation dates)",
            "units": "z-score units" if r["transformation"] == "standardized" else "decimal spread (0.10 = 10pp)",
            "formula": f"{r['relationship_formula']}; {r['transformation_formula']}",
            "standardization": _std_cross(r["transformation"], d), "availability": r["availability"],
            "source_document": "cross_subsector.md"})
    for sig in sorted(set(reg.index) - set(dec)):
        conflicts.append({"document": "cross_subsector.md", "signal": sig, "table": None, "checkboxes": None,
                          "used": None, "issue": "cross-subsector signal has no decision"})
    deps = dependencies(entries, registry, company_dec)
    return {"_description": "Generated by src/signal_engineering/signal_selection.py from the exploratory analysis "
                            "documents (read-only). Do not edit by hand: change the documents and rerun.",
            "decision_rule": cfg.DECISIONS["SA-12"], "entries": entries, "dependencies": deps,
            "conflicts": conflicts}


def dependencies(entries: list[dict], registry: pd.DataFrame, company_dec: dict) -> list[dict]:
    reg = registry.set_index("signal_name")
    need: dict[tuple[str, str], dict] = {}
    for e in entries:
        if e["level"] != "cross_subsector" or e["decision"] != "Retain":
            continue
        for sub, sig in DEP_RE.findall(str(reg.loc[e["signal"], "required_within_subsector_signals"])):
            for s2, g2 in expand_dependency(sub, sig):
                d = need.setdefault((s2, g2), {"subsector": s2, "signal": g2, "required_by": [],
                                               "within_subsector_aggregate": f"{sub}.{sig}"})
                d["required_by"].append(e["signal"])
    out = []
    for (sub, sig), d in sorted(need.items()):
        sd = company_dec.get((sub, sig))
        d["standalone_decision"] = sd or "not evaluated in the subsector exploratory analysis"
        d["required_by"] = sorted(set(d["required_by"]))
        d["preserved_in"] = ("data/signals/within_subsector/quarterly_signals.csv (Section 2 raw aggregate, "
                             f"{d['within_subsector_aggregate']}) and data/signals/company_level (company values)")
        out.append(d)
    return out


# --------------------------------------------------------------------------- #
# Accessors and summary
# --------------------------------------------------------------------------- #
def load(path=None) -> dict:
    return json.loads((path or cfg.SELECTION_FILE).read_text(encoding="utf-8"))


def documents_available(doc_files: dict | None = None) -> bool:
    """True if at least one exploratory document exists and records a valid decision.

    Default: all seven documents. Blank templates do not count. When only some documents hold
    decisions this is still True, so an incomplete set fails in the parser instead of being
    silently mixed with the committed selection."""
    files = {**cfg.DOC_FILES, "cross_subsector": cfg.CROSS_DOC} if doc_files is None else doc_files
    for name, path in files.items():
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        table = table_decisions(text, cross=name == "cross_subsector").values()
        boxes = (d for ticks in checkbox_decisions(text).values() for d in ticks)
        if any(d in VALID for d in (*table, *boxes)):
            return True
    return False


def committed_errors(sel: dict) -> list[str]:
    """Structural problems of a committed selection (no data needed)."""
    missing = {"entries", "dependencies", "conflicts"} - set(sel)
    if missing:
        return [f"missing sections {sorted(missing)}"]
    errs, seen = [], set()
    for e in sel["entries"]:
        absent = {"signal", "level", "decision", "target_subsector"} - set(e)
        if absent:
            errs.append(f"entry {e.get('signal')!r}: missing fields {sorted(absent)}")
            continue
        key = (e["level"], e["target_subsector"], e["signal"])
        if e["level"] not in ("company", "cross_subsector"):
            errs.append(f"{key}: unknown level")
        if e["decision"] not in VALID:
            errs.append(f"{key}: decision {e['decision']!r} is not one of {VALID}")
        if e["target_subsector"] not in cfg.SUBSECTORS:
            errs.append(f"{key}: unknown subsector")
        if key in seen:
            errs.append(f"{key}: duplicate entry")
        seen.add(key)
    errs += [f"{s}: no company-level decision" for s in cfg.SUBSECTORS if not any(k[:2] == ("company", s) for k in seen)]
    return errs


def validate_committed(sel: dict, schema: pd.DataFrame, registry: pd.DataFrame) -> list[str]:
    """Problems of a committed selection against the signal schema and the cross-subsector registry."""
    errs = committed_errors(sel)
    if errs:
        return errs
    company = {(e["target_subsector"], e["signal"]): e["decision"] for e in sel["entries"] if e["level"] == "company"}
    cross = {e["signal"] for e in sel["entries"] if e["level"] == "cross_subsector"}
    known, reg = set(schema["signal_name"]), set(registry["signal_name"])
    errs += [f"company signal not in the signal schema: {s}" for s in sorted({k[1] for k in company} - known)]
    errs += [f"cross-subsector signal not in the registry: {s}" for s in sorted(cross - reg)]
    errs += [f"cross-subsector signal without a committed decision: {s}" for s in sorted(reg - cross)]
    if not errs and dependencies(sel["entries"], registry, company) != sel["dependencies"]:
        errs.append("committed dependencies differ from the cross-subsector registry")
    return errs


def load_committed(path=None) -> dict:
    """The committed selection, structurally validated. Raises SignalError if absent or invalid."""
    path = path or cfg.SELECTION_FILE
    if not path.exists():
        raise SignalError(f"no exploratory documents with decisions and no committed selection at {path}")
    sel = load(path)
    errs = committed_errors(sel)
    if errs:
        raise SignalError(f"invalid committed selection {path.name}: " + "; ".join(errs[:10]))
    return sel


def committed_company_decisions(subsector: str, path=None) -> dict[str, str]:
    return {e["signal"]: e["decision"] for e in load_committed(path)["entries"]
            if e["level"] == "company" and e["target_subsector"] == subsector}


def resolve(schema: pd.DataFrame, registry: pd.DataFrame) -> tuple[dict, str]:
    """(selection, source): parsed from the documents when available, else the committed file unchanged."""
    if documents_available():
        return build(schema, registry), FROM_DOCUMENTS
    sel = load_committed()
    errs = validate_committed(sel, schema, registry)
    if errs:
        raise SignalError(f"invalid committed selection {cfg.SELECTION_FILE.name}: " + "; ".join(errs[:10]))
    return sel, FROM_COMMITTED


def retained_company(sel: dict) -> dict[str, list[str]]:
    out = {s: [] for s in cfg.SUBSECTORS}
    for e in sel["entries"]:
        if e["level"] == "company" and e["decision"] == "Retain":
            out[e["target_subsector"]].append(e["signal"])
    return {s: sorted(v) for s, v in out.items()}


def retained_cross(sel: dict) -> list[dict]:
    return [e for e in sel["entries"] if e["level"] == "cross_subsector" and e["decision"] == "Retain"]


def summary_markdown(sel: dict) -> str:
    L = ["# Signal selection summary", "",
         "Generated from the exploratory analysis documents by `src/signal_engineering/signal_selection.py`; "
         "the machine-readable version is `config/signal_selection.json`.", "",
         "## Company-level signals by subsector", "", "| Subsector | Retained | Deprioritized |", "|---|---|---|"]
    for sub in cfg.SUBSECTORS:
        es = [e for e in sel["entries"] if e["level"] == "company" and e["target_subsector"] == sub]
        r = sorted(e["signal"] for e in es if e["decision"] == "Retain")
        d = sorted(e["signal"] for e in es if e["decision"] == "Deprioritize")
        L.append(f"| {sub} | {len(r)}: " + ", ".join(f"`{x}`" for x in r) + f" | {len(d)}: "
                 + ", ".join(f"`{x}`" for x in d) + " |")
    xs = [e for e in sel["entries"] if e["level"] == "cross_subsector"]
    L += ["", "## Cross-subsector signals", "", "| Signal | Variant | Source → target | Decision |", "|---|---|---|---|"]
    L += [f"| `{e['signal']}` | {e['variant']} | {e['source_subsector']} → {e['target_subsector']} | {e['decision']} |"
          for e in xs]
    n_r = sum(e["decision"] == "Retain" for e in xs)
    L += ["", f"Retained {n_r}, deprioritized {len(xs) - n_r}.", "",
          "## Dependencies required by retained cross-subsector signals", "",
          "| Subsector | Company-level signal | Standalone decision | Required by |", "|---|---|---|---|"]
    L += [f"| {d['subsector']} | `{d['signal']}` | {d['standalone_decision']} | "
          + ", ".join(f"`{x}`" for x in d["required_by"]) + " |" for d in sel["dependencies"]]
    L += ["", "## Conflicting or missing decisions", ""]
    L += [f"- `{c['signal']}` ({c['document']}): {c['issue']}; used: {c['used']}" for c in sel["conflicts"]] \
        or ["- none"]
    return "\n".join(L) + "\n"
