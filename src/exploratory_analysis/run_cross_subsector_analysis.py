"""Cross-subsector exploratory analysis: relationship graphs + one consolidated document.

    python3 src/exploratory_analysis/run_cross_subsector_analysis.py                     # everything
    python3 src/exploratory_analysis/run_cross_subsector_analysis.py --family demand_transmission
    python3 src/exploratory_analysis/run_cross_subsector_analysis.py --family equipment_demand_transmission
    python3 src/exploratory_analysis/run_cross_subsector_analysis.py --relationship dt_end_market_to_memory
    python3 src/exploratory_analysis/run_cross_subsector_analysis.py --graphs-only       # figures only
    python3 src/exploratory_analysis/run_cross_subsector_analysis.py --docs-only         # create document only

--family accepts a document section (demand_transmission, supply_demand_imbalances,
capacity_investment) or a registry family (e.g. demand_inventory_growth_gap).

Reads only data/signals/cross_subsector/ (and, for nothing but descriptions, the
company list). Only the analysis period is ever plotted or summarized. The
document project-notes/exploratory_analysis.md/cross_subsector.md is created only
when missing or empty; an existing document (observations, reasoning, decisions)
is never rewritten. Figures go to figures/cross_subsector/ under the git-ignored
figures directory.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exploratory_analysis import cross_subsector_config as cfg  # noqa: E402
from exploratory_analysis import cross_subsector_notes as notes  # noqa: E402
from exploratory_analysis import cross_subsector_plotting as P  # noqa: E402
from exploratory_analysis.run_exploratory_analysis import IMG_RE, is_blank, tree_hash  # noqa: E402

LINK_RE = re.compile(r"\]\((figures/[^)]+)\)")
DECISION_RE = re.compile(r"^- \[[ xX]\] (.+)$", re.M)
ALLOWED_DECISIONS = {"Retain", "Deprioritize"}
N_SIGNALS = 63
REASONS = [("insufficient_coverage_due_to_stale", "stale exclusion (>135 days) left a leg below coverage"),
           ("insufficient_coverage", "a leg below minimum coverage"),
           ("insufficient_history", "z warm-up (fewer than 8 prior observations in 12 quarters)"),
           ("", "lagged input not yet available")]


def fig_path(rel: str) -> Path:
    return cfg.FIGURES_DIR / f"{rel}.png"


def fig_ref(rel: str) -> str:
    return str(fig_path(rel).relative_to(cfg.DOC.parent))


def section_of(family: str) -> str:
    return cfg.SECTION_OF[cfg.FAMILIES[family][0]]


def select(reg: pd.DataFrame, families: list[str] | None, rels: list[str] | None) -> list[str]:
    order = list(dict.fromkeys(reg["relationship"]))
    fam = reg.drop_duplicates("relationship").set_index("relationship")["family"]
    keep = order
    if families:
        keep = [r for r in keep if fam[r] in families or section_of(fam[r]) in families]
    if rels:
        keep = [r for r in keep if r in rels]
    return keep


# --------------------------------------------------------------------------- #
# Analysis-period facts (computed from the CSV values, never from figures)
# --------------------------------------------------------------------------- #
def _fmt(v: float, t: str) -> str:
    return f"{v:+.2f}σ" if t == "standardized" else f"{v * 100:+.1f}pp"


def series(data: dict, sig: str) -> pd.Series:
    s = data["signals"]
    return s[s["signal"] == sig].set_index("obs_date")["value"].sort_index()


def facts(data: dict, sig: str, t: str) -> str:
    v = series(data, sig).dropna()
    if v.empty:
        return "No valid analysis-period values."
    ym = v.groupby(v.index.year).mean()
    sc = int((np.sign(v).diff().fillna(0) != 0).sum())
    return (f"Mean {_fmt(v.mean(), t)}; positive in {(v > 0).mean():.0%} of valid quarters; {sc} sign changes. "
            f"Maximum {_fmt(v.max(), t)} at {v.idxmax():%Y-%m-%d}; minimum {_fmt(v.min(), t)} at {v.idxmin():%Y-%m-%d}. "
            "Annual means: " + ", ".join(f"{y} {_fmt(m, t)}" for y, m in ym.items()) + ".")


def _missing_reason(flags: str) -> str:
    f = str(flags)
    for key, txt in REASONS:
        if key in f:
            return txt
    return REASONS[-1][1]


def leg_text(data: dict, term: str, form: str, names: dict) -> str:
    sub, metric = P.leg(term)
    inp = data["inputs"]
    r = inp[(inp["subsector"] == sub) & (inp["metric"] == metric) & (inp["form"] == form) & inp["value"].notna()]
    if r.empty:
        return f"{P.leg_label(term)}: no valid values"
    dom = r["dominant_constituent"].mode().iat[0]
    return (f"{P.leg_label(term)}: {r['n_constituents'].min():.0f}-{r['n_constituents'].max():.0f} constituents, "
            f"largest constituent most often {names.get(dom, dom)} (mean dominance share "
            f"{r['dominance_share'].mean():.2f})")


def accel_identity(data: dict, rel: str) -> tuple[float, int]:
    raw, acc = series(data, f"{rel}__raw"), series(data, f"{rel}__acceleration")
    dr = raw.diff().reindex(acc.index)
    m = acc.notna() & dr.notna()
    return float((np.abs(acc[m] - dr[m]) < 1e-9).mean()), int(m.sum())


def coverage(data: dict, sig: str, rel: str, t: str, row: pd.Series, names: dict) -> str:
    s = data["signals"]
    r = s[s["signal"] == sig].set_index("obs_date").reindex(P.timeline())
    ok = r["value"].notna()
    txt = (f"{int(ok.sum())} of {len(r)} analysis-period quarter ends valid"
           + (f" ({r.index[ok].min():%Y-%m-%d} to {r.index[ok].max():%Y-%m-%d})" if ok.any() else "") + ".")
    miss = r[~ok]
    if len(miss):
        by = {}
        for d, fl in miss["signal_flags"].items():
            by.setdefault(_missing_reason(fl), []).append(d)
        txt += " Missing: " + "; ".join(f"{P.fmt_missing(ds)} ({why})" for why, ds in by.items()) + "."
    form = "a" if t == "acceleration" else "g"
    txt += " Inputs: " + "; ".join(leg_text(data, term, form, names)
                                   for term in (row["first_term"], row["second_term"])) + "."
    if t == "acceleration":
        share, n = accel_identity(data, rel)
        txt += (f" Identity check: equals the change in the raw spread exactly in {share:.0%} of {n} quarters "
                "where both exist.")
    return txt


# --------------------------------------------------------------------------- #
# Document (created once; never rewritten)
# --------------------------------------------------------------------------- #
UNIT_TEXT = {"raw": "percentage points (pp)", "acceleration": "percentage points (pp)",
             "standardized": "z-score units (σ)"}
SUBLABEL = cfg.SUBSECTOR_LABELS


def numbered(reg: pd.DataFrame, rels: list[str]) -> list[tuple[str, str, pd.DataFrame]]:
    out, counters = [], {}
    for rel in rels:
        g = reg[reg["relationship"] == rel]
        sec = cfg.FAMILIES[g["family"].iat[0]][0]
        counters[sec] = counters.get(sec, 0) + 1
        g = g.assign(_o=g["transformation"].map({t: i for i, t in enumerate(cfg.TRANSFORMS)})).sort_values("_o")
        out.append((f"{sec}.{counters[sec]}", rel, g))
    return out


def overview() -> list[str]:
    rc = notes.RECONCILIATION
    return [
        "## 1. Overview", "",
        "### 1.1 Scope", "",
        "This document reviews the 63 Section 3 cross-subsector signals (26 economic relationships × their "
        "raw, acceleration and standardized transformations) over the analysis period. Every signal is a spread "
        "between two subsector aggregates: first term minus second term. Signals are shown exactly as "
        "engineered; nothing is recalculated, smoothed or filled here. No correlations, lead-lag statistics, "
        "information coefficients, returns, composites, models or backtests are computed, and no relationship "
        "is described as causal.", "",
        "### 1.2 Aggregation consistency with Section 2", "",
        "The subsector inputs are the finalized Section 2 within-subsector aggregates "
        "(`data/signals/within_subsector/quarterly_signals.csv`, method `section2_matched_aggregate`):", "",
        "- monetary growth = Σ X_t / Σ X_t−4 − 1 over a matched constituent set (each contributor valid in both "
        "periods; no zero-filling, so membership changes create no artificial growth);",
        "- acceleration = change in aggregate growth computed on one common constituent set using native fiscal lags;",
        "- DIO = Σ average inventory / Σ (COGS / days in period); ΔDIO = DIO_t − DIO_t−4;",
        "- coverage: at least 2 valid companies and at least 2/3 of eligible constituents (companies that have "
        "entered the observable universe and for which the metric is structurally available), with stale "
        "observations (>135 days) excluded;",
        "- combined manufacturing CAPEX is one matched sum over foundry, memory and packaging companies, with "
        "each member subsector meeting its own coverage rule; each company is counted once;",
        "- standardization (Section 4.1) uses only the preceding 12 calendar quarters, with at least 8 valid, "
        "non-repeated observations.", "",
        f"**Reconciliation with the earlier provisional inputs ({rc['date']}).** The cross-subsector signals were "
        "first built on a provisional equal-weighted aggregation and were recalculated once the Section 2 "
        f"aggregates were final. All {rc['n_signals']} signals changed. Valid-observation counts were "
        f"unchanged. The mean absolute change relative to the mean absolute provisional value ranged from "
        f"{rc['rel_change_min']:.2f} to {rc['rel_change_max']:.2f} (median {rc['rel_change_median']:.2f}), and "
        f"{rc['sign_flips']} of {rc['paired_obs']} paired analysis-period observations changed sign. The largest "
        "changes were in " + ", ".join(f"`{x.split(' ')[0]}` {x.split(' ')[1]}" for x in rc["largest"]) + ". "
        "This document was written only after the reconciliation, so every observation below is based on the "
        "Section 2 inputs and no earlier observation or decision needs review.", "",
        "### 1.3 Reading the figures", "",
        "There is one figure per relationship, and each row is one transformation: the two subsector inputs are "
        "on the left (same units) and the spread on the right. Lines join consecutive quarter ends only; a "
        "missing quarter breaks the line. A central-range panel appears below any panel whose extremes would "
        "flatten the rest. Every figure has a coverage table. The demand-inventory efficiency gaps have no raw "
        "spread, because demand growth (%) and ΔDIO (days) are in different units.", "",
        "> **Recommendations in this document are preliminary.** Each signal carries a *Preliminary "
        "recommendation (not researcher-approved)* line. The researcher's decision is recorded only by ticking "
        "one of the two checkboxes, which are left unticked.", ""]


def questions() -> list[str]:
    return ["## 2. Research questions", "",
            "**Primary:** Do the Section 3 spreads between subsector aggregates move through recognisable phases of "
            "the 2015-2021 semiconductor cycle, and which transformations of each relationship carry that "
            "information most clearly?", "", "**Secondary:**", "",
            "- Which spreads reflect structural growth differences (a persistent sign) rather than cyclical "
            "imbalances, and does standardization remove them?",
            "- How much of each spread comes from concentration (one dominant constituent) or from acquisitions "
            "inside a single company?",
            "- Which variants are redundant by construction, and which relationships are complementary?",
            "- Where do coverage, stale exclusion and the standardization warm-up limit the usable history?", ""]


def summary_table(data: dict, items) -> list[str]:
    L = ["## 3. Signal summary table", "",
         "| Signal | Data Column | Signal Family | Source Subsector | Receiving Subsector | Frequency | Units | "
         "Valid Observations |", "|---|---|---|---|---|---|---|---|"]
    for _, rel, g in items:
        for _, r in g.iterrows():
            n = int(series(data, r["signal_name"]).notna().sum())
            L.append(f"| {r['title']} ({r['transformation']}) | `{r['signal_name']}` | {r['family']} | "
                     f"{SUBLABEL[r['source_subsector']]} | {SUBLABEL[r['receiving_subsector']]} | quarterly | "
                     f"{UNIT_TEXT[r['transformation']]} | {n} of 28 |")
    return L + [""]


def signal_blocks(data: dict, items, names: dict) -> list[str]:
    L = ["## 4. Individual signal analysis", ""]
    sec_seen = None
    for num, rel, g in items:
        h = g.iloc[0]
        sec = num.rsplit(".", 1)[0]
        if sec != sec_seen:
            L += [f"## {sec} {cfg.SECTIONS[cfg.SECTION_OF[sec]][1]}", ""]
            sec_seen = sec
        n = notes.NOTES[rel]
        L += [f"### {num} {h['title']}", "",
              f"*Family:* {cfg.FAMILIES[h['family']][2]} (Section {h['section']})  ·  *First term:* "
              f"{P.leg_label(h['first_term'])}  ·  *Second term:* {P.leg_label(h['second_term'])}", "",
              f"![{h['title']}]({fig_ref(rel)})", ""]
        for k, (_, r) in enumerate(g.iterrows(), 1):
            t, sig = r["transformation"], r["signal_name"]
            rec, why = n["rec"][t]
            row_lab = cfg.TRANSFORM_LABELS[t]
            obs = n["obs"] + (f" {n[t]}" if t in n else "")
            L += [f"#### {num}.{k} {h['title']}: {t}", "",
                  f"**Signal:** `{sig}`", "",
                  f"**Formula:** `{r['relationship_formula']}`; {r['transformation_formula']}", "",
                  f"**Economic rationale:** {r['economic_hypothesis']} {r['interpretation']}", "",
                  f"**Hypothesis:** {cfg.HYPOTHESES[rel]} {cfg.TRANSFORM_HYPOTHESIS[t]}", "",
                  f"**Historical signal plot:** [{rel}.png, row “{row_lab}”]({fig_ref(rel)})", "",
                  f"**Data coverage:** {coverage(data, sig, rel, t, r, names)}", "",
                  "**Observations and Economic Reasoning:**", "",
                  f"> *Analysis-period facts:* {facts(data, sig, t)}", ">", f"> {obs}", "",
                  f"*Preliminary recommendation (not researcher-approved):* {rec}: {why}", "",
                  "**Decision:**", "- [ ] Retain", "- [ ] Deprioritize", "", "---", ""]
    return L


def final_summary(items) -> list[str]:
    L = ["## 5. Final summary", "", "### 5.1 Decision table", "",
         "The researcher decision column is filled in by the researcher; the preliminary column is a suggestion only.",
         "", "| Signal | Preliminary recommendation | Researcher decision | Reasoning |", "|---|---|---|---|"]
    for _, rel, g in items:
        for _, r in g.iterrows():
            rec, why = notes.NOTES[rel]["rec"][r["transformation"]]
            L.append(f"| `{r['signal_name']}` | {rec} | | {why.replace('|', '&#124;')} |")
    for head, lst in (("5.2 Key findings", notes.KEY_FINDINGS),
                      ("5.3 Redundant or complementary signals", notes.REDUNDANT),
                      ("5.4 Data limitations", notes.LIMITATIONS),
                      ("5.5 Lead-lag hypotheses for later testing (not tested here)", notes.LEAD_LAG)):
        L += ["", f"### {head}", ""] + [f"- {x}" for x in lst]
    return L + [""]


def render_document(data: dict, rels: list[str], names: dict) -> str:
    items = numbered(data["registry"], rels)
    L = ["# Cross-Subsector Exploratory Signal Analysis", "",
         "> **Analysis period only.** Every graph, count and statistic uses observation dates 2015-03-31 to "
         "2021-12-31 with all inputs available between 2015-01-01 and 2021-12-31. The 2022-2026 testing period is "
         "held out: it is not plotted, summarized or used for selection.", "",
         "> Figures are derived from licensed LSEG/Refinitiv data and are stored only locally (the figures "
         "directory is git-ignored). Regenerate them with "
         "`python3 src/exploratory_analysis/run_cross_subsector_analysis.py --graphs-only`.", ""]
    L += overview() + questions() + summary_table(data, items) + signal_blocks(data, items, names)
    L += final_summary(items)
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_config(data: dict) -> list[str]:
    errs, reg = [], data["registry"]
    if reg["signal_name"].nunique() != N_SIGNALS:
        errs.append(f"registry has {reg['signal_name'].nunique()} signals, expected {N_SIGNALS}")
    for rel, g in reg.groupby("relationship"):
        if rel not in cfg.HYPOTHESES:
            errs.append(f"{rel}: no hypothesis")
        if rel not in notes.NOTES:
            errs.append(f"{rel}: no research notes")
            continue
        for t in g["transformation"]:
            if t not in notes.NOTES[rel]["rec"]:
                errs.append(f"{rel}: no preliminary recommendation for {t}")
            elif notes.NOTES[rel]["rec"][t][0] not in ALLOWED_DECISIONS:
                errs.append(f"{rel}/{t}: recommendation not Retain/Deprioritize")
        if g["family"].iat[0] not in cfg.FAMILIES:
            errs.append(f"{rel}: family not configured")
    for k in ("signals", "inputs"):
        d = data[k]["obs_date"]
        if len(d) and not d.between(cfg.ANALYSIS_START, cfg.ANALYSIS_END).all():
            errs.append(f"{k}: rows outside the analysis period were loaded")
    if data["registry"]["aggregation_provisional"].astype(bool).any():
        errs.append("registry still marks provisional aggregation")
    return errs


def validate_document(text: str) -> list[str]:
    errs = []
    for ref in set(IMG_RE.findall(text)) | set(LINK_RE.findall(text)):
        if not (cfg.DOC.parent / ref).exists():
            errs.append(f"document link does not resolve: {ref}")
    sigs = re.findall(r"^\*\*Signal:\*\* `([^`]+)`", text, re.M)
    if len(sigs) != N_SIGNALS or len(set(sigs)) != N_SIGNALS:
        errs.append(f"document has {len(set(sigs))} distinct signal blocks, expected {N_SIGNALS}")
    bad = {d.strip() for d in DECISION_RE.findall(text)} - ALLOWED_DECISIONS
    if bad:
        errs.append(f"decision options other than Retain/Deprioritize: {sorted(bad)}")
    dates = set(re.findall(r"\b202[2-6]-\d\d-\d\d\b", text)) - {notes.RECONCILIATION["date"]}   # run date only
    if dates:
        errs.append(f"document mentions testing-period dates: {sorted(dates)[:5]}")
    return errs


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fams = sorted(set(cfg.FAMILIES) | set(cfg.SECTIONS))
    ap.add_argument("--family", choices=fams, action="append", help="limit graphs to a section or family")
    ap.add_argument("--relationship", action="append", help="limit graphs to a relationship (repeatable)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--graphs-only", action="store_true", help="regenerate figures; do not touch the document")
    g.add_argument("--docs-only", action="store_true", help="create the document if missing; draw nothing")
    args = ap.parse_args(argv)

    before = tree_hash(cfg.PROTECTED_DIRS + cfg.PROTECTED_FILES)
    doc_before = None if is_blank(cfg.DOC) else cfg.DOC.read_bytes()
    data = P.load_data()
    errors = validate_config(data)
    if errors:
        print("CONFIGURATION ERRORS:\n  " + "\n  ".join(errors))
        return 1
    rels = select(data["registry"], args.family, args.relationship)
    unknown = set(args.relationship or []) - set(data["registry"]["relationship"])
    if unknown or not rels:
        print(f"Nothing selected (unknown relationships: {sorted(unknown)})")
        return 1
    comp = pd.read_csv(cfg.INPUTS["companies"])
    names = dict(zip(comp["ric"], comp["company"]))

    issues, rows = [], []
    if not args.docs_only:
        for rel in rels:
            spec = P.relationship_figure(data, rel)
            man = P.draw(spec, fig_path(rel))
            for pnl in man["panels"]:
                for key, n_valid in pnl["valid"].items():
                    rows.append({"relationship": rel, "row": pnl["row"], "panel": pnl["panel"], "line": key,
                                 "unit": pnl["unit"], "valid_obs": n_valid, "plotted_points": pnl["plotted"][key],
                                 "zoom_panel": pnl["zoom"], "figure": fig_ref(rel)})
                    if pnl["plotted"][key] != n_valid:
                        issues.append(f"{rel}/{key}: plotted {pnl['plotted'][key]} != valid {n_valid}")
            print(f"  {rel:40s} rows={len(spec.rows)}  beyond-zoom={man['beyond_zoom']}")
        mf = pd.DataFrame(rows)
        if cfg.MANIFEST.exists() and (args.family or args.relationship):
            old = pd.read_csv(cfg.MANIFEST)
            mf = pd.concat([old[~old["relationship"].isin(rels)], mf], ignore_index=True)
        mf.to_csv(cfg.MANIFEST, index=False)

    created = False
    if not args.graphs_only and doc_before is None:
        all_rels = select(data["registry"], None, None)
        cfg.DOC.write_text(render_document(data, all_rels, names), encoding="utf-8")
        created = True

    if not is_blank(cfg.DOC):
        issues += validate_document(cfg.DOC.read_text(encoding="utf-8"))
    elif not args.graphs_only:
        issues.append("document missing")
    if doc_before is not None and cfg.DOC.read_bytes() != doc_before:
        issues.append("existing document was modified (must never happen)")
    after = tree_hash(cfg.PROTECTED_DIRS + cfg.PROTECTED_FILES)
    if before != after:
        issues.append(f"protected inputs changed: {sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))[:10]}")

    print(f"\nFigures generated: {0 if args.docs_only else len(rels)}   document "
          f"{'created' if created else 'preserved (not rewritten)' if doc_before else 'not created'}: "
          f"{cfg.DOC.relative_to(cfg.ROOT) if cfg.DOC.is_relative_to(cfg.ROOT) else cfg.DOC}")
    print(f"Protected files hashed: {len(before)} (unchanged: {before == after})")
    if issues:
        print("VALIDATION ISSUES:\n  " + "\n  ".join(issues))
        return 1
    print("Validation: all checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
