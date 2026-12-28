"""Exploratory analysis runner: analysis-period graphs + subsector research documents.

    python3 src/exploratory_analysis/run_exploratory_analysis.py                  # all subsectors
    python3 src/exploratory_analysis/run_exploratory_analysis.py --subsector memory
    python3 src/exploratory_analysis/run_exploratory_analysis.py --graphs-only    # regenerate figures only
    python3 src/exploratory_analysis/run_exploratory_analysis.py --docs-only      # create missing documents only

The run reads only data/signals/company_level/ outputs; it recalculates nothing.
Documents are created only when the file is missing or empty: an existing
document (your observations, reasoning and decision checkboxes) is never
rewritten. Figures are always regenerated.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exploratory_analysis import config, plotting  # noqa: E402

IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


# --------------------------------------------------------------------------- #
# Integrity
# --------------------------------------------------------------------------- #
def tree_hash(paths: list[Path]) -> dict[str, str]:
    out = {}
    for p in paths:
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
        for f in files:
            out[str(f.relative_to(config.ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def doc_path(subsector: str) -> Path:
    return config.DOCS_DIR / f"{subsector}.md"


def fig_path(subsector: str, signal: str) -> Path:
    return config.FIGURES_DIR / subsector / f"{signal}.png"


def is_blank(p: Path) -> bool:
    return (not p.exists()) or p.read_text(encoding="utf-8").strip() == ""


# --------------------------------------------------------------------------- #
# Configuration validation
# --------------------------------------------------------------------------- #
def validate_config(data: dict, subsectors: list[str]) -> list[str]:
    errs = []
    schema, q, m, comp = data["schema"], data["quarterly"], data["monthly"], data["companies"]
    q_signals = set(q["signal"].unique())
    for sub in subsectors:
        cfg = config.SUBSECTORS[sub]
        listed = set(comp.index[comp["subsector"] == sub])
        if set(cfg["companies"]) != listed:
            errs.append(f"{sub}: configured companies {sorted(cfg['companies'])} != companies.csv {sorted(listed)}")
        if len(cfg["companies"]) > len(config.PALETTE):
            errs.append(f"{sub}: more companies than palette slots")
        sigs = config.selected(sub)
        if len(sigs) != len(set(sigs)):
            errs.append(f"{sub}: duplicate signal in selection")
        for s in sigs:
            if s not in schema.index:
                errs.append(f"{sub}: {s} not in signal_schema.csv")
                continue
            if s not in config.SIGNALS:
                errs.append(f"{sub}: {s} has no display entry in config.SIGNALS")
            elif config.SIGNALS[s][1] not in config.FAMILIES:
                errs.append(f"{sub}: {s} family not in FAMILIES")
            freq = plotting.native_frequency(schema, s)
            if freq == "quarterly" and s not in q_signals:
                errs.append(f"{sub}: quarterly {s} missing from quarterly_signals.csv")
            if freq == "monthly" and s not in m.columns:
                errs.append(f"{sub}: monthly {s} missing from monthly_signals.csv")
            if freq == "monthly" and s in q_signals:
                errs.append(f"{sub}: {s} found in both files; frequency ambiguous")
    return errs


# --------------------------------------------------------------------------- #
# Coverage text (analysis period only)
# --------------------------------------------------------------------------- #
def coverage_text(series: plotting.SignalSeries) -> str:
    fmt = "%Y-%m-%d" if series.frequency == "quarterly" else "%Y-%m"
    unit = "quarterly observations at availability date" if series.frequency == "quarterly" \
        else "month-end observations"
    parts, flagged, missing = [], {}, []
    for cs in series.companies:
        if cs.n_valid:
            parts.append(f"{cs.name} {cs.n_valid} ({cs.first.strftime(fmt)} to {cs.last.strftime(fmt)})")
        else:
            parts.append(f"{cs.name} 0")
            missing.append(cs.name)
        for k, v in cs.flag_counts.items():
            flagged.setdefault(k, []).append(f"{cs.name} {v}")
        if series.frequency == "monthly":
            n_rows = len(cs.frame)
            if cs.n_valid and n_rows - cs.n_valid:
                inner = cs.frame[(cs.frame["x"] >= cs.first) & (cs.frame["x"] <= cs.last)]
                gaps = int((~inner["valid"]).sum())
                if gaps:
                    flagged.setdefault("missing months inside coverage (not filled)", []).append(f"{cs.name} {gaps}")
        else:
            v = cs.frame[cs.frame["valid"]]
            if len(v) > 1:
                gaps = int((v["qi"].diff().dropna() > 1).sum())
                if gaps:
                    flagged.setdefault("breaks between non-consecutive fiscal quarters (line not drawn)", []).append(
                        f"{cs.name} {gaps}")
    txt = f"Analysis period, {unit}: " + "; ".join(parts) + "."
    if missing:
        txt += f" No analysis-period values: {', '.join(missing)}."
    if flagged:
        txt += " Data-quality flags / gaps: " + "; ".join(f"`{k}`: {', '.join(v)}" if " " not in k else f"{k}: {', '.join(v)}"
                                                         for k, v in sorted(flagged.items())) + "."
    return txt


# --------------------------------------------------------------------------- #
# Document template
# --------------------------------------------------------------------------- #
def numbered(sub: str) -> list[tuple[str, str, str, str]]:
    """(number, signal, rationale, hypothesis) in family order, numbered 5.f.i."""
    out = []
    fam_order = [f for f in config.FAMILIES if any(config.SIGNALS[s][1] == f for s, _, _ in config.SUBSECTORS[sub]["signals"])]
    for fi, fam in enumerate(fam_order, 1):
        items = [t for t in config.SUBSECTORS[sub]["signals"] if config.SIGNALS[t[0]][1] == fam]
        for si, (s, r, h) in enumerate(items, 1):
            out.append((f"5.{fi}.{si}", s, r, h))
    return out


def render_document(sub: str, data: dict, series: dict[str, plotting.SignalSeries]) -> str:
    cfg = config.SUBSECTORS[sub]
    schema, comp = data["schema"], data["companies"]
    L = [f"# {cfg['title']}: Exploratory Signal Analysis", "",
         "> **Analysis period only.** Every graph and coverage count below uses observations whose information "
         "became available between 2015-01-01 and 2021-12-31. The 2022-2026 testing period is held out and is "
         "not plotted, summarized or used for selection. Values are company-level signals as engineered; nothing "
         "is winsorized, interpolated, standardized or aggregated.", "",
         "> Figures are derived from licensed LSEG/Refinitiv data and are stored only locally "
         "(`figures/` is git-ignored). Regenerate them with "
         f"`python3 src/exploratory_analysis/run_exploratory_analysis.py --subsector {sub} --graphs-only`.", "",
         "## 1. Subsector overview", "", cfg["overview"], "", f"**Focus of this subsector:** {cfg['focus']}", "",
         "**Interpretation limits and data caveats:**", ""]
    L += [f"- {b}" for b in cfg["limitations"]]
    L += ["", "## 2. Company universe", "",
          "| Plot colour slot | Company | RIC | Listing country | Fundamentals currency | Fiscal year-end month | First price date |",
          "|---|---|---|---|---|---|---|"]
    for i, ric in enumerate(cfg["companies"], 1):
        r = comp.loc[ric]
        fpd = r["first_price_date"].strftime("%Y-%m-%d") if pd.notna(r["first_price_date"]) else "-"
        L.append(f"| {i} (`{config.PALETTE[i - 1]}`) | {r['company']} | `{ric}` | {r['exchange_country']} | "
                 f"{r['fundamentals_currency']} | {int(r['fiscal_year_end_month'])} | {fpd} |")
    L += ["", "## 3. Research questions", "", f"**Primary:** {cfg['research_question']}", "", "**Secondary:**", ""]
    L += [f"- {q}" for q in cfg["secondary_questions"]]
    L += ["", "## 4. Signal summary table", "",
          "| # | Signal | Column | Family | Native frequency | Display units | Companies with data | Analysis-period obs |",
          "|---|---|---|---|---|---|---|---|"]
    items = numbered(sub)
    for num, s, _, _ in items:
        ser = series[s]
        disp, fam, unit, _ = config.SIGNALS[s]
        n_co = sum(1 for c in ser.companies if c.n_valid)
        L.append(f"| {num} | {disp} | `{s}` | {fam} | {ser.frequency} | {config.UNITS[unit]['label'].replace('|', '&#124;')} | "
                 f"{n_co} of {len(ser.companies)} | {ser.n_valid} |")
    L += ["", "## 5. Individual signal analysis", ""]
    fam_seen = None
    for num, s, rat, hyp in items:
        disp, fam, _, _ = config.SIGNALS[s]
        if fam != fam_seen:
            L += [f"## {num.rsplit('.', 1)[0]} {fam}", ""]
            fam_seen = fam
        formula = str(schema.loc[s, "mathematical_formula"]).strip()
        L += [f"### {num} {disp}", "", f"**Signal:** `{s}`", "", f"**Formula:** `{formula}`", "",
              f"**Economic rationale:** {rat}", "", f"**Hypothesis:** {hyp}", "",
              f"![Historical signal plot](figures/{sub}/{s}.png)", "",
              f"**Data coverage:** {coverage_text(series[s])}", "",
              "**Observations and Economic Reasoning:**", "", ">", "", ">", "", ">", "",
              "**Decision:**", "- [ ] Retain", "- [ ] Investigate further", "- [ ] Deprioritize", "", "---", ""]
    L += ["## 6. Final subsector summary", "", "| Signal | Decision | Reasoning |", "|---|---|---|"]
    L += [f"| `{s}` | | |" for _, s, _, _ in items]
    for h in ["Key economic findings", "Redundant or complementary signals",
              "Potential cross-subsector relationships", "Outstanding data limitations"]:
        L += ["", f"### {h}", "", ">"]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsector", choices=config.subsector_names(), action="append",
                    help="limit to one subsector (repeatable)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--graphs-only", action="store_true", help="regenerate figures; do not touch documents")
    g.add_argument("--docs-only", action="store_true", help="create missing documents; do not draw figures")
    args = ap.parse_args(argv)
    subs = args.subsector or config.subsector_names()

    before = tree_hash(config.PROTECTED_DIRS + config.PROTECTED_FILES)
    docs_before = {s: doc_path(s).read_bytes() for s in subs if not is_blank(doc_path(s))}

    data = plotting.load_data()
    errors = validate_config(data, subs)
    if errors:
        print("CONFIGURATION ERRORS:\n  " + "\n  ".join(errors))
        return 1

    issues: list[str] = []
    manifest_rows = []
    created, kept = [], []
    for sub in subs:
        series = {}
        for s in config.selected(sub):
            ser = plotting.extract(data, sub, s)
            series[s] = ser
            if args.docs_only:
                continue
            res = plotting.plot_signal(ser, data["schema"], fig_path(sub, s))
            for cs in ser.companies:
                manifest_rows.append({
                    "subsector": sub, "signal": s, "frequency": ser.frequency, "ric": cs.ric, "company": cs.name,
                    "valid_obs": cs.n_valid, "plotted_points": res["plotted_points"][cs.ric],
                    "first": cs.first.date() if cs.first is not None else None,
                    "last": cs.last.date() if cs.last is not None else None,
                    "flag_counts": "|".join(f"{k}:{v}" for k, v in sorted(cs.flag_counts.items())),
                    "zoom_panel": res["zoom_panel"], "beyond_zoom": res["beyond_zoom"],
                    "figure": str(fig_path(sub, s).relative_to(config.DOCS_DIR))})
                if res["plotted_points"][cs.ric] != cs.n_valid:
                    issues.append(f"{sub}/{s}/{cs.ric}: plotted {res['plotted_points'][cs.ric]} != valid {cs.n_valid}")
                if cs.n_valid and cs.name not in res["legend_companies"]:
                    issues.append(f"{sub}/{s}/{cs.ric}: company with data missing from legend")
            print(f"  {sub:18s} {s:34s} {ser.frequency:9s} obs={ser.n_valid:4d}"
                  f"{'  [central-range panel]' if res['zoom_panel'] else ''}")
        if not args.graphs_only:
            p = doc_path(sub)
            if is_blank(p):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(render_document(sub, data, series), encoding="utf-8")
                created.append(p)
            else:
                kept.append(p)

    if manifest_rows:
        mf = pd.DataFrame(manifest_rows)
        if args.subsector and config.MANIFEST.exists():
            old = pd.read_csv(config.MANIFEST)
            mf = pd.concat([old[~old["subsector"].isin(subs)], mf], ignore_index=True)
        mf.to_csv(config.MANIFEST, index=False)

    # ---- post-run validation ------------------------------------------------
    for sub in subs:
        p = doc_path(sub)
        if is_blank(p):
            if not args.graphs_only:
                issues.append(f"{sub}: document missing")
            continue
        text = p.read_text(encoding="utf-8")
        refs = IMG_RE.findall(text)
        for r in refs:
            if not (p.parent / r).exists():
                issues.append(f"{sub}: image link does not resolve: {r}")
        for s in config.selected(sub):
            want = f"figures/{sub}/{s}.png"
            if want not in refs:
                issues.append(f"{sub}: document has no image reference for {s} (document predates config change?)")
            if not fig_path(sub, s).exists():
                issues.append(f"{sub}: figure missing for {s}")
    for sub, b in docs_before.items():
        if doc_path(sub).read_bytes() != b:
            issues.append(f"{sub}: existing document was modified (must never happen)")
    after = tree_hash(config.PROTECTED_DIRS + config.PROTECTED_FILES)
    if before != after:
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        issues.append(f"protected inputs changed: {changed[:10]}")

    n_graphs = sum(len(config.selected(s)) for s in subs) if not args.docs_only else 0
    print(f"\nGraphs generated: {n_graphs}   documents created: {len(created)}   documents preserved: {len(kept)}")
    for p in created:
        print(f"  created   {p.relative_to(config.ROOT)}")
    for p in kept:
        print(f"  preserved {p.relative_to(config.ROOT)} (not rewritten)")
    print(f"Protected files hashed: {len(before)} (unchanged: {before == after})")
    if issues:
        print("VALIDATION ISSUES:\n  " + "\n  ".join(issues))
        return 1
    print("Validation: all checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
