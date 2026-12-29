"""Markdown documents in project-notes/temporal-analysis/.

Generated text is rebuilt on every full run from the result tables. Researcher
content is preserved: everything between

    <!-- researcher-notes:ID --> ... <!-- /researcher-notes:ID -->
    <!-- decision:ID --> ... <!-- /decision:ID -->

is read from the existing document and written back unchanged, so a rerun never
erases interpretation text or resets a ticked decision box. When the final selection
file (config/temporal_relationship_selection.json) is passed, its interpretation and
decision blocks take precedence: the selection file is the source of truth, and the
documents are rendered from it. The pipeline never decides anything itself.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from temporal_modelling import config as cfg
from temporal_modelling import selection as SEL

DOCS = {"overview": "overview.md", "within_subsector": "within_subsector.md",
        "demand_transmission": "demand_transmission.md",
        "supply_capacity_transmission": "supply_capacity.md",
        "cross_subsector_imbalance": "cross_subsector_imbalance.md"}
TITLES = {"within_subsector": "Within-Subsector Relationships", "demand_transmission": "Demand Transmission",
          "supply_capacity_transmission": "Supply and Capacity Transmission",
          "cross_subsector_imbalance": "Cross-Subsector Imbalance Relationships"}
BLANK_NOTES = "_Write your economic interpretation here._"
BLANK_DECISION = "- [ ] Retain\n- [ ] Deprioritize"
BLOCK_RE = re.compile(r"<!-- (researcher-notes|decision):(TR-[A-Z]\d+) -->\n(.*?)\n<!-- /\1:\2 -->", re.S)


# --------------------------------------------------------------------------- #
# Preservation
# --------------------------------------------------------------------------- #
def existing_blocks(doc_dir: Path = cfg.DOC_DIR) -> dict[tuple[str, str], str]:
    out = {}
    if not doc_dir.exists():
        return out
    for f in doc_dir.glob("*.md"):
        for kind, rid, body in BLOCK_RE.findall(f.read_text(encoding="utf-8")):
            out[(kind, rid)] = body
    return out


def decisions_from_blocks(blocks: dict) -> dict[str, str]:
    d = {}
    for (kind, rid), body in blocks.items():
        if kind != "decision":
            continue
        ticked = [lab for lab in ("Retain", "Deprioritize") if re.search(rf"- \[[xX]\] {lab}", body)]
        if len(ticked) == 1:
            d[rid] = ticked[0]
    return d


def _block(kind: str, rid: str, blocks: dict, default: str) -> str:
    body = blocks.get((kind, rid), default)
    return f"<!-- {kind}:{rid} -->\n{body}\n<!-- /{kind}:{rid} -->"


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
def f2(v, signed=True, nd=2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)) or (not isinstance(v, str) and pd.isna(v)):
        return "–"
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def fp(v) -> str:
    if v is None or pd.isna(v):
        return "–"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def fi(v) -> str:
    return "–" if v is None or pd.isna(v) else str(int(v))


def fd(v) -> str:
    return "–" if v is None or pd.isna(v) else pd.Timestamp(v).strftime("%Y-%m")


def sign_word(e: str) -> str:
    return {"positive": "positive (+)", "negative": "negative (−)", "ambiguous": "ambiguous (±)"}.get(e, e)


def lag_text(k, units) -> str:
    u = units[:-1] if k == 1 and units.endswith("s") else units
    return f"{k} {u}"


def rel_fig(path: str | None, doc_dir: Path = cfg.DOC_DIR) -> str | None:
    return os.path.relpath(path, doc_dir).replace(os.sep, "/") if path else None


# --------------------------------------------------------------------------- #
# Relationship sections
# --------------------------------------------------------------------------- #
def stats_table(r: pd.Series) -> list[str]:
    ci = f"[{f2(r.prior_lag_boot_lo)}, {f2(r.prior_lag_boot_hi)}]"
    rows = [
        ("Matched pairs (distinct source / target)", f"{fi(r.n_matched_pairs)} ({fi(r.n_distinct_source)} / {fi(r.n_distinct_target)})"),
        ("Sample (source start – target end)", f"{fd(r.sample_start)} – {fd(r.sample_end)}"),
        ("Pearson / Spearman at predetermined lag (EW)", f"{f2(r.prior_lag_pearson)} / {f2(r.prior_lag_spearman)}"),
        ("95% block-bootstrap interval (Pearson)", ci),
        ("Effective n; p (Fisher, effective n)", f"{f2(r.prior_lag_effective_n, False, 1)}; {fp(r.prior_lag_p_neff)}"),
        ("BH q (confirmatory family)" + ("; Holm p (core)" if r.priority == "core" else ""),
         f"{fp(r.q_confirmatory_bh)}" + (f"; {fp(r.p_holm_core)}" if r.priority == "core" else "")),
        ("Observed direction / matches hypothesis", f"{r.observed_direction or '–'} / {r.direction_match if pd.notna(r.direction_match) else '–'}"),
        ("Contemporaneous Pearson (lag 0)", f2(r.contemporaneous_pearson)),
        ("Strongest observed lag (exploratory)", f"{fi(r.strongest_lag)} ({f2(r.strongest_lag_pearson)})"),
        ("Rolling: windows / mean / share expected sign / reversals",
         f"{fi(r.rolling_n_windows)} / {f2(r.rolling_mean)} / {f2(r.rolling_share_expected, False)} / {fi(r.rolling_sign_reversals)}"),
        ("Rolling stability", r.rolling_stability or "–"),
        ("Augmented source coefficient (HAC 95% CI)",
         f"{f2(r.augmented_source_coef)} [{f2(r.augmented_source_ci_lo)}, {f2(r.augmented_source_ci_hi)}]"),
        ("Adjusted R²: baseline → augmented (Δ)",
         f"{f2(r.baseline_adj_r2, False)} → {f2(r.augmented_adj_r2, False)} ({f2(r.incremental_adj_r2)})"),
        ("Walk-forward MAE improvement (forecasts)", f"{f2(r.chrono_mae_improvement, True, 3)} ({fi(r.chrono_n_forecasts)})"),
        ("MCW Pearson; EW vs MCW on common dates", f"{f2(r.mcw_pearson)}; {f2(r.ew_common_pearson)} vs {f2(r.mcw_common_pearson)} (n={fi(r.common_dates_n)})"),
        ("Mechanical dependence", f"{r.mechanical_level}" + (f" — {r.mech_assessment}" if isinstance(r.mech_assessment, str) else "")),
        ("Statistical evidence class", f"**{r.statistical_evidence_class}**"),
    ]
    out = ["| Statistic | Value |", "|---|---|"]
    out += [f"| {a} | {b} |" for a, b in rows]
    return out


def analysis_text(r: pd.Series, rel: dict, res: dict) -> list[str]:
    """Objective observations generated from the result tables only."""
    if not r.prior_lag_eligible:
        return [f"- Not evaluated at the predetermined lag: {r.analysis_eligibility}. All statistics are left missing."]
    k, u = r.predetermined_lag, r.lag_units
    out = []
    dm = r.direction_match
    exp = rel["expected_direction"]
    s = (f"- At the predetermined lag ({lag_text(k, u)}) the equal-weighted Pearson correlation is "
         f"{f2(r.prior_lag_pearson)} (Spearman {f2(r.prior_lag_spearman)}) on {fi(r.n_matched_pairs)} pairs.")
    if exp in ("positive", "negative"):
        s += " The sign " + ("matches" if dm else "is opposite to") + " the hypothesis."
    else:
        s += " The hypothesis is ambiguous; the observed sign is " + (r.observed_direction or "–") + "."
    out.append(s)
    lo, hi = r.prior_lag_boot_lo, r.prior_lag_boot_hi
    if pd.notna(lo):
        excl = lo > 0 or hi < 0
        out.append(f"- The 95% block-bootstrap interval [{f2(lo)}, {f2(hi)}] "
                   + ("excludes zero." if excl else "includes zero, so the sample does not pin down the sign.")
                   + f" After the false-discovery-rate correction across all 52 predetermined tests, q = {fp(r.q_confirmatory_bh)}.")
    if k == 0:
        out.append("- The predetermined lag is 0, so this is a contemporaneous association, not predictive evidence.")
    else:
        out.append(f"- Contemporaneous (lag 0) Pearson: {f2(r.contemporaneous_pearson)} — co-movement only.")
    if pd.notna(r.strongest_lag) and r.strongest_lag != k:
        out.append(f"- The largest absolute correlation in the grid is at lag {fi(r.strongest_lag)} "
                   f"({f2(r.strongest_lag_pearson)}, n={fi(r.strongest_lag_n)}). This is exploratory and does not "
                   "replace the predetermined lag.")
    if rel["priority"] == "core" and pd.notna(r.reverse_strongest_lag):
        out.append(f"- Reverse direction (target leading source): the largest reverse correlation is "
                   f"{f2(r.reverse_strongest_pearson)} at lag {fi(r.reverse_strongest_lag)}"
                   + (" — larger than the forward correlation at the predetermined lag, so the timing may run the "
                      "other way or both ways." if abs(r.reverse_strongest_pearson) > abs(r.prior_lag_pearson or 0) else "."))
    if r.rolling_stability == "insufficient_windows":
        out.append("- Too few rolling windows reach the minimum number of pairs to judge stability.")
    else:
        out.append(f"- Rolling correlation ({fi(r.rolling_n_windows)} windows): mean {f2(r.rolling_mean)}, range "
                   f"{f2(r.rolling_min)} to {f2(r.rolling_max)}, {fi(r.rolling_sign_reversals)} sign reversal(s); "
                   f"classified **{r.rolling_stability}**.")
    if r.leave_one_year_out_sensitive:
        out.append(f"- Dropping a single target year changes the correlation by more than "
                   f"{cfg.EVIDENCE_RULES['single_year_delta']} or flips its sign ({r.leave_one_year_out_years}): "
                   "the result depends on that episode.")
    elif r.leave_one_year_out_sensitive is False:
        out.append("- No single target year moves the correlation by more than "
                   f"{cfg.EVIDENCE_RULES['single_year_delta']} or flips its sign.")
    if pd.notna(r.incremental_adj_r2):
        out.append(f"- Own-lag regression ({r.regression_model}, n={fi(r.regression_n)}): source coefficient "
                   f"{f2(r.augmented_source_coef)} (HAC 95% CI [{f2(r.augmented_source_ci_lo)}, "
                   f"{f2(r.augmented_source_ci_hi)}]); adjusted R² changes by {f2(r.incremental_adj_r2)}"
                   + (" — indicative only (small sample)." if r.regression_inference == "hac_indicative_small_sample" else "."))
    if pd.notna(r.chrono_mae_improvement):
        better = r.chrono_mae_improvement > 0
        out.append(f"- Walk-forward within 2015–2021 ({fi(r.chrono_n_forecasts)} forecasts): the augmented model's MAE is "
                   f"{'lower' if better else 'higher'} than the baseline by {abs(r.chrono_mae_improvement):.3f}"
                   + (" (too few forecasts to rely on)." if r.chrono_indicative_only else "."))
    if pd.notna(r.mcw_pearson):
        agree = r.aggregation_sign_agreement
        s = (f"- Market-cap weighting: Pearson {f2(r.mcw_pearson)} (EW {f2(r.prior_lag_pearson)}). On common dates "
             f"EW {f2(r.ew_common_pearson)} vs MCW {f2(r.mcw_common_pearson)}"
             + (", same sign." if agree else (", opposite signs." if agree is False else ".")))
        if isinstance(r.mcw_target_dominant_company, str) and pd.notna(r.mcw_target_mean_max_weight):
            s += (f" The largest target weight is usually {r.mcw_target_dominant_company} (mean max weight "
                  f"{r.mcw_target_mean_max_weight:.2f})"
                  + ("; the MCW result is largely that company's relationship." if r.mcw_target_dominated else "."))
        out.append(s)
    if pd.notna(getattr(r, "loco_max_abs_delta", np.nan)):
        out.append(f"- Leave-one-company-out (EW): the largest change in Pearson is {f2(r.loco_max_abs_delta, False)} "
                   f"({r.loco_most_influential}); {fi(r.loco_sign_flips)} removal(s) flip the sign.")
    if isinstance(r.mech_assessment, str):
        out.append(f"- Component check: {r.mech_assessment}.")
    sens = res["sensitivity"]
    sv = sens[(sens["relationship_id"] == r.relationship_id) & sens["sensitivity"].isin(
        ["alternate_variant", "section2_raw_aggregate", "fiscal_period_alignment", "precedence_share",
         "mq_quarter_end_month"])].dropna(subset=["pearson"]) if not sens.empty else pd.DataFrame()
    if not sv.empty:
        parts = [f"{x.sensitivity.replace('_', ' ')} ({x.variant if x.sensitivity == 'alternate_variant' else x.setting}): "
                 f"{f2(x.pearson)} (n={fi(x.n_pairs)})" for x in sv.itertuples()]
        out.append("- Robustness at the predetermined lag: " + "; ".join(parts) + ".")
    out.append(f"- Evidence class: **{r.statistical_evidence_class}** ({r.evidence_criteria}).")
    lim = rel.get("data_limitations") or []
    if lim:
        out.append("- Data limitations (registry): " + " ".join(lim))
    if rel.get("input_dependencies"):
        out.append("- Input dependency flag: " + "; ".join(f"{d['input']} — {d['standalone_decision']} "
                                                          f"({d['justification']})" for d in rel["input_dependencies"]))
    return out


def section(rel: dict, r: pd.Series, figs: dict, res: dict, blocks: dict) -> list[str]:
    rid = rel["id"]
    head = f"## {rid}: {rel['source_subsector'].replace('_', ' ')} {rel['source_signal']} → " \
           f"{rel['target_subsector'].replace('_', ' ')} {rel['target_signal']}"
    out = [head, ""]
    core = rel["priority"] == "core"
    out += [f"_{'Core' if core else 'Secondary'} · {rel['frequency_alignment']} · source variant "
            f"`{rel['source_variant']}` · target `{rel['target_variant']}`_", ""]
    if core:
        out += ["### Economic Hypothesis", "", rel["economic_rationale"], "", rel["hypothesis"], "",
                "### Expected Direction and Lag", "",
                f"Expected direction: **{sign_word(rel['expected_direction'])}**. Predetermined lag: "
                f"**{lag_text(rel['economic_prior_lag'], rel['lag_units'])}** (grid: "
                f"{', '.join(map(str, rel['candidate_lags'] + (rel.get('extended_capacity_lags') or [])))} "
                f"{rel['lag_units']}). Mechanical dependence: {rel['mechanical_dependence']['level']}.", "",
                "### Statistical Results", ""]
    else:
        out += [f"**Hypothesis.** {rel['hypothesis']} Expected **{sign_word(rel['expected_direction'])}** at "
                f"**{lag_text(rel['economic_prior_lag'], rel['lag_units'])}**.", ""]
    out += stats_table(r) + [""]
    order = ["timeseries", "lagged", "lead_lag", "rolling", "aggregation", "mechanical"] if core else ["lead_lag", "mechanical"]
    names = {"timeseries": "Source and target", "lagged": "Source shifted by the predetermined lag",
             "lead_lag": "Lead-lag profile", "rolling": "Rolling correlation",
             "aggregation": "Equal-weight vs market-cap-weight", "mechanical": "Imbalance vs components"}
    fl = [(n, rel_fig(figs.get(n))) for n in order if figs.get(n)]
    if fl:
        if core:
            out += ["### Graphs", ""]
        for n, p in fl:
            out += [f"![{names[n]}]({p})", ""]
    out += ["### Analysis" if core else "**Analysis**", ""] + analysis_text(r, rel, res) + [""]
    out += ["### My Economic Interpretation" if core else "**My Economic Interpretation**", "",
            _block("researcher-notes", rid, blocks, BLANK_NOTES), "",
            "### Final Decision" if core else "**Final Decision**", "",
            _block("decision", rid, blocks, BLANK_DECISION), ""]
    return out


def category_doc(cat: str, rels: list[dict], master: pd.DataFrame, figs: dict, res: dict, blocks: dict) -> str:
    m = master.set_index("relationship_id")
    dec = decisions_from_blocks(blocks)
    out = [f"# Temporal Analysis: {TITLES[cat]}", "",
           "> Generated by `python3 src/temporal_modelling/run_temporal_analysis.py` from analysis-period "
           "(2015–2021) observations only. Generated text is rebuilt on every run; only the text inside "
           "**My Economic Interpretation** and the **Final Decision** boxes is yours and is preserved. Figures "
           "are git-ignored (derived from licensed data).", "",
           "## Summary", "",
           "| ID | Priority | Source → target | Lag | Exp. | n | Pearson | 95% CI | Rolling | Δ adj R² | MCW | Class | Decision |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rel in rels:
        r = m.loc[rel["id"]]
        e = {"positive": "+", "negative": "−"}.get(rel["expected_direction"], "±")
        src = rel["source_signal"] if rel["source"]["level"] == "cross_subsector" else \
            f"{rel['source_subsector']}.{rel['source_signal']}"
        out.append(f"| {rel['id']} | {rel['priority']} | {src} → {rel['target_subsector']}."
                   f"{rel['target_signal']} | {rel['economic_prior_lag']} {rel['lag_units'][0]} | {e} | "
                   f"{fi(r.n_matched_pairs)} | {f2(r.prior_lag_pearson)} | [{f2(r.prior_lag_boot_lo)}, "
                   f"{f2(r.prior_lag_boot_hi)}] | {r.rolling_stability or '–'} | {f2(r.incremental_adj_r2)} | "
                   f"{f2(r.mcw_pearson)} | {r.statistical_evidence_class} | {dec.get(rel['id'], '–')} |")
    out.append("")
    for pri in ("core", "secondary"):
        sel = [x for x in rels if x["priority"] == pri]
        if not sel:
            continue
        out += [f"# {'Core' if pri == 'core' else 'Secondary'} relationships", ""]
        for rel in sel:
            r = m.loc[rel["id"]].copy()
            r["relationship_id"] = rel["id"]
            out += section(rel, r, figs.get(rel["id"], {}), res, blocks)
    return "\n".join(out).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
METRICS = [
    ("Pearson correlation", "Linear co-movement between the source at t and the target at t + k (−1 to +1)."),
    ("Spearman correlation", "Correlation of ranks; less sensitive to a few extreme z-scores (none are winsorized)."),
    ("Matched pairs (n)", "Distinct source–target observation pairs in 2015–2021. Repeated quarterly values are not counted twice."),
    ("Effective n", "Pairs adjusted for autocorrelation (persistent series carry less independent information than n suggests)."),
    ("Block-bootstrap interval", "95% range of the correlation when resampling blocks of 4 quarters / 6 months; keeps time dependence."),
    ("p (Fisher, effective n)", "Indicative p-value using the effective n. Not reliable on its own with 12–20 pairs."),
    ("BH q", "Benjamini–Hochberg false-discovery-rate adjusted p. Confirmatory family = the 52 predetermined tests; exploratory lags are adjusted separately."),
    ("Holm p (core)", "Family-wise adjusted p across the 14 core relationships at their predetermined lag."),
    ("Precedence share", "Share of target contributors whose information arrived after the source's information; 1.0 = source fully known first."),
    ("Rolling stability", "stable_expected: ≥80% of windows have the expected sign; unstable: mixed; stable_opposite: ≤20%; insufficient_windows: <3 windows."),
    ("Δ adjusted R²", "Augmented model (own lag + source) minus own-lag baseline, same sample. Positive = the source adds fit beyond the target's own history."),
    ("Walk-forward MAE improvement", "Baseline MAE minus augmented MAE in expanding-window one-step forecasts inside 2015–2021. Positive = source helps."),
    ("Evidence class", "supported / inconclusive / contradicted / insufficient_data, from the transparent rules below. Not a score and not a decision."),
]


def selection_sections(master: pd.DataFrame, sel: dict) -> list[str]:
    """Final-selection sections of the overview, rendered from the selection file."""
    m = master.set_index("relationship_id")
    rels = sel["relationships"]
    ret = [e for e in rels if e["final_decision"] == "Retain"]
    cls = master["statistical_evidence_class"].value_counts()
    sup_ret = [e for e in ret if e["retained_basis"] == "statistically_supported"]
    cats = sel["counts"]["by_category"]
    con = sel["conclusions"]
    out = ["## Summary of Results", "",
           f"- Relationships evaluated: **{int(master['prior_lag_eligible'].sum())}** of {len(master)}.",
           f"- Statistical evidence classes: **{int(cls.get('supported', 0))} supported**, "
           f"**{int(cls.get('inconclusive', 0))} inconclusive**"
           + "".join(f", {int(v)} {k}" for k, v in cls.items() if k not in ("supported", "inconclusive")) + ".",
           f"- Final selection: **{len(ret)} retained**, **{len(rels) - len(ret)} deprioritized** "
           f"({len(sup_ret)} statistically supported and {len(ret) - len(sup_ret)} exploratory among the retained).",
           "- Selection used analysis-period (2015–2021) results only. Evidence thresholds, lags and aggregation "
           "methods were not changed. Decisions are stored in "
           "[`config/temporal_relationship_selection.json`](../../config/temporal_relationship_selection.json); "
           "the interpretation and decision boxes in the category documents are rendered from that file, so edit "
           "the file (not the boxes) to change a decision.", "",
           "| Category | Retained | Deprioritized |", "|---|---|---|"]
    for k, v in cats.items():
        out.append(f"| {TITLES.get(k, k)} | {v['retained']} | {v['deprioritized']} |")
    out += ["", "## Retained Relationships", "",
            "Research priority is a researcher judgement, not a statistical score; all 11 remain candidates for the "
            "next stage.", "",
            "| ID | Source | Target | Lag | Pearson | Spearman | n | Δ adj R² | Class | Priority | Rationale |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {p: i for i, p in enumerate(SEL.PRIORITIES)}
    for e in sorted(ret, key=lambda e: (order[e["research_priority"]], e["id"])):
        r = m.loc[e["id"]]
        out.append(f"| {e['id']} | {e['source']['subsector']}.{e['source']['signal']} | "
                   f"{e['target']['subsector']}.{e['target']['signal']} | {e['predetermined_lag']} "
                   f"{e['lag_units'][0]} | {f2(r.prior_lag_pearson)} | {f2(r.prior_lag_spearman)} | "
                   f"{fi(r.n_matched_pairs)} | {f2(r.incremental_adj_r2)} | {r.statistical_evidence_class} | "
                   f"{e['research_priority']} | {e['decision_rationale']} |")
    out += ["", "**Classification caveats.** The evidence classes are kept exactly as computed:", ""]
    out += [f"- {c}" for c in sel["classification_caveats"]]
    out += ["", "**Future research.**", ""] + [f"- {f['id']}: {f['note']}" for f in sel.get("future_research", [])]
    out += ["", "## Main Economic Findings", ""] + [f"{i}. {t}" for i, t in enumerate(con["main_economic_findings"], 1)]
    out += ["", "## Research Limitations", ""] + [f"- {t}" for t in con["research_limitations"]]
    fc = con["forecasting_implications"]
    out += ["", "## Implications for Probabilistic Forecasting", "",
            f"_Status: {fc['status']}._", ""]
    out += [f"- **{x['name']}:** {x['description']}" for x in fc["models"]]
    out += [""] + [f"- {t}" for t in fc["notes"]] + [""]
    return out


def overview(master: pd.DataFrame, res: dict, rels: list[dict], figs: dict, issues: pd.DataFrame,
             sel: dict | None = None) -> str:
    n = len(master)
    ev = master["prior_lag_eligible"].sum()
    cov = master.groupby(["category", "alignment"]).agg(rel=("relationship_id", "count"),
                                                         evaluated=("prior_lag_eligible", "sum"),
                                                         med=("n_matched_pairs", "median")).reset_index()
    cls = master["statistical_evidence_class"].value_counts()
    core = master[master["priority"] == "core"]
    sfig = figs.get("summary", {})
    q = master[master["alignment"].isin(["QQ", "MQ", "QM"]) & master["prior_lag_eligible"]]["n_matched_pairs"]
    mth = master[master["alignment"] == "MM"]["n_matched_pairs"]
    mm = master.dropna(subset=["ew_common_pearson", "mcw_common_pearson"])
    agree = int(mm["aggregation_sign_agreement"].eq(True).sum())
    mech = master[master["mechanical_level"].isin(["high", "medium"])]
    mres = master[master["component_comparison"] & master["mech_assessment"].notna()]
    out = ["# Temporal Supply Chain Analysis — Overview", "",
           "> Generated from analysis-period (2015–2021) observations only; the testing period (2022–2026) is "
           "never read. Specification: [`temporal-modelling.md`](../temporal-modelling.md) and "
           "[`config/temporal_relationships.json`](../../config/temporal_relationships.json). Result tables are in "
           "`data/temporal/` (git-ignored, licensed-data derivative).", "",
           "## Research objective", "",
           "This stage checks how economic changes travel through the semiconductor supply chain over time. For "
           "52 economically motivated source → target pairs it asks whether the two signals move together, "
           "whether one leads the other, whether that holds across the 2017–2021 cycle phases, whether the source "
           "adds information beyond the target's own history, and whether the answer changes between equal- and "
           "market-cap-weighted aggregation. The targets are fundamentals, not stock returns.", ""]
    if sel:
        out += selection_sections(master, sel)
    out += ["## Methodology in simple terms", "",
           "1. **Point-in-time quarters.** A quarterly observation is the subsector value at a calendar quarter-end, "
           "built from each company's newest results available by that date. If no company reported anything new "
           "since the previous quarter-end, the observation is a repeat and is dropped.",
           "2. **Lags are calendar steps.** Lag 1 quarter means the next calendar quarter-end, not the next row; "
           "a missing quarter leaves a gap instead of shifting the series.",
           "3. **Monthly revisions vs quarterly targets (MQ).** Monthly signals are averaged over the quarter "
           "(at least 2 of 3 months) and dated at the quarter-end; the quarter-end month alone is a robustness check.",
           "4. **Quarterly source vs monthly target (QM).** Each source quarter is used once per lag, so the number "
           "of independent observations is the number of source quarters.",
           "5. **Precedence.** A source must have been known before the target it predicts. Every pair stores both "
           "availability dates.",
           "6. **Correlations, rolling windows, and an own-lag regression** test association, stability and "
           "incremental information. All use 2015–2021 only.", "",
           "## Lag convention", "",
           "ρ(k) = Corr(X(t), Y(t + k)), where X is the source and Y the target. **Positive k: X leads Y.** "
           "Negative k (core relationships only) is the reverse check, Y leading X. k = 0 is contemporaneous "
           "co-movement and is never read as prediction. Each relationship has one **predetermined lag** fixed in "
           "the registry before estimation; it is the only confirmatory test. Other lags are exploratory, and the "
           "strongest one is reported but never substituted.", "",
           "## Relationship counts and coverage", "",
           f"{n} relationships in the registry; **{ev} evaluated** at the predetermined lag; "
           f"{n - ev} below the minimum sample (kept in every table with the reason).", "",
           "| Category | Alignment | Relationships | Evaluated | Median pairs |", "|---|---|---|---|---|"]
    for r in cov.itertuples():
        out.append(f"| {r.category} | {r.alignment} | {r.rel} | {int(r.evaluated)} | {fi(r.med)} |")
    out += ["", "## What each statistic means", "", "| Statistic | Meaning |", "|---|---|"]
    out += [f"| {a} | {b} |" for a, b in METRICS]
    out += ["", "**Evidence-class rules (fixed before estimation).**", ""]
    for k in ("supported", "contradicted", "insufficient_data", "inconclusive"):
        out.append(f"- *{k}*: {cfg.EVIDENCE_RULES[k]}.")
    out += ["", "## Summary of empirical findings", "",
            "Counts of statistical evidence classes (EW, predetermined lag): "
            + ", ".join(f"{k} {v}" for k, v in cls.items()) + ".", "",
            "**Core relationships**", "",
            "| ID | Source → target | Lag | Exp. | n | Pearson | 95% CI | q (BH) | Rolling | Δ adj R² | MCW | Class |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in core.itertuples():
        e = {"positive": "+", "negative": "−"}.get(r.expected_direction, "±")
        src = r.source_signal if r.source_signal.startswith(("dt_", "inv_", "cap_", "invest_", "equip_", "expansion_")) \
            else f"{r.source_subsector}.{r.source_signal}"
        out.append(f"| {r.relationship_id} | {src} → {r.target_subsector}.{r.target_signal} | "
                   f"{r.predetermined_lag} {r.lag_units[0]} | {e} | {fi(r.n_matched_pairs)} | {f2(r.prior_lag_pearson)} | "
                   f"[{f2(r.prior_lag_boot_lo)}, {f2(r.prior_lag_boot_hi)}] | {fp(r.q_confirmatory_bh)} | "
                   f"{r.rolling_stability or '–'} | {f2(r.incremental_adj_r2)} | {f2(r.mcw_pearson)} | "
                   f"{r.statistical_evidence_class} |")
    sup = master[master["statistical_evidence_class"] == "supported"]["relationship_id"].tolist()
    con = master[master["statistical_evidence_class"] == "contradicted"]["relationship_id"].tolist()
    opp = master[master["direction_match"] == False]["relationship_id"].tolist()  # noqa: E712
    diff = master[master["strongest_differs_from_predetermined"] == True]["relationship_id"].tolist()  # noqa: E712
    out += ["", f"- Supported under the pre-set rules: {', '.join(sup) if sup else 'none'}.",
            f"- Contradicted (opposite sign, interval excludes zero): {', '.join(con) if con else 'none'}.",
            f"- Observed sign opposite to the hypothesis at the predetermined lag: {len(opp)} of {ev} evaluated "
            f"({', '.join(opp) if opp else '—'}).",
            f"- Largest absolute correlation in the lag grid (lag 0 included) is not at the predetermined lag: "
            f"{len(diff)} of {ev}. These are exploratory observations, not re-specifications.", ""]
    for key, title in (("heatmap", "Correlation at the predetermined lag"), ("stability", "Rolling stability"),
                       ("aggregation", "EW vs MCW"), ("network", "Supply chain network")):
        if sfig.get(key):
            out += [f"![{title}]({rel_fig(sfig[key])})", ""]
    out += ["## Small-sample limitations", "",
            f"- Quarterly relationships have between {fi(q.min())} and {fi(q.max())} pairs at the predetermined lag "
            f"(median {fi(q.median())}); monthly relationships {fi(mth.min())}–{fi(mth.max())}. Standardized quarterly "
            "series start in 2017 (8-quarter warm-up).",
            "- YoY growth rates overlap across consecutive quarters and many z-scores are persistent, so effective "
            "sample sizes are smaller than n. p-values and HAC errors are labelled indicative below 30 observations.",
            "- With 12–20 pairs a correlation of ±0.45 can arise from noise; the bootstrap interval is the main "
            "uncertainty measure, and the multiple-testing correction is applied before calling anything significant.",
            "- Rolling windows of 12 quarters leave only a handful of windows, mostly 2019–2021; they summarize sign "
            "consistency, not a time series to read window by window.",
            "- The 2018 hyperscaler CAPEX surge and the 2019 contraction dominate many series; the leave-one-year-out "
            "check flags results that depend on one episode.",
            "- Granger tests were run only where at least 40 contiguous monthly observations exist and both series "
            "pass a unit-root test; Granger predictability is not economic causality.", "",
            "## Equal-weight vs market-cap weighting", "",
            "Equal weighting (primary) gives every company the same say; market-cap weighting lets the largest "
            "company (e.g. Samsung, TSMC/Intel, NVIDIA, ASML) dominate. \"EW matched\" uses equal weights over "
            "exactly the market-cap contributors, so EW matched vs MCW isolates the weighting effect.", "",
            f"- On common dates, EW and MCW give the same sign at the predetermined lag for {agree} of {len(mm)} "
            "relationships.",
            f"- Target sides where one company holds on average more than half of the market-cap weight: "
            f"{int(master['mcw_target_dominated'].eq(True).sum())}. For those the MCW result is largely one "
            "company's relationship.", "",
            "## Mechanical dependence", "",
            "Some imbalance signals are built from the target's own series (S = A − B with target = B, or an "
            "acceleration target that contains −B). Then a correlation can appear purely from the construction. "
            "For every cross-subsector imbalance the pipeline compares the imbalance with each component alone, and "
            "with the target's own-lag baseline (models M0–M4). An imbalance only counts as adding information if it "
            "beats both single-component models.", "",
            f"- Relationships flagged medium/high in the registry: {len(mech)}.",
            f"- Component checks completed: {len(mres)}; the imbalance beat both components in "
            f"{int(mres['imbalance_beats_components'].eq(True).sum())}.", "",
            "## How to select relationships for the next stage", "",
            "1. Start from `data/temporal/master_relationship_results.csv` and the core sections in the category "
            "documents.",
            "2. Check the economic hypothesis first, then whether the sign matches and the bootstrap interval excludes "
            "zero at the **predetermined** lag. Do not switch to the strongest lag.",
            "3. Check stability (rolling, leave-one-year-out) and whether the source adds information beyond the "
            "target's own lag (Δ adjusted R², walk-forward).",
            "4. For imbalances, keep only those that beat their components; for MCW-dominated targets, read MCW as a "
            "single-company result.",
            "5. Tick **Retain** or **Deprioritize** under each relationship and write your reasoning in the "
            "interpretation box. Reruns preserve both. Your decision does not need to follow the evidence class.", "",
            "## Validation", "",
            f"Validation issues: {int((issues['severity'] == 'critical').sum()) if not issues.empty else 0} critical, "
            f"{int((issues['severity'] == 'warning').sum()) if not issues.empty else 0} warnings "
            "(`data/temporal/validation_issues.csv`)."]
    return "\n".join(out).rstrip() + "\n"


SUMMARY_HEAD = "| ID | Priority | Source → target | Lag | Exp. | n | Pearson | 95% CI | Rolling | Δ adj R² | MCW | Class |"
SUMMARY_RULE = "|---|---|---|---|---|---|---|---|---|---|---|---|"
ROW_RE = re.compile(r"^\| (TR-[A-Z]\d+) \| (?:core|secondary) \|")


def patch_category_text(text: str, merged: dict, rids: set[str]) -> str:
    """Apply researcher blocks and the Decision column to an already generated category document.

    Generated statistics lines are left byte-for-byte unchanged (no re-rendering from rounded CSVs).
    """
    def sub(mo):
        kind, rid, body = mo.group(1), mo.group(2), mo.group(3)
        return f"<!-- {kind}:{rid} -->\n{merged.get((kind, rid), body)}\n<!-- /{kind}:{rid} -->"
    text = BLOCK_RE.sub(sub, text)
    dec = decisions_from_blocks(merged)
    out = []
    for ln in text.split("\n"):
        if ln in (SUMMARY_HEAD, SUMMARY_HEAD + " Decision |"):
            ln = SUMMARY_HEAD + " Decision |"
        elif ln in (SUMMARY_RULE, SUMMARY_RULE + "---|"):
            ln = SUMMARY_RULE + "---|"
        else:
            mo = ROW_RE.match(ln)
            if mo and mo.group(1) in rids:
                cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                ncol = SUMMARY_HEAD.count("|") - 1
                ln = "| " + " | ".join(cells[:ncol] + [dec.get(mo.group(1), "–")]) + " |"
        out.append(ln)
    return "\n".join(out)


OVERVIEW_ANCHOR = "## Methodology in simple terms"


def patch_overview_text(text: str, master: pd.DataFrame, sel: dict) -> str:
    """Insert (or replace) the final-selection sections, exactly where a full run renders them."""
    new = "\n".join(selection_sections(master, sel))
    i = text.find(OVERVIEW_ANCHOR)
    if i < 0:
        raise ValueError("overview has no methodology section to anchor the selection sections")
    j = text.find("## Summary of Results")
    start = j if 0 <= j < i else i
    return text[:start] + new + "\n" + text[i:]


def apply_selection(doc_dir: Path, master: pd.DataFrame, sel: dict, rels: list[dict], dry_run: bool) -> dict[str, str]:
    """--docs-only: update existing generated documents from the selection file without recalculation."""
    merged = {**existing_blocks(doc_dir), **SEL.blocks(sel)}
    texts = {}
    for key, fname in DOCS.items():
        f = doc_dir / fname
        if not f.exists():
            raise SystemExit(f"--docs-only needs the generated document {f}")
        t = f.read_text(encoding="utf-8")
        if key == "overview":
            texts[key] = patch_overview_text(t, master, sel)
        else:
            texts[key] = patch_category_text(t, merged, {r["id"] for r in rels if r["category"] == key})
    joined = "\n".join(texts.values())
    for (kind, rid), body in SEL.blocks(sel).items():
        if f"<!-- {kind}:{rid} -->\n{body}\n<!-- /{kind}:{rid} -->" not in joined:
            raise AssertionError(f"selection block {kind}:{rid} has no place in the documents")
    if not dry_run:
        for k, t in texts.items():
            (doc_dir / DOCS[k]).write_text(t, encoding="utf-8")
    return texts


def write_docs(rels: list[dict], master: pd.DataFrame, res: dict, figs: dict, issues: pd.DataFrame,
               blocks: dict, dry_run: bool, doc_dir: Path = cfg.DOC_DIR, selection: dict | None = None) -> dict[str, str]:
    merged = {**blocks, **SEL.blocks(selection)}          # the selection file wins
    texts = {"overview": overview(master, res, rels, figs, issues, selection)}
    for cat in ("within_subsector", "demand_transmission", "supply_capacity_transmission", "cross_subsector_imbalance"):
        texts[cat] = category_doc(cat, [r for r in rels if r["category"] == cat], master, figs, res, merged)
    # every researcher block (from the documents or the selection file) must be present
    joined = "\n".join(texts.values())
    run_ids = {r["id"] for r in rels}
    for (kind, rid), body in merged.items():
        if rid not in run_ids:
            continue
        if f"<!-- {kind}:{rid} -->\n{body}\n<!-- /{kind}:{rid} -->" not in joined:
            raise AssertionError(f"researcher block {kind}:{rid} would be lost")
    if not dry_run:
        doc_dir.mkdir(parents=True, exist_ok=True)
        for k, t in texts.items():
            (doc_dir / DOCS[k]).write_text(t, encoding="utf-8")
    return texts
