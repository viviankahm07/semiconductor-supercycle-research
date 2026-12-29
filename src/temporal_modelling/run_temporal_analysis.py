"""Temporal supply chain modelling: run the registered relationship analysis.

    python3 src/temporal_modelling/run_temporal_analysis.py                 # full run (all 52)
    python3 src/temporal_modelling/run_temporal_analysis.py --dry-run       # compute + validate, write nothing
    python3 src/temporal_modelling/run_temporal_analysis.py --core-only     # partial run -> data/temporal/partial/
    python3 src/temporal_modelling/run_temporal_analysis.py --relationship-id TR-W02 TR-D01
    python3 src/temporal_modelling/run_temporal_analysis.py --category demand_transmission
    python3 src/temporal_modelling/run_temporal_analysis.py --graphs-only   # redraw figures from full-run outputs
    python3 src/temporal_modelling/run_temporal_analysis.py --docs-only     # re-render documents + selection from saved outputs

Final decisions, research priorities and interpretation text are read from
config/temporal_relationship_selection.json (the source of truth) on every run.

Reads the standardized / aggregated signal files (cut at 2021-12-31 on load) and the
registry; writes only data/temporal/ (git-ignored) and project-notes/temporal-analysis/
(documents; figures git-ignored). Partial runs never overwrite the consolidated full-run
files. Every input directory and the specification files are hashed before and after.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signal_engineering.common import Issues, hash_tree, sha256  # noqa: E402
from temporal_modelling import alignment as A  # noqa: E402
from temporal_modelling import config as cfg  # noqa: E402
from temporal_modelling import data_loader as L  # noqa: E402
from temporal_modelling import documents as DOC  # noqa: E402
from temporal_modelling import pipeline as P  # noqa: E402
from temporal_modelling import reporting as REP  # noqa: E402
from temporal_modelling import selection as SEL  # noqa: E402
from temporal_modelling import visualization as VIZ  # noqa: E402

log = logging.getLogger("temporal")
CATEGORIES = ["within_subsector", "demand_transmission", "supply_capacity_transmission", "cross_subsector_imbalance"]


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="compute and validate; write nothing")
    ap.add_argument("--core-only", action="store_true", help="only the 14 core relationships (partial run)")
    ap.add_argument("--relationship-id", nargs="+", metavar="ID", help="only these relationship ids (partial run)")
    ap.add_argument("--category", nargs="+", choices=CATEGORIES, help="only these categories (partial run)")
    ap.add_argument("--graphs-only", action="store_true", help="redraw figures from existing full-run outputs")
    ap.add_argument("--docs-only", action="store_true",
                    help="re-render documents, master decision columns and the selection summary from saved "
                         "full-run outputs (no recalculation)")
    ap.add_argument("--selection-file", type=Path, default=None, help=argparse.SUPPRESS)  # tests only
    ap.add_argument("--output-dir", type=Path, default=None, help=argparse.SUPPRESS)   # tests only
    ap.add_argument("--doc-dir", type=Path, default=None, help=argparse.SUPPRESS)      # tests only
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def write_csv(df: pd.DataFrame, path: Path, dry_run: bool, write_root: Path) -> None:
    """Atomic deterministic CSV write; refuses paths outside ``write_root``."""
    path = Path(path).resolve()
    if Path(write_root).resolve() not in path.parents:
        raise SystemExit(f"refusing to write outside {write_root}: {path}")
    if dry_run:
        log.info("  [dry-run] would write %s (%d rows x %d cols)", path.name, *df.shape)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, date_format="%Y-%m-%d", float_format="%.10g", lineterminator="\n")
    tmp.replace(path)
    log.info("  wrote %s (%d rows x %d cols)", path, *df.shape)


def gitignore_ok() -> list[str]:
    text = cfg.GITIGNORE.read_text(encoding="utf-8") if cfg.GITIGNORE.exists() else ""
    lines = {ln.strip() for ln in text.splitlines()}
    return [p for p in cfg.GITIGNORE_REQUIRED if p not in lines]


def protected_hashes() -> dict[str, str]:
    h = {}
    for d in cfg.PROTECTED_DIRS:
        if d.exists():
            h.update(hash_tree(d))
    for f in cfg.PROTECTED_FILES:
        if f.exists():
            h[str(f.relative_to(cfg.ROOT))] = sha256(f)
    return h


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=cfg.ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def interpretations(data: dict, rels: list[dict]) -> dict:
    sch = data["schema"].set_index("column")["economic_interpretation"].to_dict()
    out = {}
    for r in rels:
        d = {}
        for role in ("source", "target"):
            s = r[role]
            col = (s.get("panel_columns") or {}).get("equal_weighted") or s.get("panel_column")
            v = sch.get(col, "")
            d[role] = v if isinstance(v, str) else ""
        out[r["id"]] = d
    return out


TABLES = {  # output file -> result key or builder
    "contemporaneous_results.csv": None, "lead_lag_results.csv": "lead_lag", "lead_lag_common_sample.csv": "common",
    "rolling_correlation_results.csv": "rolling", "rolling_stability_summary.csv": "rolling_summary",
    "regression_results.csv": "regression", "incremental_information_results.csv": None,
    "chronological_evaluation_results.csv": "chrono", "chronological_forecasts.csv": "forecasts",
    "aggregation_comparison.csv": None, "mechanical_dependence_results.csv": "mechanical",
    "sensitivity_results.csv": "sensitivity", "granger_results.csv": "granger", "coverage_summary.csv": "coverage",
    "skipped_relationships.csv": "skips", "aligned_observations.csv": "aligned",
    "relationship_series.csv": "series",
}


def build_tables(rels: list[dict], res: dict, issues: Issues, previous, decisions,
                 notes: dict[str, str] | None = None) -> dict[str, pd.DataFrame]:
    rmap = {r["id"]: r for r in rels}
    master = REP.master(rels, res, previous, decisions, notes)
    t: dict[str, pd.DataFrame] = {"master_relationship_results.csv": master}
    for f, key in TABLES.items():
        if key:
            t[f] = res[key]
    t["contemporaneous_results.csv"] = REP.contemporaneous(res["lead_lag"])
    t["incremental_information_results.csv"] = REP.incremental(res["regression"], res["chrono"], rmap)
    agg = res["agg"].copy()
    conc = res["concentration"]
    if not conc.empty:
        wide = conc.pivot_table(index=["relationship_id", "method"], columns="side",
                                values=["mean_max_weight_mcw", "dominant_company", "mean_hhi_mcw",
                                        "mean_effective_n_mcw", "mean_n_contrib_equal", "mean_n_contrib_mcw",
                                        "share_dates_contributors_differ"], aggfunc="first")
        wide.columns = [f"{side}_{c}" for c, side in wide.columns]
        agg = agg.merge(wide.reset_index(), on=["relationship_id", "method"], how="left")
    rs = res["rolling_summary"][["relationship_id", "method", "stability", "pearson_mean", "pearson_share_expected"]]
    agg = agg.merge(rs.rename(columns={"stability": "rolling_stability", "pearson_mean": "rolling_mean",
                                       "pearson_share_expected": "rolling_share_expected"}),
                    on=["relationship_id", "method"], how="left")
    ll = res["lead_lag"]
    full = ll[(ll["direction"] == "forward")]
    fk = full.merge(pd.DataFrame({"relationship_id": list(rmap), "k0": [rmap[r]["economic_prior_lag"] for r in rmap]}),
                    on="relationship_id")
    pri = fk[fk["lag"] == fk["k0"]][["relationship_id", "method", "n_pairs", "pearson", "spearman", "direction_match"]]
    agg = agg.merge(pri.rename(columns={"n_pairs": "n_pairs_full", "pearson": "pearson_full",
                                        "spearman": "spearman_full", "direction_match": "direction_match_full"}),
                    on=["relationship_id", "method"], how="left")
    el = full[full["eligible"].astype(bool)]
    if not el.empty:
        st = el.loc[el.groupby(["relationship_id", "method"])["pearson"].apply(lambda s: s.abs().idxmax())]
        agg = agg.merge(st[["relationship_id", "method", "lag", "pearson"]].rename(
            columns={"lag": "strongest_lag", "pearson": "strongest_lag_pearson"}), on=["relationship_id", "method"],
            how="left")
    inc = t["incremental_information_results.csv"]
    if not inc.empty:
        ip = inc[inc["lag_role"] == "predetermined"][["relationship_id", "method", "incremental_adj_r2", "n_obs"]]
        agg = agg.merge(ip.rename(columns={"n_obs": "regression_n"}), on=["relationship_id", "method"], how="left")
    t["aggregation_comparison.csv"] = agg
    t["coverage_by_category.csv"] = REP.coverage_by_group(master)
    t["network_edges.csv"] = REP.network_edges(master)
    # every registry relationship traceable
    missing = set(rmap) - set(master["relationship_id"])
    if missing:
        issues.add("critical", "relationship_missing_from_master", ", ".join(sorted(missing)))
    sk = res["skips"]
    if not sk.empty:
        for r in sk.itertuples():
            if r.analysis.startswith("relationship"):
                issues.add("warning", "relationship_skipped", f"{r.relationship_id}: {r.reason}", signal=r.relationship_id)
    return t


def metadata(args, rels, tables, issues: Issues, input_hashes: dict, started: str) -> dict:
    import matplotlib
    import numpy
    import scipy
    import statsmodels
    m = tables["master_relationship_results.csv"]
    return {
        "stage": "temporal supply chain modelling", "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "python3 src/temporal_modelling/run_temporal_analysis.py " + " ".join(sys.argv[1:]),
        "run_type": "partial" if (args.core_only or args.relationship_id or args.category) else "full",
        "git_commit": git_commit(),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "statsmodels": statsmodels.__version__,
                     "matplotlib": matplotlib.__version__},
        "registry": {"file": str(cfg.REGISTRY_FILE.relative_to(cfg.ROOT)), "sha256": sha256(cfg.REGISTRY_FILE),
                     "version": cfg.REGISTRY.get("version")},
        "inputs_sha256": {str(p.relative_to(cfg.ROOT)): input_hashes.get(str(p.relative_to(cfg.ROOT)), sha256(p))
                          for p in cfg.INPUTS.values()},
        "config_files_sha256": {str(f.relative_to(cfg.ROOT)): sha256(f) for f in cfg.PROTECTED_FILES},
        "research_periods": cfg.REGISTRY["research_periods"],
        "load_cutoff": str(cfg.LOAD_CUTOFF.date()),
        "testing_period_read": False,
        "parameters": {"min_pairs": cfg.MIN_PAIRS, "rolling": cfg.ROLLING, "min_regression": cfg.MIN_REG,
                       "max_regressors_quarterly": cfg.MAX_REGRESSORS_Q, "min_train": cfg.MIN_TRAIN,
                       "precedence_threshold": cfg.PRECEDENCE_THRESHOLD, "fdr_q": cfg.FDR_Q,
                       "bootstrap_block": cfg.BLOCK, "bootstrap_draws": cfg.BOOT_DRAWS, "seed": cfg.SEED,
                       "ci_level": cfg.CI_LEVEL, "granger_min_obs": cfg.GRANGER_MIN_OBS,
                       "extended_lag_min_pairs": cfg.EXTENDED_MIN_PAIRS, "mq_min_months": cfg.MQ_MIN_MONTHS,
                       "min_effective_n": cfg.MIN_EFFECTIVE_N, "small_sample_inference_n": cfg.SMALL_SAMPLE_INFERENCE_N,
                       "walk_forward_min_forecasts": cfg.WALK_FORWARD_MIN_FORECASTS,
                       "hac_bandwidth": "max(k - 1, floor(4 (n/100)^(2/9)))",
                       "primary_method": cfg.PRIMARY_METHOD, "robustness_method": cfg.ROBUSTNESS_METHOD},
        "evidence_rules": cfg.EVIDENCE_RULES,
        "relationships_run": [r["id"] for r in rels],
        "counts": {"relationships": len(m), "evaluated": int(m["prior_lag_eligible"].sum()),
                   "skipped": int((~m["prior_lag_eligible"]).sum()),
                   "evidence_classes": m["statistical_evidence_class"].value_counts().to_dict()},
        "validation": {"critical": len(issues.criticals()),
                       "warning": sum(r["severity"] == "warning" for r in issues.rows),
                       "info": sum(r["severity"] == "info" for r in issues.rows)},
        "outputs": sorted(tables),
    }


def graphs_only(out_dir: Path) -> int:
    need = ["master_relationship_results.csv", "lead_lag_results.csv", "aligned_observations.csv",
            "relationship_series.csv", "rolling_correlation_results.csv", "aggregation_comparison.csv",
            "mechanical_dependence_results.csv"]
    miss = [f for f in need if not (out_dir / f).exists()]
    if miss:
        raise SystemExit(f"--graphs-only needs a completed full run; missing: {', '.join(miss)}")
    rd = lambda f, dates=(): pd.read_csv(out_dir / f, parse_dates=list(dates), low_memory=False)  # noqa: E731
    master = rd("master_relationship_results.csv", ["sample_start", "sample_end"])
    res = {"lead_lag": rd("lead_lag_results.csv"),
           "aligned": rd("aligned_observations.csv", ["source_ref_date", "target_ref_date", "source_info_date",
                                                      "target_info_date"]),
           "series": rd("relationship_series.csv", ["date", "info_date"]),
           "rolling": rd("rolling_correlation_results.csv", ["window_end", "window_start"]),
           "agg": rd("aggregation_comparison.csv"), "mechanical": rd("mechanical_dependence_results.csv")}
    rels = cfg.REGISTRY["relationships"]
    data = L.load_inputs()
    VIZ.draw_all(rels, master, res, interpretations(data, rels))
    log.info("figures redrawn from %s", out_dir)
    return 0


def load_selection(path: Path | None, master: pd.DataFrame | None, issues: Issues | None) -> dict | None:
    """Read and validate the selection file; inconsistencies are critical issues."""
    sel = SEL.load(path or SEL.SELECTION_FILE)
    if sel is None:
        log.info("no selection file; decisions taken from document checkboxes")
        return None
    errs = SEL.validate(sel, cfg.REGISTRY, master)
    for e in errs:
        if issues is not None:
            issues.add("critical", "selection_inconsistent", e)
        log.error("selection: %s", e)
    log.info("selection: %d relationships, %d retained", len(sel["relationships"]),
             sum(r["final_decision"] == "Retain" for r in sel["relationships"]))
    return sel


def docs_only(out_dir: Path, doc_dir: Path, selection_file: Path | None, dry_run: bool) -> int:
    """Apply the selection file to saved outputs and generated documents without recalculation.

    Only final_decision / researcher_notes in the master change; generated statistics text in the
    documents is kept byte-for-byte (the CSVs hold rounded values, so nothing is re-rendered from them).
    """
    if not (out_dir / "master_relationship_results.csv").exists():
        raise SystemExit("--docs-only needs a completed full run (master_relationship_results.csv)")
    before = protected_hashes()
    master = pd.read_csv(out_dir / "master_relationship_results.csv", low_memory=False)
    sel = load_selection(selection_file, master, None)
    if sel is None:
        raise SystemExit("--docs-only needs config/temporal_relationship_selection.json")
    errs = SEL.validate(sel, cfg.REGISTRY, master)
    if errs:
        raise SystemExit(f"selection file inconsistent: {errs[:5]}")
    rels = cfg.REGISTRY["relationships"]
    if set(master["relationship_id"]) != {r["id"] for r in rels}:
        raise SystemExit("--docs-only needs the consolidated full-run master (all registry relationships)")
    new = SEL.apply_to_master(master, sel)
    DOC.apply_selection(doc_dir, new, sel, rels, dry_run)
    write_csv(new, out_dir / "master_relationship_results.csv", dry_run, write_root=out_dir)
    write_csv(SEL.summary_frame(sel, new), out_dir / "relationship_selection_summary.csv", dry_run, write_root=out_dir)
    after = protected_hashes()
    if before != after:
        raise SystemExit("protected inputs changed during --docs-only")
    log.info("documents and selection outputs re-rendered from %s (no recalculation)", out_dir)
    return 0


def main(argv=None) -> int:
    args = parse(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    partial = bool(args.core_only or args.relationship_id or args.category)
    out_root = args.output_dir or cfg.OUT_DIR
    doc_dir = args.doc_dir or cfg.DOC_DIR
    if not args.dry_run:
        miss = gitignore_ok()
        if miss:
            raise SystemExit(f".gitignore must list {miss} before any temporal output is written")
    if args.graphs_only:
        return graphs_only(out_root)
    if args.docs_only:
        return docs_only(out_root, doc_dir, args.selection_file, args.dry_run)
    before = protected_hashes()
    issues = Issues()
    A.clear_cache()
    data = L.load_inputs()
    rels = P.select(cfg.REGISTRY, args.core_only, args.relationship_id, args.category)
    if not rels:
        raise SystemExit("no relationships match the selection")
    P.validate_registry(cfg.REGISTRY, data, issues)
    P.validate_aggregates(data, rels, issues)
    res = P.evaluate(data, rels, issues)
    if partial:
        tag = "core" if args.core_only else "_".join((args.relationship_id or []) + (args.category or []))
        out_dir = out_root / "partial" / tag
    else:
        out_dir = out_root
    previous = None
    if (out_root / "master_relationship_results.csv").exists():
        previous = pd.read_csv(out_root / "master_relationship_results.csv")
    blocks = DOC.existing_blocks(doc_dir)
    sel = load_selection(args.selection_file, None, None)             # validated against the master below
    decisions = {**DOC.decisions_from_blocks(blocks), **SEL.decisions(sel)}      # selection file wins
    notes = {e["id"]: SEL.notes_text(e) for e in sel["relationships"]} if sel else None
    tables = build_tables(rels, res, issues, previous, decisions, notes)
    if sel:
        errs = SEL.validate(sel, cfg.REGISTRY, tables["master_relationship_results.csv"])
        for e in errs:
            issues.add("critical", "selection_inconsistent", e)
        if not partial:
            tables["relationship_selection_summary.csv"] = SEL.summary_frame(sel, tables["master_relationship_results.csv"])
    figs = {}
    if not args.dry_run:
        if partial:
            cfg_fig = cfg.FIG_DIR
            cfg.FIG_DIR = out_dir / "figures"
            try:
                figs = VIZ.draw_all(rels, tables["master_relationship_results.csv"], res, interpretations(data, rels))
            finally:
                cfg.FIG_DIR = cfg_fig
        else:
            if args.doc_dir:
                cfg.FIG_DIR = doc_dir / "figures"
            figs = VIZ.draw_all(rels, tables["master_relationship_results.csv"], res, interpretations(data, rels))
    issues_df = issues.frame()
    if not partial:
        DOC.write_docs(rels, tables["master_relationship_results.csv"], res, figs, issues_df, blocks,
                       args.dry_run, doc_dir, sel)
    after = protected_hashes()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    if changed:
        issues.add("critical", "protected_input_changed", f"{len(changed)} files changed: {changed[:5]}")
    issues_df = issues.frame()
    tables["validation_issues.csv"] = issues_df
    tables["output_schema.csv"] = REP.output_schema(tables)
    for name, df in sorted(tables.items()):
        write_csv(df, out_dir / name, args.dry_run, write_root=out_root)
    meta = metadata(args, rels, tables, issues, before, started)
    meta["protected_files_unchanged"] = not changed
    meta["n_protected_files_hashed"] = len(before)
    meta["figures"] = sorted(p for d in figs.values() for p in d.values())
    if not args.dry_run:
        (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    m = tables["master_relationship_results.csv"]
    log.info("relationships: %d run, %d evaluated, %d skipped; classes %s", len(m), int(m["prior_lag_eligible"].sum()),
             int((~m["prior_lag_eligible"]).sum()), m["statistical_evidence_class"].value_counts().to_dict())
    log.info("validation: %d critical, %d warnings", len(issues.criticals()),
             sum(r["severity"] == "warning" for r in issues.rows))
    if args.dry_run:
        log.info("[dry-run] nothing written")
    return 1 if issues.criticals() else 0


if __name__ == "__main__":
    sys.exit(main())
