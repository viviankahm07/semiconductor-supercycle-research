"""Forecasting dataset construction and coverage validation (no model estimation).

    python3 src/forecasting/run_dataset_preparation.py            # build, validate, write outputs
    python3 src/forecasting/run_dataset_preparation.py --dry-run  # build + validate + terminal summary; writes nothing

Reads (read-only) the processed daily panel, company metadata, company monthly signals,
the equal-weighted research panel and the upstream availability files; every input is
cut at the configured data end (2021-12-31) before any calculation. Writes only
data/forecasting/ (git-ignored), project-notes/forecasting-analysis/data-preparation.md
and its figures/ (git-ignored). Protected inputs and specification files are hashed
before and after the run and must be byte-identical.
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
from forecasting import config as cfg  # noqa: E402
from forecasting import data_loader as L  # noqa: E402
from forecasting import diagnostics as G  # noqa: E402
from forecasting import features as F  # noqa: E402
from forecasting import pipeline as P  # noqa: E402
from forecasting import reporting as REP  # noqa: E402

log = logging.getLogger("forecasting")


class PreparationError(RuntimeError):
    pass


def write_csv(df: pd.DataFrame, path: Path, dry_run: bool, written: list) -> None:
    """Deterministic CSV write restricted to data/forecasting/."""
    path = Path(path).resolve()
    if cfg.OUT_DIR.resolve() not in path.parents:
        raise PreparationError(f"refusing to write outside {cfg.OUT_DIR}: {path}")
    if dry_run:
        log.info("  [dry-run] would write %s (%d x %d)", path.relative_to(cfg.ROOT), *df.shape)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, date_format="%Y-%m-%d", float_format="%.10g", lineterminator="\n")
    tmp.replace(path)
    written.append(path)


def write_text(text: str, path: Path, dry_run: bool, written: list) -> None:
    path = Path(path).resolve()
    allowed = [cfg.OUT_DIR.resolve(), cfg.DOC_DIR.resolve()]
    if not any(a in path.parents for a in allowed):
        raise PreparationError(f"refusing to write outside the forecasting outputs: {path}")
    if dry_run:
        log.info("  [dry-run] would write %s", path.relative_to(cfg.ROOT))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    written.append(path)


def check_gitignore() -> None:
    text = cfg.GITIGNORE.read_text(encoding="utf-8") if cfg.GITIGNORE.exists() else ""
    lines = {x.strip() for x in text.splitlines()}
    missing = [x for x in cfg.GITIGNORE_REQUIRED if x not in lines]
    if missing:
        raise PreparationError(f".gitignore must contain {missing} before any licensed-data output is written")


def protected_hashes() -> dict[str, str]:
    h = {}
    for d in cfg.PROTECTED_DIRS:
        if d.exists():
            h.update(hash_tree(d))
    for f in cfg.PROTECTED_FILES:
        if f.exists():
            h[str(f.relative_to(cfg.ROOT))] = sha256(f)
    return h


def run_diagnostics(res: dict, data: dict, issues: Issues) -> tuple[dict, dict]:
    m, sets = res["master"], res["datasets"]
    diag = {"model_coverage": G.model_coverage(m), "subsector_coverage": G.subsector_coverage(m),
            "feature_coverage": G.feature_coverage(m, res["features_long"], res["provenance"]),
            "class_balance": G.class_balance(m), "missingness": G.missingness(m, res["features_long"]),
            "feature_statistics": G.feature_statistics(m), "feature_schema": F.feature_schema(res["maps"])}
    scalers = G.diagnostic_scalers(sets)
    diag["pearson"], diag["spearman"] = G.correlations(m, sets, scalers)
    diag["redundancy"] = G.redundancy_flags(diag["pearson"], diag["spearman"])
    diag["rank"] = G.rank_diagnostics(sets, scalers)
    diag["pit"] = G.pit_checks(res, data, issues)
    diag["sole_cause_losses"] = G.sole_cause_losses(m)
    gate = G.coverage_gate(m, diag["model_coverage"], diag["feature_statistics"], diag["rank"], diag["pit"], issues)
    diag["recommendations"] = G.review(m, res, diag["model_coverage"], diag["redundancy"], diag["rank"],
                                       diag["feature_statistics"], gate, issues)
    if not gate["passed"]:
        issues.add("critical", "coverage_gate_failed", "; ".join(k for k, v in gate["criteria"].items() if not v["pass"]))
    diag["scalers"] = {k: v.to_dict() for k, v in scalers.items() if v is not None and k.endswith(".csv")}
    return diag, gate


def outputs(res: dict, diag: dict, gate: dict, issues: Issues) -> dict[Path, pd.DataFrame]:
    t, f, d, g = (cfg.SUBDIRS[k] for k in ("targets", "features", "datasets", "diagnostics"))
    out = {t / "company_monthly_returns.csv": res["company_returns"],
           t / "subsector_monthly_returns.csv": res["subsector_returns"],
           t / "subsector_constituent_weights.csv": res["weights"],
           t / "benchmark_monthly_returns.csv": res["benchmark"],
           t / "forecasting_targets.csv": res["targets"],
           f / "forecasting_features_master.csv": res["features_long"],
           f / "feature_applicability.csv": res["maps"],
           f / "feature_provenance.csv": res["provenance"],
           f / "feature_schema.csv": diag["feature_schema"],
           f / "traditional_control_company_audit.csv": res["controls_audit"],
           d / "forecasting_master.csv": res["master"],
           g / "model_coverage_summary.csv": diag["model_coverage"],
           g / "subsector_coverage_summary.csv": diag["subsector_coverage"],
           g / "feature_coverage_summary.csv": diag["feature_coverage"],
           g / "target_class_balance.csv": diag["class_balance"],
           g / "missingness_summary.csv": diag["missingness"],
           g / "missingness_sole_cause_losses.csv": diag["sole_cause_losses"],
           g / "feature_statistics.csv": diag["feature_statistics"],
           g / "feature_correlations_pearson.csv": diag["pearson"],
           g / "feature_correlations_spearman.csv": diag["spearman"],
           g / "feature_redundancy_flags.csv": diag["redundancy"],
           g / "matrix_rank_diagnostics.csv": diag["rank"],
           g / "pit_validation_checks.csv": diag["pit"],
           g / "validation_issues.csv": issues.frame()}
    for name, df in res["datasets"].items():
        out[d / name] = df
    return out


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=cfg.ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def summary(res: dict, diag: dict, gate: dict, issues: Issues) -> str:
    cov = diag["model_coverage"].set_index("model")
    lines = ["", "=" * 78, "Forecasting dataset preparation (analysis period, no estimation)", "=" * 78,
             f"data end {res['data_end'].date()} | origins {res['origins'][0].date()}..{res['origins'][-1].date()} "
             f"| master {res['master'].shape[0]} x {res['master'].shape[1]}",
             f"eligible labels {int(res['master']['label_eligible'].sum())} / {len(res['master'])}", "",
             f"{'model':24s} {'rows':>5s} {'dates':>6s} {'min/sub':>8s} {'params':>7s} {'rows/p':>7s} {'nonovl':>7s}"]
    for name, r in cov.iterrows():
        lines.append(f"{name:24s} {r.complete_case_rows:5d} {r.unique_forecast_dates:6d} {r.min_months_per_subsector:8d} "
                     f"{r.n_parameters:7d} {r.obs_per_parameter:7.2f} {r.nonoverlapping_rows_min_phase:7d}")
    lines.append("")
    lines.append("common primary by subsector: " + ", ".join(
        f"{s} {v['complete_months']} ({v['positives']}+/{v['negatives']}-)"
        for s, v in gate["per_subsector_common_primary"].items()))
    lines.append(f"PIT checks: {int((diag['pit']['result'] == 'pass').sum())}/{len(diag['pit'])} pass")
    sev = issues.frame()["severity"].value_counts().to_dict()
    lines.append(f"issues: {sev}")
    lines.append(f"GATE: {'PASSED' if gate['passed'] else 'FAILED'} -> {gate['status']}")
    lines.append("=" * 78)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="build and validate; write nothing")
    ap.add_argument("--no-figures", action="store_true", help="skip figure rendering")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    check_gitignore()
    before = protected_hashes()
    issues = Issues()

    log.info("loading inputs (cut at %s) ...", cfg.DATA_END.date())
    data = L.load_inputs()
    res = P.build(data, issues)
    if issues.criticals():
        log.error("registry validation failed; nothing written")
        print(issues.frame().to_string())
        return 2
    log.info("diagnostics ...")
    diag, gate = run_diagnostics(res, data, issues)
    diag["issues"] = issues.frame()

    written: list[Path] = []
    for path, df in outputs(res, diag, gate, issues).items():
        write_csv(df, path, args.dry_run, written)
    write_text(json.dumps(gate, indent=2, default=str) + "\n", cfg.SUBDIRS["diagnostics"] / "coverage_gate_results.json",
               args.dry_run, written)

    figures: list[str] = []
    if not args.dry_run and not args.no_figures:
        from forecasting import visualization as V
        figures = V.draw_all(res, diag, cfg.FIG_DIR)
    elif cfg.FIG_DIR.exists():
        figures = sorted(p.name for p in cfg.FIG_DIR.glob("*.png"))
    previous = cfg.DOC_FILE.read_text(encoding="utf-8") if cfg.DOC_FILE.exists() else None
    write_text(REP.render(res, diag, gate, figures, previous), cfg.DOC_FILE, args.dry_run, written)

    after = protected_hashes()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    if changed:
        issues.add("critical", "protected_files_changed", f"{len(changed)} protected files changed: {changed[:5]}")
    meta = {"stage": "forecasting_dataset_preparation", "config_version": cfg.CFG["version"],
            "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "git_commit": git_commit(),
            "python": platform.python_version(), "pandas": pd.__version__, "data_end": str(cfg.DATA_END.date()),
            "dataset_origin_periods": cfg.DATASET_ORIGIN_PERIODS, "label_origin_periods": cfg.LABEL_ORIGIN_PERIODS,
            "random_seed": cfg.SEED, "gate_passed": gate["passed"],
            "inputs_sha256": {k: sha256(v) for k, v in cfg.INPUTS.items()},
            "spec_sha256": {str(f.relative_to(cfg.ROOT)): sha256(f) for f in cfg.PROTECTED_FILES if f.exists()},
            "protected_files_checked": len(before), "protected_files_changed": changed,
            "outputs_sha256": {str(p.relative_to(cfg.ROOT)): sha256(p) for p in sorted(written)},
            "figures": figures,
            "diagnostic_control_scalers": diag["scalers"],
            "determinism_note": "all outputs except run_utc in this file are byte-identical on rerun"}
    write_text(json.dumps(meta, indent=2) + "\n", cfg.SUBDIRS["diagnostics"] / "run_metadata.json", args.dry_run, [])
    if changed:
        # validation_issues.csv must record it too
        write_csv(issues.frame(), cfg.SUBDIRS["diagnostics"] / "validation_issues.csv", args.dry_run, [])
    print(summary(res, diag, gate, issues))
    if changed:
        return 3
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
