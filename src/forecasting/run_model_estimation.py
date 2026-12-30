"""Analysis-period Bayesian model estimation (no testing-period data is read).

    python3 src/forecasting/run_model_estimation.py                   # full production run
    python3 src/forecasting/run_model_estimation.py --dry-run         # validate inputs, plan fits and folds; writes nothing
    python3 src/forecasting/run_model_estimation.py --model model_1   # partial run -> data/forecasting/dev_runs/
    python3 src/forecasting/run_model_estimation.py --skip-validation # partial run -> data/forecasting/dev_runs/
    python3 src/forecasting/run_model_estimation.py --draws 300 --tune 300 --chains 2   # development sampler -> dev_runs/

Performs prior predictive checks, NUTS estimation, convergence diagnostics, posterior
coefficient analysis, posterior predictive checks and chronological validation, on the
complete-case datasets written by run_dataset_preparation.py (verified against the
hashes that stage recorded). Only a full run with the approved production sampler
writes the consolidated outputs (data/forecasting/{models,posteriors,predictions,
evaluation,diagnostics}/ and project-notes/forecasting-analysis/model-estimation.md);
partial or development runs go to data/forecasting/dev_runs/<tag>/ and never overwrite
them. Everything written is git-ignored except the markdown note.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signal_engineering.common import Issues, sha256  # noqa: E402
from forecasting import bayesian_logistic as BL  # noqa: E402
from forecasting import chronological_validation as CV  # noqa: E402
from forecasting import config as cfg  # noqa: E402
from forecasting import dataset as D  # noqa: E402
from forecasting import estimation as EST  # noqa: E402
from forecasting import model_config as mc  # noqa: E402
from forecasting import model_reporting as MREP  # noqa: E402
from forecasting.run_dataset_preparation import (PreparationError, check_gitignore, git_commit, protected_hashes,  # noqa: E402
                                                 write_csv, write_text)

log = logging.getLogger("forecasting")


def verify_dataset_stage(issues: Issues) -> dict:
    """The datasets must be exactly those the coverage gate approved."""
    if not mc.DATASET_RUN_METADATA.exists() or not mc.GATE_RESULTS.exists():
        raise PreparationError("dataset-preparation outputs not found; run run_dataset_preparation.py first")
    meta = json.loads(mc.DATASET_RUN_METADATA.read_text(encoding="utf-8"))
    gate = json.loads(mc.GATE_RESULTS.read_text(encoding="utf-8"))
    if not gate.get("passed"):
        issues.add("critical", "coverage_gate_not_passed", "coverage_gate_results.json reports a failed gate")
    bad = [k for k, h in meta["outputs_sha256"].items()
           if not (cfg.ROOT / k).exists() or sha256(cfg.ROOT / k) != h]
    if bad:
        issues.add("critical", "dataset_outputs_changed",
                   f"{len(bad)} dataset-stage files differ from the hashes recorded by that stage: {bad[:4]}")
    return {"dataset_run_utc": meta.get("run_utc"), "dataset_data_end": meta.get("data_end"),
            "dataset_files_verified": len(meta["outputs_sha256"]), "dataset_files_changed": bad,
            "gate_passed": bool(gate.get("passed"))}


def stage_hashes() -> dict[str, str]:
    """Protected inputs, specifications and the dataset-stage outputs."""
    h = protected_hashes()
    for sub in ("targets", "features", "datasets"):
        for p in sorted(cfg.SUBDIRS[sub].glob("*")):
            if p.is_file():
                h[str(p.relative_to(cfg.ROOT))] = sha256(p)
    meta = json.loads(mc.DATASET_RUN_METADATA.read_text(encoding="utf-8"))
    for k in meta["outputs_sha256"]:
        if (cfg.ROOT / k).exists():
            h[k] = sha256(cfg.ROOT / k)
    for p in (mc.CONFIG_FILE, cfg.DOC_FILE, mc.DATASET_RUN_METADATA, mc.GATE_RESULTS):
        if p.exists():
            h[str(p.relative_to(cfg.ROOT))] = sha256(p)
    return h


def run_tag(args, sampler: dict) -> str | None:
    """None for a consolidated production run, else the dev-run directory name."""
    parts = []
    if args.model:
        parts.append("+".join(sorted(args.model)))
    if args.skip_validation:
        parts.append("novalidation")
    if not mc.is_production(sampler):
        parts.append(f"c{sampler['chains']}t{sampler['tune']}d{sampler['draws']}a{sampler['target_accept']:g}")
    return "__".join(parts) or None


def versions() -> dict:
    import arviz
    import numpy
    import pymc
    import pytensor
    import scipy
    return {"python": platform.python_version(), "pymc": pymc.__version__, "arviz": arviz.__version__,
            "pytensor": pytensor.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__}


def dry_run_report(datasets: dict, sampler: dict, args, issues: Issues) -> str:
    specs = EST.plan_fits(datasets, args.model)
    lines = ["", "=" * 78, "Model estimation dry run (nothing sampled, nothing written)", "=" * 78,
             f"sampler: {sampler}  production={mc.is_production(sampler)}",
             f"priors: {mc.PRIORS.to_dict()}", "", f"{'fit':44s} {'rows':>5s} {'slopes':>6s}  alias of"]
    for s in specs:
        df = datasets[s.dataset]
        feats = cfg.MODELS[s.model]
        design = BL.build_design(df, feats, BL.fit_scaler(df, feats))
        BL.build_model(design, mc.PRIORS)                            # the PyMC graph must build
        lines.append(f"{s.fit_id:44s} {design.n:5d} {len(feats):6d}  {s.alias_of or '-'}")
    if not args.skip_validation:
        widest = max(mc.ABLATION_CHAIN, key=lambda m: len(cfg.MODELS[m]))
        lines += ["", "validation folds:"]
        for f in CV.plan_folds(datasets[D.COMMON_PRIMARY_FILE], cfg.MODELS[widest]):
            x = f.summary()
            lines.append(f"  {x['fold']:8s} {x['status']:8s} train {x['training_rows']:4d} rows / {x['training_dates']:2d} dates "
                         f"(labels <= {x['training_label_cutoff']})  validate {x['validation_rows']:3d} rows  "
                         f"{x['reasons'] or x['validation_subsectors_excluded']}")
    sev = issues.frame()["severity"].value_counts().to_dict()
    lines += ["", f"issues: {sev}", "=" * 78]
    return "\n".join(lines)


def write_outputs(res: dict, root: Path, issues_frame: pd.DataFrame, written: list) -> None:
    d = {k: root / k for k in ("models", "posteriors", "predictions", "evaluation", "diagnostics")}
    for fid, fit in res["fits"].items():
        fit.bundle = BL.save_fit(fit.bundle, fit.idata, d["models"], d["posteriors"])
        written.append(d["models"] / f"{fid}.json")
    for s in res["specs"]:
        if s.alias_of:
            write_text(json.dumps({"fit_id": s.fit_id, "model": s.model, "sample": s.sample, "role": s.role,
                                   "alias_of": s.alias_of,
                                   "note": "identical features and training rows; the posterior is the aliased fit's"},
                                  indent=2) + "\n", d["models"] / f"{s.fit_id}.json", False, written)
    tables = {d["models"] / "fit_index.csv": res["index"],
              d["models"] / "beta_bernoulli_posterior.csv": res["beta_bernoulli"],
              d["diagnostics"] / "posterior_coefficient_summary.csv": res["coef"],
              d["diagnostics"] / "mcmc_diagnostics.csv": res["mcmc"],
              d["diagnostics"] / "mcmc_convergence_screen.csv": _screens(res),
              d["diagnostics"] / "posterior_coefficient_correlations.csv": res["corr"],
              d["diagnostics"] / "prior_predictive_summary.csv": res["prior"],
              d["diagnostics"] / "posterior_predictive_summary.csv": res["ppc"],
              d["diagnostics"] / "modelling_validation_issues.csv": issues_frame,
              d["predictions"] / "analysis_fitted_probabilities.csv": res["fitted"],
              d["evaluation"] / "analysis_model_comparison.csv": res["comparison"]}
    v = res.get("validation")
    if v is not None:
        tables.update({d["predictions"] / "chronological_validation_predictions.csv": v["predictions"],
                       d["evaluation"] / "chronological_validation_metrics.csv": v["metrics"],
                       d["evaluation"] / "chronological_validation_ic.csv": v["ic"],
                       d["evaluation"] / "chronological_validation_folds.csv": v["plan"],
                       d["diagnostics"] / "mcmc_diagnostics_validation_fits.csv": v["mcmc"]})
    for path, df in tables.items():
        write_csv(df, path, False, written)


def _screens(res: dict) -> pd.DataFrame:
    rows = [{**s, "stage": "final", "reasons": "; ".join(s["reasons"]), "notes": "; ".join(s["notes"])}
            for s in res["screens"]]
    v = res.get("validation")
    if v is not None:
        rows += [{**s, "stage": "validation", "reasons": "; ".join(s["reasons"]), "notes": "; ".join(s["notes"])}
                 for s in v["screens"]]
    return pd.DataFrame(rows)


def summary(res: dict, ready: dict, issues: Issues, root: Path, consolidated: bool) -> str:
    lines = ["", "=" * 78, "Model estimation (analysis period; no testing data read)", "=" * 78,
             f"{'fit':44s} {'rows':>5s} {'sec':>6s} {'rhat':>6s} {'ESSb':>6s} {'ESSt':>6s} {'div':>4s}  screen"]
    for fid, f in res["fits"].items():
        s = f.screen
        lines.append(f"{fid:44s} {f.bundle['n_training_rows']:5d} {f.runtime_seconds:6.1f} {s['max_r_hat']:6.3f} "
                     f"{s['min_ess_bulk']:6.0f} {s['min_ess_tail']:6.0f} {s['n_divergences']:4d}  "
                     f"{'pass' if s['passed'] else 'FAIL'}")
    for s in res["specs"]:
        if s.alias_of:
            lines.append(f"{s.fit_id:44s} same fit as {s.alias_of}")
    v = res.get("validation")
    if v is not None and len(v["metrics"]):
        p = v["metrics"][(v["metrics"]["scope"] == "pooled") & (v["metrics"]["comparison"] == "validation_pooled_primary")]
        lines += ["", f"chronological validation, pooled ({int(p['common_rows'].iloc[0])} rows, "
                      f"{int(p['common_dates'].iloc[0])} dates):",
                  f"  {'model':24s} {'Brier':>7s} {'logloss':>8s} {'acc':>6s} {'meanIC':>7s}"]
        for r in p.itertuples():
            lines.append(f"  {r.model:24s} {r.brier_score:7.4f} {r.log_loss:8.4f} {r.accuracy:6.3f} {r.mean_ic:7.3f}")
    sev = issues.frame()["severity"].value_counts().to_dict()
    lines += ["", f"issues: {sev}", f"outputs: {root.relative_to(cfg.ROOT)}"
              + ("" if consolidated else "  (development / partial run; consolidated outputs untouched)"),
              f"READY FOR OUT-OF-SAMPLE TESTING (computational checks): {ready['ready_for_out_of_sample_testing']}",
              "=" * 78]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="validate and plan; sample nothing, write nothing")
    ap.add_argument("--model", nargs="+", choices=cfg.ALL_MODELS, help="estimate only these models (partial run)")
    ap.add_argument("--skip-validation", action="store_true", help="skip chronological validation (partial run)")
    ap.add_argument("--no-figures", action="store_true")
    for k in ("chains", "tune", "draws", "cores"):
        ap.add_argument(f"--{k}", type=int, help=f"development override of sampler {k}")
    ap.add_argument("--target-accept", type=float, help="development override of the target acceptance")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("pymc").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=".*ArviZ is undergoing.*")

    sampler = dict(mc.PRODUCTION_SAMPLER)
    for k in ("chains", "tune", "draws", "cores"):
        if getattr(args, k) is not None:
            sampler[k] = getattr(args, k)
    if args.target_accept is not None:
        sampler["target_accept"] = args.target_accept

    check_gitignore()
    issues = Issues()
    stage = verify_dataset_stage(issues)
    datasets = EST.load_datasets()
    if args.dry_run:
        print(dry_run_report(datasets, sampler, args, issues))
        return 2 if issues.criticals() else 0
    if issues.criticals():
        log.error("dataset-stage verification failed; nothing estimated")
        print(issues.frame()[["severity", "check", "message"]].to_string())
        return 2

    tag = run_tag(args, sampler)
    consolidated = tag is None
    root = cfg.OUT_DIR if consolidated else mc.DEV_DIR / tag
    before = stage_hashes()
    t0 = time.time()
    log.info("estimating (%s) ...", "production settings" if mc.is_production(sampler) else f"DEVELOPMENT settings {sampler}")
    res = EST.run(datasets, sampler, issues, mc.PRIORS, mc.SEED, args.model, args.skip_validation)
    after = stage_hashes()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    if changed:
        issues.add("critical", "protected_files_changed", f"{len(changed)} protected files changed: {changed[:5]}")

    figures: list[str] = []
    fig_dir = mc.FIG_DIR if consolidated else root / "figures"
    if not args.no_figures:
        from forecasting import model_visualization as MV
        figures = MV.draw_estimation(res, mc.PRIORS, fig_dir)
    frame = issues.frame()
    ready = MREP.readiness(res, frame, sampler, changed)
    if consolidated and not ready["ready_for_out_of_sample_testing"]:
        failed = [k for k, v in ready["checks"].items() if not v]
        issues.add("warning", "not_ready_for_testing", "failed readiness checks: " + ", ".join(failed))
        frame = issues.frame()

    written: list[Path] = []
    write_outputs(res, root, frame, written)
    meta = {"stage": "forecasting_model_estimation", "config_version": mc.MCFG["version"],
            "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "git_commit": git_commit(),
            "versions": versions(), "consolidated_run": consolidated, "run_tag": tag,
            "production_settings": mc.is_production(sampler), "sampler": sampler, "random_seed": mc.SEED,
            "priors": mc.PRIORS.to_dict(), "models_requested": args.model or "all",
            "validation_run": not args.skip_validation, "dataset_stage": stage,
            "analysis_period": [str(cfg.ANALYSIS_START.date()), str(cfg.ANALYSIS_END.date())],
            "testing_data_read": False,
            "config_sha256": {str(p.relative_to(cfg.ROOT)): sha256(p)
                              for p in (mc.CONFIG_FILE, cfg.CONFIG_FILE, cfg.REGISTRY_FILE)},
            "dataset_sha256": {n: sha256(mc.DATASETS_DIR / n) for n in sorted(datasets)},
            "fits": {fid: {"model": f.spec.model, "sample": f.spec.sample, "role": f.spec.role,
                           "n_training_rows": f.bundle["n_training_rows"], "random_seed": f.bundle["random_seed"],
                           "runtime_seconds": round(f.runtime_seconds, 2), "convergence_passed": f.screen["passed"],
                           "posterior_file": f.bundle.get("posterior_file"),
                           "posterior_sha256": f.bundle.get("posterior_sha256")} for fid, f in res["fits"].items()},
            "aliases": {s.fit_id: s.alias_of for s in res["specs"] if s.alias_of},
            "n_models_estimated": len(res["fits"]),
            "n_models_passing_convergence": int(sum(f.screen["passed"] for f in res["fits"].values())),
            "total_runtime_seconds": round(time.time() - t0, 1),
            "protected_files_checked": len(before), "protected_files_changed": changed,
            "readiness": ready, "figures": figures,
            "outputs_sha256": {str(p.relative_to(cfg.ROOT)): sha256(p) for p in sorted(set(written)) if p.suffix != ".nc"},
            "reproducibility_note": "posterior draws are identical for a fixed seed, package versions and platform; "
                                    "netCDF files and this file carry timestamps and are not byte-identical on rerun"}
    write_text(json.dumps(meta, indent=2, default=str) + "\n", root / "diagnostics" / mc.RUN_METADATA, False, [])
    doc = mc.DOC_FILE if consolidated else root / mc.DOC_FILE.name
    previous = doc.read_text(encoding="utf-8") if doc.exists() else None
    write_text(MREP.render(res, frame, meta, figures, ready, previous), doc, False, [])
    print(summary(res, ready, issues, root, consolidated))
    if issues.criticals():
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
