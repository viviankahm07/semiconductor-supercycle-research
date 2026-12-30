"""Out-of-sample forecasting, evaluation and backtest for the 2022-2026 testing period.

    python3 src/forecasting/run_out_of_sample.py --dry-run            # check the saved models only; reads no testing data
    python3 src/forecasting/run_out_of_sample.py --approve-testing    # OPENS THE TESTING PERIOD (researcher decision)

Without ``--approve-testing`` the command refuses and reads no testing-period
observation. With it, the command

  1. requires a consolidated production estimation run whose fits all passed the
     convergence screen, and verifies every posterior file against its recorded hash;
  2. rebuilds features and targets with the inputs cut at the testing data end and
     checks that the analysis-period features are unchanged (point-in-time integrity);
  3. produces forecasts from the fixed posteriors (no refitting, no posterior update,
     scalers frozen at their training values) and writes them before any outcome is read;
  4. matches realised outcomes, then computes probability metrics, information
     coefficients, calibration and the long-only top-2 backtest.

Opening the testing period is irreversible as a research step: once results are seen,
the model, priors and features must not be changed in response to them.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signal_engineering.common import Issues, sha256  # noqa: E402
from forecasting import backtesting as BT  # noqa: E402
from forecasting import baselines as BASE  # noqa: E402
from forecasting import bayesian_logistic as BL  # noqa: E402
from forecasting import config as cfg  # noqa: E402
from forecasting import evaluation as E  # noqa: E402
from forecasting import model_comparison as MC  # noqa: E402
from forecasting import model_config as mc  # noqa: E402
from forecasting import predict as PR  # noqa: E402
from forecasting import reporting as REP  # noqa: E402
from forecasting.run_dataset_preparation import check_gitignore, git_commit, write_csv, write_text  # noqa: E402

log = logging.getLogger("forecasting")

APPROVAL_FLAG = mc.TESTING["approval_flag"]
TESTING_PERIODS = ["analysis", "testing"]
MODEL_ORDER = mc.BASELINE_MODELS + mc.ABLATION_CHAIN
S11_MODEL = mc.S11_PAIR[1]
EXIT_REFUSED, EXIT_NOT_READY = 3, 2


class TestingNotReady(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Saved models
# --------------------------------------------------------------------------- #
def required_fits() -> dict[str, str]:
    """model -> fit id used for testing forecasts (posteriors fixed on the analysis period)."""
    out = {m: mc.fit_id(mc.TESTING["primary_fits_sample"], m) for m in mc.ABLATION_CHAIN}
    out[S11_MODEL] = mc.fit_id(mc.FITS["s11_comparison"]["sample"], S11_MODEL)
    return out


def preflight(root: Path | None = None, models: list[str] | None = None) -> tuple[list[str], dict]:
    """Problems that block testing (empty list = ready). Reads estimation outputs only."""
    root = Path(root or cfg.OUT_DIR)
    problems: list[str] = []
    meta_file = root / "diagnostics" / mc.RUN_METADATA
    if not meta_file.exists():
        return [f"no estimation run found ({meta_file.name}); run run_model_estimation.py first"], {}
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if not meta.get("consolidated_run"):
        problems.append("the saved estimation run is a partial / development run")
    if not meta.get("production_settings"):
        problems.append("the saved models were not estimated with the approved production sampler settings")
    if not meta.get("readiness", {}).get("ready_for_out_of_sample_testing"):
        failed = [k for k, v in meta.get("readiness", {}).get("checks", {}).items() if not v]
        problems.append("the estimation run is not marked ready: " + (", ".join(failed) or "no readiness record"))
    for model, fid in required_fits().items():
        if models and model not in models:
            continue
        js = root / "models" / f"{fid}.json"
        if not js.exists():
            problems.append(f"{fid}: model bundle missing")
            continue
        b = json.loads(js.read_text(encoding="utf-8"))
        target = b.get("alias_of") or fid
        rec = meta.get("fits", {}).get(target)
        if rec is None:
            problems.append(f"{fid}: not in the estimation run metadata")
            continue
        if not rec.get("convergence_passed"):
            problems.append(f"{fid}: did not pass the convergence screen")
        nc = root / "posteriors" / f"{target}.nc"
        if not nc.exists():
            problems.append(f"{fid}: posterior file missing")
        elif sha256(nc) != rec.get("posterior_sha256"):
            problems.append(f"{fid}: posterior file differs from the hash recorded at estimation")
    if not (root / "models" / "beta_bernoulli_posterior.csv").exists():
        problems.append("Beta-Bernoulli baseline posterior missing")
    return problems, meta


def load_models(root: Path | None = None, models: list[str] | None = None) -> dict:
    """model -> (bundle, InferenceData, scaler), hashes verified."""
    root = Path(root or cfg.OUT_DIR)
    out = {}
    for model, fid in required_fits().items():
        if models and model not in models:
            continue
        out[model] = BL.load_fit(fid, root / "models", root / "posteriors", verify=True)
    return out


def load_beta_posterior(root: Path | None = None) -> pd.DataFrame:
    post = pd.read_csv(Path(root or cfg.OUT_DIR) / "models" / "beta_bernoulli_posterior.csv")
    if "sample" in post:
        post = post[post["sample"] == mc.TESTING["primary_fits_sample"]]
    return post.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Testing data (only reached after approval)
# --------------------------------------------------------------------------- #
def load_testing_inputs() -> dict:
    """Read every input cut at the testing data end. The only function here that reads testing data."""
    from forecasting import data_loader as DL
    return DL.load_inputs(end=pd.Timestamp(mc.TESTING["data_end"]))


def build_testing(data: dict, issues: Issues) -> dict:
    from forecasting import pipeline as P
    return P.build(data, issues, dataset_periods=TESTING_PERIODS, label_periods=TESTING_PERIODS)


def point_in_time_check(master: pd.DataFrame, saved_master: pd.DataFrame, issues: Issues, tol: float = 1e-9) -> dict:
    """Analysis-period feature values must not change when later data are added."""
    registry = sorted({f for m in cfg.ALL_MODELS for f in cfg.MODELS[m]})
    feats = [f for f in registry if f in saved_master.columns]
    absent = [f for f in feats if f not in master.columns]
    if absent:
        issues.add("critical", "features_missing_in_testing_build", f"features absent from the testing build: {absent}")
        feats = [f for f in feats if f not in absent]
    key = ["subsector", "month_end"]
    a = saved_master.assign(month_end=pd.to_datetime(saved_master["month_end"])).set_index(key)
    b = master.assign(month_end=pd.to_datetime(master["month_end"])).set_index(key)
    common = a.index.intersection(b.index)
    changed = {}
    for f in feats:
        x, y = a.loc[common, f].astype(float), b.loc[common, f].astype(float)
        bad = ~((x.isna() & y.isna()) | ((x - y).abs() <= tol))
        if bad.any():
            changed[f] = int(bad.sum())
    if len(common) != len(a):
        issues.add("critical", "analysis_rows_missing_in_testing_build",
                   f"{len(a) - len(common)} analysis-period rows are absent from the testing build")
    if changed:
        issues.add("critical", "analysis_features_changed_by_later_data",
                   f"analysis-period feature values differ once testing data are loaded: {changed}")
    return {"analysis_rows_compared": int(len(common)), "features_compared": len(feats), "features_changed": changed}


# --------------------------------------------------------------------------- #
# Forecasts (no outcome is read here)
# --------------------------------------------------------------------------- #
def testing_rows(master: pd.DataFrame) -> pd.DataFrame:
    lo, hi = cfg.PERIODS["testing"]
    d = pd.to_datetime(master["month_end"])
    return master[(d >= lo) & (d <= hi)].reset_index(drop=True)


def generate_forecasts(master: pd.DataFrame, fits: dict, beta_post: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(forecasts, forecasts not possible) for every testing-period subsector-month."""
    rows = testing_rows(master)
    if rows.empty:
        raise TestingNotReady("the testing build contains no testing-period forecast origin")
    preds, bads = [], []
    for model, (bundle, idata, scaler) in fits.items():
        p, bad = PR.predict_master(bundle, idata, scaler, rows, PR.TESTING)
        preds.append(p)
        bads.append(bad)
    keys = rows[["subsector", "month_end"]]
    for b in (BASE.naive_predict(keys), BASE.beta_bernoulli_predict(beta_post, keys)):
        b = b.copy()
        b["forecast_date"], b["fit_id"], b["prediction_type"], b["features_complete"] = b["month_end"], "baseline", PR.TESTING, True
        preds.append(b)
    cols = ["forecast_date", "subsector", "month_end", "model", "fit_id", "prediction_type", "probability_mean",
            "probability_median", "probability_p05", "probability_p95", "interval_width", "features_complete"]
    pred = pd.concat([p[cols] for p in preds if len(p)], ignore_index=True)
    pred["month_end"] = pd.to_datetime(pred["month_end"])
    pred["forecast_date"] = pd.to_datetime(pred["forecast_date"])
    bad = pd.concat(bads, ignore_index=True) if bads else pd.DataFrame()
    return pred.sort_values(["model", "month_end", "subsector"]).reset_index(drop=True), bad


# --------------------------------------------------------------------------- #
# Outcomes, evaluation and backtest
# --------------------------------------------------------------------------- #
def evaluate_forecasts(resolved: pd.DataFrame, seed: int = mc.SEED) -> dict:
    """Probability metrics, IC and calibration on identical rows across the compared models."""
    present = set(resolved["model"]) if len(resolved) else set()
    primary = MC.ordered(present, MODEL_ORDER)
    s11 = MC.ordered(present, mc.S11_PAIR)
    empty = pd.DataFrame()
    if not primary:
        return {"comparison": empty, "by_subsector": empty, "nonoverlapping": empty, "calibration": empty,
                "ic": empty, "ic_summary": empty}
    ref = {m: mc.ABLATION_CHAIN[i - 1] for i, m in enumerate(mc.ABLATION_CHAIN) if i > 0}
    ref.update({mc.ABLATION_CHAIN[0]: "naive", "beta_bernoulli": "naive"})
    comp = [MC.compare(resolved, primary, "testing_primary_common", ref, seed=seed)]
    sub = [MC.by_subsector(resolved, primary, "testing_primary_common")]
    non = [MC.nonoverlapping(resolved, primary, "testing_primary_common")]
    if len(s11) == 2:
        comp.append(MC.compare(resolved, s11, "testing_s11_common", seed=seed))
        sub.append(MC.by_subsector(resolved, s11, "testing_s11_common"))
    common = MC.common_rows(resolved, primary)
    cal, ic, ics = [], [], []
    for m in primary:
        g = common[common["model"] == m]
        if g.empty:
            continue
        cal.append(E.calibration_table(g["outperformance_target"].astype(int), g["probability_mean"]).assign(model=m))
        d = E.ic_by_date(g).assign(model=m)
        ic.append(d)
        rec = {"model": m, **E.ic_summary(d)}
        v = d[d["valid"]] if "valid" in d else d
        if v["month_end"].nunique() >= 6:
            bi = E.bootstrap_interval(v, lambda x: float(x["ic_spearman"].mean()), seed=seed)
            rec.update(mean_ic_ci_low=bi["low"], mean_ic_ci_high=bi["high"])
        for ph in E.nonoverlapping_phases(v, lambda x: float(x["ic_spearman"].mean())):
            rec[f"mean_ic_nonoverlapping_phase_{ph['phase']}"] = ph["value"]
        ics.append(rec)
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else empty  # noqa: E731
    return {"comparison": cat(comp), "by_subsector": cat(sub), "nonoverlapping": cat(non), "calibration": cat(cal),
            "ic": cat(ic), "ic_summary": pd.DataFrame(ics)}


def backtest_forecasts(pred: pd.DataFrame, subsector_returns: pd.DataFrame, benchmark: pd.DataFrame) -> dict:
    """Top-2 long-only backtest per model, plus a summary on the months every model could trade."""
    monthly, weights, summary = [], [], []
    for m in MC.ordered(set(pred["model"]), MODEL_ORDER + [S11_MODEL]):
        mo, w = BT.run_backtest(pred[pred["model"] == m], subsector_returns, benchmark)
        monthly.append(mo.assign(model=m))
        weights.append(w.assign(model=m))
        summary.append(BT.backtest_summary(mo).assign(model=m, scope="own_months"))
    monthly = pd.concat(monthly, ignore_index=True) if monthly else pd.DataFrame()
    if len(monthly):
        prim = monthly[monthly["model"].isin(MODEL_ORDER)]
        ok = prim[prim["status"].eq("ok")].groupby("formation_date")["model"].nunique()
        shared = ok[ok == prim["model"].nunique()].index
        for m, g in prim.groupby("model", sort=False):
            summary.append(BT.backtest_summary(g[g["formation_date"].isin(shared)]).assign(model=m, scope="common_months"))
    return {"monthly": monthly, "weights": pd.concat(weights, ignore_index=True) if weights else pd.DataFrame(),
            "summary": pd.concat(summary, ignore_index=True) if summary else pd.DataFrame()}


def run_testing(master: pd.DataFrame, targets: pd.DataFrame, subsector_returns: pd.DataFrame, benchmark: pd.DataFrame,
                fits: dict, beta_post: pd.DataFrame, on_forecasts=None) -> dict:
    """Forecast first, then outcomes. ``on_forecasts(pred, not_possible)`` is called
    before any realised outcome is touched, so forecasts can be persisted first."""
    pred, bad = generate_forecasts(master, fits, beta_post)
    if on_forecasts is not None:
        on_forecasts(pred, bad)
    resolved, unresolved = PR.match_outcomes(pred, targets)
    return {"predictions": pred, "not_possible": bad, "resolved": resolved, "unresolved": unresolved,
            "evaluation": evaluate_forecasts(resolved), "backtest": backtest_forecasts(pred, subsector_returns, benchmark)}


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def write_results(res: dict, root: Path, written: list) -> None:
    ev, bt = res["evaluation"], res["backtest"]
    tables = {root / "predictions" / "testing_predictions_resolved.csv": res["resolved"],
              root / "predictions" / "testing_predictions_unresolved.csv": res["unresolved"],
              root / "evaluation" / "testing_model_comparison.csv": ev["comparison"],
              root / "evaluation" / "testing_metrics_by_subsector.csv": ev["by_subsector"],
              root / "evaluation" / "testing_nonoverlapping_brier.csv": ev["nonoverlapping"],
              root / "evaluation" / "testing_calibration.csv": ev["calibration"],
              root / "evaluation" / "testing_ic_by_date.csv": ev["ic"],
              root / "evaluation" / "testing_ic_summary.csv": ev["ic_summary"],
              root / "backtests" / "testing_backtest_monthly.csv": bt["monthly"],
              root / "backtests" / "testing_backtest_weights.csv": bt["weights"],
              root / "backtests" / "testing_backtest_summary.csv": bt["summary"]}
    for path, df in tables.items():
        write_csv(df, path, False, written)


def render(res: dict, meta: dict, figures: list[str], previous: str | None) -> str:
    ev, bt = res["evaluation"], res["backtest"]
    pred = res["predictions"]
    out: list[str] = []
    w = out.append
    w("# Out-of-sample results: testing period\n")
    w(f"_Generated by `python3 src/forecasting/run_out_of_sample.py {APPROVAL_FLAG}` on {meta['run_utc']}. "
      "Forecasts come from posteriors fixed on the analysis period; nothing was refitted, rescaled or updated "
      "with testing data. The backtest is hypothetical: it ignores market impact, liquidity, taxes and "
      "implementation constraints. All numerical outputs and figures are local and git-ignored._\n")
    w("## 1. Coverage\n")
    cov = pred.groupby("model").agg(forecasts=("probability_mean", "size"), first=("month_end", "min"),
                                    last=("month_end", "max"), dates=("month_end", "nunique")).reset_index()
    cov["resolved"] = cov["model"].map(res["resolved"].groupby("model").size()).fillna(0).astype(int)
    w(REP.table(cov) + "\n")
    w(f"Forecasts that could not be made (an applicable feature was missing): {len(res['not_possible'])}. "
      f"Forecasts whose three-month outcome is not yet realised: {len(res['unresolved'])}.\n")
    w("## 2. Probability forecasts on identical rows\n")
    w((REP.table(ev["comparison"]) if len(ev["comparison"]) else "No resolved forecasts.") + "\n")
    w("Differences are model minus reference; a negative Brier or log-loss difference favours the model. "
      "Intervals come from a date-block bootstrap. Three-month labels overlap, so adjacent months are not "
      "independent.\n")
    w("## 3. Information coefficient\n")
    w((REP.table(ev["ic_summary"]) if len(ev["ic_summary"]) else "No valid cross-sections.") + "\n")
    w("## 4. Calibration\n")
    w((REP.table(ev["calibration"]) if len(ev["calibration"]) else "No resolved forecasts.") + "\n")
    w("## 5. Long-only top-2 backtest\n")
    w((REP.table(bt["summary"]) if len(bt["summary"]) else "No tradable months.") + "\n")
    w("The naive model has no ranking information: its portfolio is the first two subsectors in the fixed "
      "tie-break order and is shown only for completeness.\n")
    w("## 6. Figures\n")
    w("\n".join(f"![{f}](figures/out-of-sample/{f})" for f in figures) + "\n")
    w(REP.NOTES_START)
    w(REP.existing_notes(previous) or "\n_Researcher interpretation goes here; this block is preserved on rerun._\n")
    w(REP.NOTES_END + "\n")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(APPROVAL_FLAG, dest="approve", action="store_true",
                    help="explicit researcher approval to open the 2022-2026 testing period")
    ap.add_argument("--dry-run", action="store_true",
                    help="check the saved models and print the plan; reads no testing data and writes nothing")
    ap.add_argument("--model", nargs="+", choices=cfg.ALL_MODELS, help="restrict the Bayesian models (partial run)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", message=".*ArviZ is undergoing.*")
    check_gitignore()

    problems, est_meta = preflight(models=args.model)
    plan = required_fits()
    print("\n" + "=" * 78 + "\nOut-of-sample testing: " + ("dry run" if args.dry_run else "run") + "\n" + "=" * 78)
    for m, fid in plan.items():
        if not args.model or m in args.model:
            print(f"  {m:24s} <- {fid}")
    print(f"  baselines: naive, beta_bernoulli   testing data end: {mc.TESTING['data_end']}")
    for p in problems:
        print(f"  NOT READY: {p}")
    if args.dry_run:
        if not problems:
            load_models(models=args.model)                            # bundles and posteriors load and verify
            print("  saved models load and match their recorded hashes")
        print("  dry run: no testing-period data read, nothing written\n" + "=" * 78)
        return EXIT_NOT_READY if problems else 0
    if not args.approve:
        print(f"  REFUSED: the testing period is opened only with the explicit {APPROVAL_FLAG} flag.\n"
              "  No testing-period data was read and nothing was written.\n" + "=" * 78)
        return EXIT_REFUSED
    if problems:
        print("  REFUSED: the saved models are not ready. No testing-period data was read.\n" + "=" * 78)
        return EXIT_NOT_READY

    partial = bool(args.model)
    root = cfg.OUT_DIR if not partial else mc.DEV_DIR / ("testing__" + "+".join(sorted(args.model)))
    issues = Issues()
    fits = load_models(models=args.model)
    post_hash = {m: b["posterior_sha256"] for m, (b, _, _) in fits.items()}
    beta_post = load_beta_posterior()

    log.info("building testing-period features and targets ...")
    built = build_testing(load_testing_inputs(), issues)
    if issues.criticals() or "master" not in built:
        print(issues.frame()[["severity", "check", "message"]].to_string())
        return EXIT_NOT_READY
    saved = pd.read_csv(cfg.SUBDIRS["datasets"] / "forecasting_master.csv")
    pit = point_in_time_check(built["master"], saved, issues)
    if issues.criticals():
        print(issues.frame()[["severity", "check", "message"]].to_string())
        print("  STOPPED before forecasting: point-in-time integrity check failed.")
        return EXIT_NOT_READY

    written: list[Path] = []

    def persist(pred, bad):                                           # forecasts are on disk before outcomes are read
        write_csv(pred, root / "predictions" / "testing_predictions.csv", False, written)
        write_csv(bad, root / "predictions" / "testing_forecasts_not_possible.csv", False, written)

    res = run_testing(built["master"], built["targets"], built["subsector_returns"], built["benchmark"],
                      fits, beta_post, persist)
    write_results(res, root, written)

    figures: list[str] = []
    if not args.no_figures:
        from forecasting import model_visualization as MV
        fig_dir = mc.TESTING_FIG_DIR if not partial else root / "figures"
        ev, bt = res["evaluation"], res["backtest"]
        if len(ev["calibration"]):
            figures.append(MV.calibration_plot(ev["calibration"], fig_dir))
        if len(ev["ic"]):
            figures.append(MV.ic_plot(ev["ic"], fig_dir))
        if len(bt["monthly"]):
            figures.append(MV.wealth_plot(bt["monthly"], fig_dir))

    unchanged = all(sha256(root_p) == post_hash[m] for m, root_p in
                    ((m, cfg.OUT_DIR / "posteriors" / b["posterior_file"]) for m, (b, _, _) in fits.items()))
    if not unchanged:
        issues.add("critical", "posterior_changed_during_testing", "a posterior file changed during the testing run")
    meta = {"stage": "forecasting_out_of_sample", "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_commit": git_commit(), "approved_with_flag": APPROVAL_FLAG, "partial_run": partial,
            "testing_data_end": mc.TESTING["data_end"], "estimation_run_utc": est_meta.get("run_utc"),
            "fits": {m: {"fit_id": b["fit_id"], "posterior_sha256": b["posterior_sha256"],
                         "label_availability_cutoff": b["label_availability_cutoff"]} for m, (b, _, _) in fits.items()},
            "posteriors_unchanged": unchanged, "point_in_time_check": pit,
            "n_forecasts": int(len(res["predictions"])), "n_resolved": int(len(res["resolved"])),
            "n_unresolved": int(len(res["unresolved"])), "n_not_possible": int(len(res["not_possible"])),
            "figures": figures,
            "outputs_sha256": {str(p.relative_to(cfg.ROOT)): sha256(p) for p in sorted(set(written))}}
    write_csv(issues.frame(), root / "diagnostics" / "testing_validation_issues.csv", False, written)
    write_text(json.dumps(meta, indent=2, default=str) + "\n", root / "diagnostics" / "testing_run_metadata.json", False, [])
    doc = mc.TESTING_DOC_FILE if not partial else root / mc.TESTING_DOC_FILE.name
    previous = doc.read_text(encoding="utf-8") if doc.exists() else None
    write_text(render(res, meta, figures, previous), doc, False, [])
    print(f"  forecasts {len(res['predictions'])}, resolved {len(res['resolved'])}, "
          f"unresolved {len(res['unresolved'])}, not possible {len(res['not_possible'])}")
    print(f"  outputs: {root.relative_to(cfg.ROOT)}\n" + "=" * 78)
    return 1 if issues.criticals() else 0


if __name__ == "__main__":
    sys.exit(main())
