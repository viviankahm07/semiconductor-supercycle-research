"""Analysis-period estimation: prior predictive checks, NUTS, diagnostics, validation.

Reads only the complete-case datasets written by the dataset-preparation stage (built
from inputs cut at 2021-12-31), so no testing-period observation can reach a prior
check, posterior, diagnostic or validation number. Free of CLI and file-layout
concerns: the runner decides where (and whether) results are written.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from forecasting import baselines as B
from forecasting import bayesian_logistic as BL
from forecasting import chronological_validation as CV
from forecasting import config as cfg
from forecasting import dataset as D
from forecasting import evaluation as E
from forecasting import model_comparison as MC
from forecasting import model_config as mc
from forecasting import posterior_diagnostics as PD
from forecasting import predict as PR
from forecasting import priors as PRI

log = logging.getLogger("forecasting")
DATE_COLS = ["month_end", "forecast_origin", "forward_return_start_date", "forward_return_end_date",
             "label_available_date"]
OUTCOME = ["label_available_date", "forward_relative_return_3m", "outperformance_target"]


@dataclass
class FitSpec:
    fit_id: str
    model: str
    sample: str                  # common_primary | common_s11 | full
    dataset: str                 # dataset file name
    role: str                    # primary_ablation | s11_comparison | full_coverage_supplementary
    alias_of: str | None = None


@dataclass
class FitResult:
    spec: FitSpec
    bundle: dict
    idata: object
    scaler: object
    design: BL.Design
    prior: dict
    tables: dict = field(default_factory=dict)
    screen: dict = field(default_factory=dict)
    runtime_seconds: float = 0.0
    warnings: list = field(default_factory=list)


def load_datasets(datasets_dir=None) -> dict[str, pd.DataFrame]:
    datasets_dir = datasets_dir or mc.DATASETS_DIR
    names = set(D.DATASET_FILES.values()) | {D.COMMON_PRIMARY_FILE, D.COMMON_S11_FILE}
    out = {}
    for n in sorted(names):
        df = pd.read_csv(datasets_dir / n)
        for c in DATE_COLS:
            if c in df:
                df[c] = pd.to_datetime(df[c])
        if (df["month_end"] > cfg.ANALYSIS_END).any() or (df["label_available_date"] > cfg.ANALYSIS_END).any():
            raise ValueError(f"{n} contains observations or labels beyond the analysis period")
        out[n] = df
    return out


def _keys(df: pd.DataFrame) -> frozenset:
    return frozenset(zip(df["subsector"], pd.to_datetime(df["month_end"])))


def plan_fits(datasets: dict[str, pd.DataFrame], models: list[str] | None = None) -> list[FitSpec]:
    """Every fit of the estimation stage; identical (features, rows) fits become aliases."""
    specs = []
    for m in mc.FITS["primary_ablation"]["models"]:
        specs.append(FitSpec(mc.fit_id("common_primary", m), m, "common_primary", D.COMMON_PRIMARY_FILE,
                             "primary_ablation"))
    for m in mc.FITS["s11_comparison"]["models"]:
        specs.append(FitSpec(mc.fit_id("common_s11", m), m, "common_s11", D.COMMON_S11_FILE, "s11_comparison"))
    for m in mc.FITS["full_coverage_supplementary"]["models"]:
        specs.append(FitSpec(mc.fit_id("full", m), m, "full", D.DATASET_FILES[m], "full_coverage_supplementary"))
    seen: dict[tuple, str] = {}
    for s in specs:
        sig = (tuple(cfg.MODELS[s.model]), _keys(datasets[s.dataset]))
        if sig in seen:
            s.alias_of = seen[sig]
        else:
            seen[sig] = s.fit_id
    if models:
        specs = [s for s in specs if s.model in models]
        ids = {s.fit_id for s in specs}
        for s in specs:                                               # an alias whose target was filtered out is fitted
            if s.alias_of and s.alias_of not in ids:
                s.alias_of = None
    return specs


def estimate_fit(spec: FitSpec, df: pd.DataFrame, priors: mc.Priors, sampler: dict, base_seed: int = mc.SEED,
                 prior_draws: int | None = None) -> FitResult:
    """Prior predictive check, NUTS, diagnostics, coefficient analysis and PPC for one fit."""
    feats = cfg.MODELS[spec.model]
    scaler = BL.fit_scaler(df, feats)
    design = BL.build_design(df, feats, scaler)
    seed = mc.fit_seed(spec.fit_id, base_seed)
    prior = PRI.sample_prior(design, priors, prior_draws, seed)
    idata, runtime, msgs = BL.sample_posterior(design, priors, sampler, seed)
    bundle = BL.make_bundle(spec.fit_id, spec.model, spec.sample, design, scaler, df, priors, sampler, seed)
    bundle["role"], bundle["dataset"] = spec.role, spec.dataset
    bundle["runtime_seconds"] = round(runtime, 2)
    res = FitResult(spec, bundle, idata, scaler, design, prior, runtime_seconds=runtime, warnings=msgs)
    diag = PD.mcmc_diagnostics(spec.fit_id, idata, sampler)
    res.screen = PD.convergence_screen(diag, msgs)
    ppc, fitted_p = PD.posterior_predictive(bundle, idata, design, seed + 1)
    fitted = PR.predict_rows(bundle, idata, scaler, df, PR.IN_SAMPLE, in_sample=True)
    fitted = fitted.merge(df[["subsector", "month_end"] + OUTCOME], on=["subsector", "month_end"], validate="one_to_one")
    fitted["sample"], fitted["role"] = spec.sample, spec.role
    res.tables = {"prior": PRI.summarize_prior(spec.fit_id, spec.model, design, prior, priors), "mcmc": diag,
                  "coef": PD.coefficient_summary(bundle, idata, priors),
                  "corr": PD.coefficient_correlations(bundle, idata), "ppc": ppc, "fitted": fitted}
    bundle["convergence"] = res.screen
    return res


def baseline_fitted(df: pd.DataFrame, sample: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """In-sample baseline 'fits' on a sample (Beta-Bernoulli posterior + constant forecasts)."""
    pred, post = B.baseline_predictions(df, df)
    pred = pred.merge(df[["subsector", "month_end"] + OUTCOME], on=["subsector", "month_end"], validate="many_to_one")
    pred["fit_id"] = sample + "__" + pred["model"]
    pred["prediction_type"], pred["forecast_date"], pred["features_complete"] = PR.IN_SAMPLE, pred["month_end"], True
    pred["sample"], pred["role"] = sample, "baseline"
    post.insert(0, "sample", sample)
    return pred, post


# --------------------------------------------------------------------------- #
# Chronological validation
# --------------------------------------------------------------------------- #
def run_validation(datasets: dict, priors: mc.Priors, sampler: dict, base_seed: int, issues,
                   models: list[str] | None = None) -> dict:
    """Run the pre-set folds. Primary models use the common primary sample; the S11
    extension is validated on the common S11 sample and joins the same folds only when
    its training and validation rows are identical to the primary fold's."""
    spec = mc.VALIDATION
    want = [m for m in spec["models"] if not models or m in models]
    prim = [m for m in want if m in mc.ABLATION_CHAIN]
    ext = [m for m in want if m not in mc.ABLATION_CHAIN]
    widest = max(mc.ABLATION_CHAIN, key=lambda m: len(cfg.MODELS[m]))
    folds = CV.plan_folds(datasets[D.COMMON_PRIMARY_FILE], cfg.MODELS[widest], spec)
    ext_folds = {f.name: f for f in CV.plan_folds(datasets[D.COMMON_S11_FILE], cfg.MODELS[ext[0]], spec)} if ext else {}
    preds, plan, screens, diags = [], [], [], []

    def on_fit(fid, bundle, idata, runtime, msgs):
        d = PD.mcmc_diagnostics(fid, idata, sampler)
        sc = PD.convergence_screen(d, msgs)
        sc["runtime_seconds"] = round(runtime, 2)
        screens.append(sc)
        diags.append(d)
        if not sc["passed"]:
            issues.add("critical", "validation_fit_convergence", f"{fid}: " + "; ".join(sc["reasons"]))
        log.info("    %-52s %5.1fs  rhat %.3f  ess %5.0f  div %d", fid, runtime, sc["max_r_hat"],
                 sc["min_ess_bulk"], sc["n_divergences"])

    for fold in folds:
        row = fold.summary()
        plan.append(row)
        if fold.status == "skipped":
            issues.add("warning", "validation_fold_skipped", f"{fold.name}: " + "; ".join(fold.reasons))
            continue
        for s, n in fold.excluded_subsectors.items():
            issues.add("info", "validation_subsector_excluded",
                       f"{fold.name}: {s} has {n} training rows; its validation rows are excluded from this fold")
        log.info("  fold %s: %d training rows (%d dates), %d validation rows", fold.name, len(fold.train),
                 fold.train["month_end"].nunique(), len(fold.validation))
        out, _ = CV.run_fold(fold, prim, priors, sampler, base_seed, on_fit)
        ef = ext_folds.get(fold.name)
        if ef is not None and ext:
            same = ef.status == "run" and _keys(ef.train) == _keys(fold.train) and \
                _keys(ef.validation) == _keys(fold.validation)
            if same:
                eo, _ = CV.run_fold(ef, ext, priors, sampler, base_seed, on_fit)
                out = pd.concat([out, eo[eo["model"].isin(ext)]], ignore_index=True)
            else:
                issues.add("warning", "validation_extension_not_comparable",
                           f"{fold.name}: the S11 sample differs from the primary fold; extension not validated in it")
        preds.append(out)
    pred = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    return {"plan": pd.DataFrame(plan), "predictions": pred, "screens": screens,
            "mcmc": pd.concat(diags, ignore_index=True) if diags else pd.DataFrame(),
            "metrics": validation_metrics(pred) if len(pred) else pd.DataFrame(),
            "ic": validation_ic(pred) if len(pred) else pd.DataFrame()}


def _order(models) -> list[str]:
    return MC.ordered(models, mc.BASELINE_MODELS + cfg.ALL_MODELS)


def validation_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    """Per fold, pooled, pooled by subsector and non-overlapping phases (identical rows across models)."""
    rows = []
    for (fold, model), g in pred.groupby(["fold", "model"], sort=False):
        rows.append({"scope": "fold", "fold": fold, "model": model, **E.evaluate(g)})
    primary = _order([m for m in pred["model"].unique() if m not in mc.FITS["s11_comparison"]["models"][1:]])
    pooled = MC.compare(pred, primary, "validation_pooled_primary")
    pooled.insert(0, "scope", "pooled")
    sub = MC.by_subsector(pred, primary, "validation_pooled_primary")
    sub.insert(0, "scope", "pooled_by_subsector")
    non = MC.nonoverlapping(pred, primary, "validation_pooled_primary")
    non.insert(0, "scope", "pooled_nonoverlapping_phase")
    out = pd.concat([pd.DataFrame(rows), pooled, sub, non], ignore_index=True)
    pair = [m for m in mc.S11_PAIR if (pred["model"] == m).any()]
    if len(pair) == 2:
        s11 = MC.compare(pred, pair, "validation_pooled_s11")
        s11.insert(0, "scope", "pooled")
        out = pd.concat([out, s11], ignore_index=True)
    return out


def validation_ic(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in pred.groupby("model", sort=False):
        ic = E.ic_by_date(g)
        ic.insert(0, "model", model)
        rows.append(ic)
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- #
# Whole stage
# --------------------------------------------------------------------------- #
def run(datasets: dict, sampler: dict, issues, priors: mc.Priors = mc.PRIORS, base_seed: int = mc.SEED,
        models: list[str] | None = None, skip_validation: bool = False, prior_draws: int | None = None) -> dict:
    specs = plan_fits(datasets, models)
    fits: dict[str, FitResult] = {}
    for s in specs:
        if s.alias_of:
            continue
        df = datasets[s.dataset]
        log.info("  fitting %-40s (%d rows, %d slopes)", s.fit_id, len(df), len(cfg.MODELS[s.model]))
        r = estimate_fit(s, df, priors, sampler, base_seed, prior_draws)
        fits[s.fit_id] = r
        sc = r.screen
        log.info("    %5.1fs  rhat %.3f  min ESS bulk/tail %.0f/%.0f  divergences %d  accept %.3f", r.runtime_seconds,
                 sc["max_r_hat"], sc["min_ess_bulk"], sc["min_ess_tail"], sc["n_divergences"], sc["mean_acceptance_rate"])
        if not sc["passed"]:
            issues.add("critical", "convergence_screen_failed", f"{s.fit_id}: " + "; ".join(sc["reasons"]))
        for note in sc["notes"]:
            issues.add("warning", "sampler_warning", f"{s.fit_id}: {note}")
        pr = r.tables["prior"]
        if pr["flag_extreme_prior"].any():
            g = pr[pr["flag_extreme_prior"]]
            issues.add("warning", "prior_predictive_extreme",
                       f"{s.fit_id}: share of prior probabilities outside "
                       f"[{mc.PRIOR_PREDICTIVE['extreme_low']}, {mc.PRIOR_PREDICTIVE['extreme_high']}] is "
                       + ", ".join(f"{a} {b:.2f}" for a, b in zip(g['group'], g['share_extreme'])))
    index = pd.DataFrame([{"fit_id": s.fit_id, "model": s.model, "sample": s.sample, "role": s.role,
                           "dataset": s.dataset, "alias_of": s.alias_of or "",
                           "n_training_rows": len(datasets[s.dataset]),
                           "n_training_dates": int(datasets[s.dataset]["month_end"].nunique()),
                           "n_slopes": len(cfg.MODELS[s.model]),
                           "n_parameters": len(cfg.MODELS[s.model]) + len(cfg.SUBSECTORS),
                           "estimated": not s.alias_of} for s in specs])

    def cat(key):
        parts = [r.tables[key] for r in fits.values()]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    base_pred, base_post = [], []
    for sample, file in (("common_primary", D.COMMON_PRIMARY_FILE), ("full_traditional_rows", D.DATASET_FILES["traditional"])):
        p, post = baseline_fitted(datasets[file], sample)
        base_pred.append(p)
        base_post.append(post)
    fitted = pd.concat([cat("fitted")] + base_pred, ignore_index=True)
    res = {"specs": specs, "fits": fits, "index": index, "prior": cat("prior"), "mcmc": cat("mcmc"),
           "coef": cat("coef"), "corr": cat("corr"), "ppc": cat("ppc"), "fitted": fitted,
           "beta_bernoulli": pd.concat(base_post, ignore_index=True),
           "screens": [r.screen for r in fits.values()], "validation": None}
    if not skip_validation:
        log.info("chronological validation ...")
        res["validation"] = run_validation(datasets, priors, sampler, base_seed, issues, models)
    res["comparison"] = analysis_comparison(res)
    return res


def analysis_comparison(res: dict) -> pd.DataFrame:
    """In-sample fit (not forecasting performance) and chronological validation, side by side."""
    f = res["fitted"]
    parts = []
    cp = f[f["sample"].eq("common_primary")]
    if len(cp):
        c = MC.compare(cp, _order(cp["model"].unique()), "common_primary")
        c.insert(0, "evaluation_type", "in_sample_fit")
        parts.append(c)
    base = f[f["fit_id"].eq(mc.fit_id("common_s11", mc.S11_PAIR[0]))]
    if base.empty:                                                    # alias: the common primary fit is the same fit
        base = f[f["fit_id"].eq(mc.fit_id("common_primary", mc.S11_PAIR[0]))]
    s11 = pd.concat([base, f[f["fit_id"].eq(mc.fit_id("common_s11", mc.S11_PAIR[1]))]], ignore_index=True)
    if s11["model"].nunique() == 2:
        c = MC.compare(s11, mc.S11_PAIR, "common_s11")
        c.insert(0, "evaluation_type", "in_sample_fit")
        parts.append(c)
    full = f[f["sample"].eq("full")]
    for m, g in full.groupby("model", sort=False):
        parts.append(pd.DataFrame([{"evaluation_type": "in_sample_fit", "comparison": "full_coverage_own_sample",
                                    "model": m, "own_rows": len(g), "own_dates": int(g["month_end"].nunique()),
                                    **{k: v for k, v in E.evaluate(g).items() if k != "n"}}]))
    v = res.get("validation")
    if v is not None and len(v["metrics"]):
        c = v["metrics"][v["metrics"]["scope"].eq("pooled")].drop(columns=["scope", "fold"], errors="ignore").copy()
        c.insert(0, "evaluation_type", "chronological_validation")
        parts.append(c)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
