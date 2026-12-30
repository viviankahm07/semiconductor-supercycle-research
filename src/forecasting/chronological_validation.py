"""Expanding-window chronological validation inside the analysis period.

Folds are fixed in config/forecasting_model_config.json from the calendar and feature
coverage, before any validation performance is computed. For each fold the training set
is every common-sample row whose label was fully realised and observable
(label_available_date) on or before the fold's first validation month-end, so no
training return window overlaps a validation forecast; the purge uses actual label
maturity dates, not a row gap. A fresh control scaler is fitted on each fold's training
rows. Folds that fail the pre-set requirements are skipped with the reason recorded.

Feature selection used the whole 2015-2021 period, so this is a developmental check of
stability and calibration, not an independent test of the research process.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from forecasting import baselines as B
from forecasting import bayesian_logistic as BL
from forecasting import config as cfg
from forecasting import model_config as mc
from forecasting import predict as PR


@dataclass
class Fold:
    name: str
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    train: pd.DataFrame
    validation: pd.DataFrame
    status: str = "run"                      # run | skipped
    reasons: list[str] = field(default_factory=list)
    excluded_subsectors: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict:
        t, v = self.train, self.validation
        return {"fold": self.name, "status": self.status, "reasons": "; ".join(self.reasons),
                "validation_start": self.validation_start.date(), "validation_end": self.validation_end.date(),
                "training_rows": len(t), "training_dates": int(t["month_end"].nunique()) if len(t) else 0,
                "training_first_origin": t["month_end"].min().date() if len(t) else None,
                "training_last_origin": t["month_end"].max().date() if len(t) else None,
                "training_label_cutoff": pd.to_datetime(t["label_available_date"]).max().date() if len(t) else None,
                "training_positives": int(t["outperformance_target"].sum()) if len(t) else 0,
                "training_rows_by_subsector": "; ".join(f"{s} {n}" for s, n in t["subsector"].value_counts()
                                                        .reindex(cfg.SUBSECTORS, fill_value=0).items()),
                "validation_rows": len(v), "validation_dates": int(v["month_end"].nunique()) if len(v) else 0,
                "validation_subsectors_excluded": "; ".join(f"{s} ({n} training rows)"
                                                            for s, n in self.excluded_subsectors.items())}


def plan_folds(sample: pd.DataFrame, features: list[str], spec: dict | None = None) -> list[Fold]:
    """Build every configured fold and decide run / skip from the pre-set requirements.

    ``features`` is the widest feature list to be validated; identifiability is checked
    on it so every model in the fold uses the same rows.
    """
    spec = spec or mc.VALIDATION
    req = spec["requirements"]
    d = sample.copy()
    d["month_end"] = pd.to_datetime(d["month_end"])
    d["label_available_date"] = pd.to_datetime(d["label_available_date"])
    folds = []
    for f in spec["folds"]:
        lo, hi = pd.Timestamp(f["validation_start"]), pd.Timestamp(f["validation_end"])
        train = d[d["label_available_date"] <= lo]
        val = d[(d["month_end"] >= lo) & (d["month_end"] <= hi)]
        fold = Fold(f["name"], lo, hi, train.reset_index(drop=True), val.reset_index(drop=True))
        r = fold.reasons
        if len(train) and (train["month_end"] >= lo).any():
            raise AssertionError("training origin on or after the validation start")
        if len(train) < req["min_training_rows"]:
            r.append(f"training rows {len(train)} < {req['min_training_rows']}")
        if train["month_end"].nunique() < req["min_training_dates"]:
            r.append(f"training dates {train['month_end'].nunique()} < {req['min_training_dates']}")
        if req["require_both_classes_in_training"] and len(train) and train["outperformance_target"].nunique() < 2:
            r.append("training labels contain one class")
        if req["require_nonconstant_applicable_features"] and len(train):
            for ft in features:
                x = train.loc[train[BL.AUDIT + ft].astype(bool), ft]
                if len(x) < 2 or x.std(ddof=1) <= cfg.GATE["near_constant_std"]:
                    r.append(f"{ft} not identifiable in training ({len(x)} applicable rows)")
        n_sub = train["subsector"].value_counts()
        need = int(req["min_training_rows_per_validated_subsector"])
        for s in sorted(val["subsector"].unique()):
            if int(n_sub.get(s, 0)) < need:
                fold.excluded_subsectors[s] = int(n_sub.get(s, 0))
        if fold.excluded_subsectors:
            fold.validation = val[~val["subsector"].isin(fold.excluded_subsectors)].reset_index(drop=True)
        if fold.validation.empty:
            r.append("no eligible validation rows")
        fold.status = "skipped" if r else "run"
        folds.append(fold)
    return folds


def run_fold(fold: Fold, models: list[str], priors: mc.Priors, sampler: dict, base_seed: int = mc.SEED,
             on_fit=None) -> tuple[pd.DataFrame, list[dict]]:
    """Fit every model on the fold's training rows and predict its validation rows.

    Returns (resolved predictions for baselines + models, per-fit records). ``on_fit``
    receives (fit_id, bundle, idata, runtime, warnings) for diagnostics.
    """
    keep = ["subsector", "month_end", "label_available_date", "forward_relative_return_3m", "outperformance_target"]
    outcomes = fold.validation[keep]
    base, _ = B.baseline_predictions(fold.train, fold.validation)
    base["fit_id"] = "validation_" + fold.name + "__" + base["model"]
    base["prediction_type"] = PR.VALIDATION
    base["forecast_date"] = base["month_end"]
    base["features_complete"] = True
    preds, records = [base], []
    for model in models:
        feats = cfg.MODELS[model]
        fid = mc.fit_id(f"validation_{fold.name}", model)
        scaler = BL.fit_scaler(fold.train, feats)
        design = BL.build_design(fold.train, feats, scaler)
        seed = mc.fit_seed(fid, base_seed)
        idata, runtime, msgs = BL.sample_posterior(design, priors, sampler, seed)
        bundle = BL.make_bundle(fid, model, f"validation_{fold.name}", design, scaler, fold.train, priors, sampler, seed)
        # the guard inside predict_rows refuses validation origins earlier than the scaler's information
        preds.append(PR.predict_rows(bundle, idata, scaler, fold.validation, PR.VALIDATION))
        records.append({"fit_id": fid, "bundle": bundle, "runtime_seconds": runtime, "warnings": msgs})
        if on_fit is not None:
            on_fit(fid, bundle, idata, runtime, msgs)
    out = pd.concat(preds, ignore_index=True).merge(outcomes, on=["subsector", "month_end"], how="left",
                                                    validate="many_to_one")
    out["fold"] = fold.name
    return out, records
