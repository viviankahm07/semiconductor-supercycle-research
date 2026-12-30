"""Pooled Bayesian logistic regression with subsector-specific intercepts (PyMC, NUTS).

    y_{s,t} ~ Bernoulli(p_{s,t}),   p_{s,t} = sigmoid(alpha_s + beta' X_{s,t})
    alpha_s ~ Normal(0, 1^2)  (five subsector intercepts, no global intercept)
    beta_j  ~ Normal(0, 0.5^2)  (shared slopes; sign-neutral)

The design matrix keeps the dataset's structural zeros (a feature that does not apply
to a subsector contributes exactly 0 to its linear predictor), never contains an
applicable-but-missing value, and puts the two traditional controls on the z scale with
a :class:`forecasting.features.TrainingScaler` fitted on the training rows only. The
posterior is saved whole (ArviZ InferenceData, netCDF) with a JSON bundle holding the
specification, feature order, subsector index, scaler, training observation ids and
sampler settings, so forecasting never needs to rerun MCMC.
"""
from __future__ import annotations

import json
import logging
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting import config as cfg
from forecasting import features as F
from forecasting import model_config as mc

log = logging.getLogger("forecasting")
AUDIT = "audit_applicable__"


@dataclass
class Design:
    X: np.ndarray                 # (n, k) model-ready values; structural zeros preserved
    sub_idx: np.ndarray           # (n,) index into ``subsectors``
    y: np.ndarray | None          # (n,) 0/1 labels, None for prediction-only designs
    applicable: np.ndarray        # (n, k) audit mask (never a regressor)
    features: list[str]
    subsectors: list[str]
    obs: pd.DataFrame             # subsector, month_end (row identifiers, in matrix order)

    @property
    def n(self) -> int:
        return int(self.X.shape[0])

    def obs_ids(self) -> list[str]:
        return [f"{s}|{pd.Timestamp(t).date()}" for s, t in zip(self.obs["subsector"], self.obs["month_end"])]


def fit_scaler(train: pd.DataFrame, features: list[str]) -> F.TrainingScaler | None:
    """Training-only scaler for the traditional controls present in ``features``."""
    cols = [f for f in features if f in cfg.CONTROL_FEATURES]
    return F.TrainingScaler(cols).fit(train) if cols else None


def build_design(df: pd.DataFrame, features: list[str], scaler: F.TrainingScaler | None,
                 subsectors: list[str] = cfg.SUBSECTORS, origin=None, with_labels: bool = True) -> Design:
    """Model-ready design from a complete-case dataset (inapplicable = 0, controls unscaled).

    ``origin`` (the earliest forecast origin being scaled) is passed to the scaler's
    look-ahead guard; leave it None only for the scaler's own training rows.
    """
    unknown = sorted(set(df["subsector"]) - set(subsectors))
    if unknown:
        raise ValueError(f"subsectors outside the prediction universe: {unknown}")
    d = df.sort_values(["month_end", "subsector"]).reset_index(drop=True)
    x = d[features].astype(float)
    if x.isna().any().any():
        raise ValueError("design contains an applicable-but-missing feature; such rows must be excluded, not filled")
    app = np.column_stack([d[AUDIT + f].astype(bool).to_numpy() for f in features])
    if (x.to_numpy()[~app] != 0).any():
        raise ValueError("a structurally inapplicable cell is not encoded as 0")
    controls = [f for f in features if f in cfg.CONTROL_FEATURES]
    if controls:
        if scaler is None or list(scaler.columns) != controls:
            raise ValueError("a training scaler for the traditional controls is required")
        if not app[:, [features.index(c) for c in controls]].all():
            raise ValueError("traditional controls must be applicable to every row")
        x = scaler.transform(x, origin=origin)
    X = x.to_numpy(dtype=float)
    X[~app] = 0.0                                                   # structural zeros survive every transformation
    idx = pd.Categorical(d["subsector"], categories=subsectors).codes.astype(int)
    y = d["outperformance_target"].astype(int).to_numpy() if with_labels else None
    if y is not None and not set(np.unique(y)) <= {0, 1}:
        raise ValueError("labels must be 0/1")
    return Design(X, idx, y, app, list(features), list(subsectors), d[["subsector", "month_end"]].copy())


def build_model(design: Design, priors: mc.Priors = mc.PRIORS):
    """PyMC model with named coordinates so every parameter traces to its definition."""
    import pymc as pm

    coords = {"subsector": design.subsectors, "feature": design.features, "obs_id": design.obs_ids()}
    with pm.Model(coords=coords) as model:
        X = pm.Data("X", design.X, dims=("obs_id", "feature"))
        s = pm.Data("subsector_idx", design.sub_idx, dims="obs_id")
        alpha = pm.Normal("alpha", mu=priors.intercept_mean, sigma=priors.intercept_sd, dims="subsector")
        beta = pm.Normal("beta", mu=priors.coefficient_mean, sigma=priors.coefficient_sd, dims="feature")
        eta = alpha[s] + pm.math.dot(X, beta)
        pm.Bernoulli("y", logit_p=eta, observed=design.y, dims="obs_id")
    return model


def sample_posterior(design: Design, priors: mc.Priors, sampler: dict, seed: int):
    """Run NUTS. Returns (InferenceData, runtime seconds, captured sampler warnings)."""
    import pymc as pm

    if design.y is None:
        raise ValueError("labels are required for estimation")
    model = build_model(design, priors)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with model:
            idata = pm.sample(draws=int(sampler["draws"]), tune=int(sampler["tune"]), chains=int(sampler["chains"]),
                              cores=int(sampler.get("cores", 1)), target_accept=float(sampler["target_accept"]),
                              nuts={"max_treedepth": int(sampler.get("max_treedepth", 10))},
                              random_seed=int(seed), progressbar=False, compute_convergence_checks=False)
    msgs = sorted({f"{w.category.__name__}: {w.message}" for w in caught
                   if "ArviZ is undergoing" not in str(w.message)})
    return idata, time.time() - t0, msgs


def posterior_arrays(idata, group: str = "posterior") -> tuple[np.ndarray, np.ndarray]:
    """(alpha draws (m, n_subsectors), beta draws (m, n_features)), chains stacked."""
    g = getattr(idata, group)
    a = g["alpha"].stack(sample=("chain", "draw")).transpose("sample", "subsector").to_numpy()
    b = g["beta"].stack(sample=("chain", "draw")).transpose("sample", "feature").to_numpy()
    return a, b


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def make_bundle(fid: str, model: str, sample: str, design: Design, scaler: F.TrainingScaler | None,
                train: pd.DataFrame, priors: mc.Priors, sampler: dict, seed: int) -> dict:
    lab = pd.to_datetime(train["label_available_date"])
    return {"fit_id": fid, "model": model, "sample": sample, "features": design.features,
            "subsectors": design.subsectors, "n_slopes": len(design.features), "n_intercepts": len(design.subsectors),
            "priors": priors.to_dict(), "scaler": scaler.to_dict() if scaler is not None else None,
            "n_training_rows": design.n, "n_training_dates": int(design.obs["month_end"].nunique()),
            "training_observations": design.obs_ids(),
            "training_first_origin": str(pd.Timestamp(design.obs["month_end"].min()).date()),
            "training_last_origin": str(pd.Timestamp(design.obs["month_end"].max()).date()),
            "label_availability_cutoff": str(lab.max().date()),
            "applicable_rows_per_feature": {f: int(design.applicable[:, j].sum()) for j, f in enumerate(design.features)},
            "applicable_subsectors_per_feature": {
                f: sorted({design.subsectors[i] for i in design.sub_idx[design.applicable[:, j]]})
                for j, f in enumerate(design.features)},
            "sampler": dict(sampler), "random_seed": int(seed), "production_settings": mc.is_production(sampler)}


def save_fit(bundle: dict, idata, models_dir: Path, posteriors_dir: Path) -> dict:
    from signal_engineering.common import sha256

    models_dir.mkdir(parents=True, exist_ok=True)
    posteriors_dir.mkdir(parents=True, exist_ok=True)
    nc = posteriors_dir / f"{bundle['fit_id']}.nc"
    tmp = nc.with_suffix(".nc.tmp")
    idata.to_netcdf(str(tmp))
    tmp.replace(nc)
    bundle = {**bundle, "posterior_file": nc.name, "posterior_sha256": sha256(nc)}
    js = models_dir / f"{bundle['fit_id']}.json"
    tmpj = js.with_suffix(".json.tmp")
    tmpj.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    tmpj.replace(js)
    return bundle


def load_fit(fid: str, models_dir: Path, posteriors_dir: Path, verify: bool = True):
    """(bundle, InferenceData, scaler) for a saved fit; follows ``alias_of``."""
    import arviz as az
    from signal_engineering.common import sha256

    bundle = json.loads((models_dir / f"{fid}.json").read_text(encoding="utf-8"))
    if bundle.get("alias_of"):
        target, idata, scaler = load_fit(bundle["alias_of"], models_dir, posteriors_dir, verify)
        return {**target, "fit_id": fid, "alias_of": bundle["alias_of"], "sample": bundle["sample"]}, idata, scaler
    nc = posteriors_dir / bundle["posterior_file"]
    if verify and sha256(nc) != bundle["posterior_sha256"]:
        raise ValueError(f"{nc.name}: posterior file does not match the hash recorded in its model bundle")
    idata = az.from_netcdf(str(nc))
    idata.load()
    idata.close()
    scaler = F.TrainingScaler.from_dict(bundle["scaler"]) if bundle.get("scaler") else None
    return bundle, idata, scaler
