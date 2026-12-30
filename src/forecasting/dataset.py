"""Master forecasting table, model eligibility and complete-case datasets.

The master keeps every analysis-period subsector-month (nothing is dropped because a
more complex model cannot use it). A row is eligible for a model when its label is
eligible and every *applicable* feature of that model is observed; structurally
inapplicable features never make a row ineligible. Model-ready datasets encode
inapplicable features as 0 (a design convention, not an observed neutral signal) and
keep the applicability flags as audit columns only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting import config as cfg
from forecasting import features as F

KEY = ["subsector", "month_end"]
TARGET_KEEP = ["forecast_origin", "research_period", "forward_return_start_date", "forward_return_end_date",
               "label_available_date", "forward_subsector_return_3m", "forward_benchmark_return_3m",
               "forward_relative_return_3m", "outperformance_target", "label_eligible", "missing_label_reason"]


def master(targets: pd.DataFrame, feat_wide: pd.DataFrame, models: dict = cfg.MODELS) -> pd.DataFrame:
    m = targets[KEY + TARGET_KEEP].merge(feat_wide, on=KEY, how="left", validate="one_to_one")
    for name, feats in models.items():
        miss = [m[f"{f}__status"].eq(F.MISSING) for f in feats]
        any_miss = pd.concat(miss, axis=1).any(axis=1)
        m[f"eligible__{name}"] = m["label_eligible"] & ~any_miss
        lab = np.where(m["label_eligible"], "", "label:" + m["missing_label_reason"].fillna("ineligible"))
        mf = pd.Series("", index=m.index)
        for f, x in zip(feats, miss):
            mf = mf.where(~x, mf + np.where(mf.eq(""), "", ",") + f)
        feat_txt = np.where(mf.eq(""), "", "missing_features:" + mf)
        reasons = [";".join(p for p in pair if p) for pair in zip(lab, feat_txt)]
        m[f"exclusion_reason__{name}"] = reasons
    m["eligible__common_primary"] = m[[f"eligible__{x}" for x in cfg.PRIMARY_MODELS]].all(axis=1)
    m["eligible__common_with_s11"] = m["eligible__common_primary"] & m[
        [f"eligible__{x}" for x in cfg.EXTENSION_MODELS]].all(axis=1)
    return m.sort_values(["month_end", "subsector"]).reset_index(drop=True)


def model_dataset(m: pd.DataFrame, features: list[str], mask: pd.Series) -> pd.DataFrame:
    d = m.loc[mask.fillna(False).astype(bool)].copy()
    design = F.design_values(d, features)
    out = d[KEY + TARGET_KEEP].copy()
    for f in features:
        out[f] = design[f]
    for f in features:
        out[f"audit_applicable__{f}"] = d[f"{f}__applicable"]
    if out[features].isna().any().any():
        raise AssertionError("complete-case dataset contains a missing applicable feature")
    return out.reset_index(drop=True)


DATASET_FILES = {"traditional": "traditional_model_dataset.csv", "model_1": "model_1_dataset.csv",
                 "model_2": "model_2_dataset.csv", "model_3": "model_3_dataset.csv",
                 "model_3_s11_extension": "model_3_s11_extension_dataset.csv"}
COMMON_PRIMARY_FILE = "common_primary_model_dataset.csv"
COMMON_S11_FILE = "common_s11_extension_comparison_dataset.csv"


def all_datasets(m: pd.DataFrame, models: dict = cfg.MODELS) -> dict[str, pd.DataFrame]:
    """Per-model complete-case datasets plus the common samples.

    The common primary sample is the intersection of the four primary models'
    eligibility (equal to model 3 eligibility because the models are nested); it
    carries the model 3 columns so every primary model can be fitted on it. The S11
    comparison sample is kept separate so it never shrinks the primary cohort.
    """
    out = {DATASET_FILES[name]: model_dataset(m, models[name], m[f"eligible__{name}"]) for name in DATASET_FILES}
    widest = max(cfg.PRIMARY_MODELS, key=lambda x: len(models[x]))
    out[COMMON_PRIMARY_FILE] = model_dataset(m, models[widest], m["eligible__common_primary"])
    ext = cfg.EXTENSION_MODELS[0]
    out[COMMON_S11_FILE] = model_dataset(m, models[ext], m["eligible__common_with_s11"])
    return out
