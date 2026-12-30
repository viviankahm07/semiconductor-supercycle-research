"""Parameters and paths for model estimation, validation and evaluation.

Read from config/forecasting_model_config.json. Feature lists and model membership
come only from the feature registry (via forecasting.config).
"""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass

from forecasting import config as cfg

ROOT = cfg.ROOT
CONFIG_FILE = ROOT / "config" / "forecasting_model_config.json"
MCFG = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Priors:
    intercept_mean: float
    intercept_sd: float
    coefficient_mean: float
    coefficient_sd: float

    @classmethod
    def from_config(cls, d: dict | None = None) -> "Priors":
        d = d or MCFG["priors"]
        for k in ("intercept", "coefficient"):
            if d[k]["distribution"] != "normal":
                raise ValueError(f"only normal priors are supported ({k}: {d[k]['distribution']})")
        return cls(float(d["intercept"]["mean"]), float(d["intercept"]["sd"]),
                   float(d["coefficient"]["mean"]), float(d["coefficient"]["sd"]))

    def to_dict(self) -> dict:
        return {"intercept": {"distribution": "normal", "mean": self.intercept_mean, "sd": self.intercept_sd},
                "coefficient": {"distribution": "normal", "mean": self.coefficient_mean, "sd": self.coefficient_sd}}


PRIORS = Priors.from_config()
PRODUCTION_SAMPLER = dict(MCFG["sampler"]["production"])
SEED = int(MCFG["sampler"]["random_seed"])
PRIOR_PREDICTIVE = MCFG["prior_predictive"]
CONVERGENCE = MCFG["convergence"]
CI = float(MCFG["credible_interval"])
Q_LO, Q_HI = (1 - CI) / 2, 1 - (1 - CI) / 2
BASELINES = MCFG["baselines"]
FITS = MCFG["fits"]
VALIDATION = MCFG["chronological_validation"]
EVAL = MCFG["evaluation"]
PORTFOLIO = MCFG["portfolio"]
TESTING = MCFG["testing"]

ABLATION_CHAIN = list(FITS["primary_ablation"]["models"])          # traditional -> model_1 -> model_2 -> model_3
S11_PAIR = list(FITS["s11_comparison"]["models"])
BASELINE_MODELS = ["naive", "beta_bernoulli"]

DATASETS_DIR = ROOT / MCFG["dataset_stage"]["datasets_dir"]
DATASET_RUN_METADATA = ROOT / MCFG["dataset_stage"]["run_metadata"]
GATE_RESULTS = ROOT / MCFG["dataset_stage"]["gate_results"]

OUT = {k: cfg.OUT_DIR / k for k in ("models", "posteriors", "predictions", "evaluation", "backtests", "diagnostics")}
DEV_DIR = cfg.OUT_DIR / "dev_runs"                                 # partial / development runs never touch OUT
DOC_FILE = cfg.DOC_DIR / "model-estimation.md"
FIG_DIR = cfg.FIG_DIR / "model-estimation"                         # under the git-ignored figures directory
TESTING_DOC_FILE = cfg.DOC_DIR / "out-of-sample-results.md"
TESTING_FIG_DIR = cfg.FIG_DIR / "out-of-sample"
RUN_METADATA = "model_run_metadata.json"


def fit_id(sample: str, model: str) -> str:
    return f"{sample}__{model}"


def fit_seed(fid: str, base: int = SEED) -> int:
    return int(base + zlib.crc32(fid.encode("utf-8")) % 100000)


def is_production(sampler: dict) -> bool:
    keys = ("chains", "tune", "draws", "target_accept")
    return all(sampler.get(k) == PRODUCTION_SAMPLER[k] for k in keys)
