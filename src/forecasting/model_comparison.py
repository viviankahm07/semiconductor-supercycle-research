"""Consolidated model comparison on identical observations.

Models are compared only on the subsector-months for which every compared model has a
resolved forecast, so differences reflect the added features and not a changed sample.
Each model's own coverage is reported separately. The central chain is
traditional -> model_1 -> model_2 -> model_3; nothing here assumes a larger model wins.
"""
from __future__ import annotations

import pandas as pd

from forecasting import evaluation as E
from forecasting import model_config as mc

KEY = ["subsector", "month_end"]


def common_rows(pred: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Forecast rows restricted to the (subsector, month) keys every model covers."""
    p = pred[pred["model"].isin(models)]
    n = p.groupby(KEY)["model"].nunique()
    keys = n[n == len(models)].index
    return p.set_index(KEY).loc[keys].reset_index() if len(keys) else p.iloc[0:0]


def _paired(common: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Rows keyed by observation with both models' probabilities (b minus a comparisons)."""
    pa = common[common["model"] == a].set_index(KEY)
    pb = common[common["model"] == b].set_index(KEY)
    j = pa[["outperformance_target", "probability_mean"]].join(pb["probability_mean"].rename("p_b"))
    return j.rename(columns={"probability_mean": "p_a"}).reset_index()


def compare(pred: pd.DataFrame, models: list[str], label: str, reference: dict[str, str] | None = None,
            bootstrap: bool = True, seed: int = mc.SEED) -> pd.DataFrame:
    """One row per model: own coverage, common-sample metrics and differences to a reference.

    ``reference`` maps a model to the model it is compared against (default: the
    previous model in ``models``). Differences are model minus reference, so a negative
    Brier / log-loss difference favours the model. Intervals come from the date-block
    bootstrap of the paired differences.
    """
    have = [m for m in models if (pred["model"] == m).any()]
    common = common_rows(pred, have)
    ref = reference or {m: have[i - 1] for i, m in enumerate(have) if i > 0}
    rows = []
    for m in have:
        own = pred[pred["model"] == m]
        c = common[common["model"] == m]
        rec = {"comparison": label, "model": m, "own_rows": len(own), "own_dates": int(own["month_end"].nunique()),
               "common_rows": len(c), "common_dates": int(c["month_end"].nunique())}
        if len(c):
            rec.update({k: v for k, v in E.evaluate(c).items() if k not in ("n",)})
            if bootstrap and c["month_end"].nunique() >= 6:
                bi = E.bootstrap_interval(c, lambda g: E.brier_score(g["outperformance_target"], g["probability_mean"]), seed=seed)
                rec.update(brier_ci_low=bi["low"], brier_ci_high=bi["high"])
        r = ref.get(m)
        if r in have and len(c):
            j = _paired(common, r, m)
            y = j["outperformance_target"].astype(int)
            rec["reference_model"] = r
            rec["delta_brier"] = E.brier_score(y, j["p_b"]) - E.brier_score(y, j["p_a"])
            rec["delta_log_loss"] = E.log_loss(y, j["p_b"]) - E.log_loss(y, j["p_a"])
            if bootstrap and j["month_end"].nunique() >= 6:
                for name, fn in (("brier", E.brier_score), ("log_loss", E.log_loss)):
                    bi = E.bootstrap_interval(
                        j, lambda g, fn=fn: fn(g["outperformance_target"].astype(int), g["p_b"])
                        - fn(g["outperformance_target"].astype(int), g["p_a"]), seed=seed)
                    rec[f"delta_{name}_ci_low"], rec[f"delta_{name}_ci_high"] = bi["low"], bi["high"]
        rows.append(rec)
    return pd.DataFrame(rows)


def by_subsector(pred: pd.DataFrame, models: list[str], label: str) -> pd.DataFrame:
    common = common_rows(pred, [m for m in models if (pred["model"] == m).any()])
    rows = []
    for (m, s), g in common.groupby(["model", "subsector"], sort=False):
        rows.append({"comparison": label, "model": m, "subsector": s,
                     **E.probability_metrics(g["outperformance_target"].astype(int), g["probability_mean"])})
    return pd.DataFrame(rows)


def nonoverlapping(pred: pd.DataFrame, models: list[str], label: str) -> pd.DataFrame:
    """Brier score per model on each every-third-month subsample of the common rows."""
    common = common_rows(pred, [m for m in models if (pred["model"] == m).any()])
    rows = []
    for m, g in common.groupby("model", sort=False):
        for ph in E.nonoverlapping_phases(g, lambda x: E.brier_score(x["outperformance_target"], x["probability_mean"])):
            rows.append({"comparison": label, "model": m, "phase": ph["phase"], "n_rows": ph["n_rows"],
                         "n_dates": ph["n_dates"], "brier_score": ph["value"]})
    return pd.DataFrame(rows)


def ordered(models_present, order: list[str]) -> list[str]:
    s = set(models_present)
    return [m for m in order if m in s]
