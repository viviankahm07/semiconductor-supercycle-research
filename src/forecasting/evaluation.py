"""Probability-forecast and ranking evaluation.

Primary probability metrics: Brier score and log loss. Ranking quality: the monthly
cross-sectional information coefficient IC_t = Spearman(probability, realised forward
relative return) across the subsectors eligible at forecast date t, and
ICIR = mean(IC_t) / std(IC_t) (unannualised).

Three-month forward windows from monthly origins overlap and the five subsectors share
one industry cycle, so rows are not independent. Uncertainty is therefore estimated by
resampling whole forecast dates in blocks (never individual subsector-month rows), with
a non-overlapping every-third-month comparison as a sensitivity check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from forecasting import model_config as mc


# --------------------------------------------------------------------------- #
# Probability metrics
# --------------------------------------------------------------------------- #
def brier_score(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2)) if len(y) else np.nan


def log_loss(y, p, eps: float | None = None) -> float:
    eps = float(mc.EVAL["probability_clip"] if eps is None else eps)
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) if len(y) else np.nan


def accuracy(y, p, threshold: float | None = None) -> float:
    thr = float(mc.EVAL["classification_threshold"] if threshold is None else threshold)
    y, p = np.asarray(y, int), np.asarray(p, float)
    return float(np.mean((p > thr).astype(int) == y)) if len(y) else np.nan


def roc_auc(y, p) -> float:
    """Mann-Whitney AUC with average ranks for ties; NaN when only one class is present."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def probability_metrics(y, p) -> dict:
    y = np.asarray(y, int)
    n, k = len(y), int(np.sum(y))
    single = n > 0 and (k == 0 or k == n)
    return {"n": n, "n_positive": k, "n_negative": n - k, "observed_frequency": k / n if n else np.nan,
            "mean_probability": float(np.mean(p)) if n else np.nan, "brier_score": brier_score(y, p),
            "log_loss": log_loss(y, p), "accuracy": accuracy(y, p), "roc_auc": roc_auc(y, p),
            "single_class": bool(single),
            "note": "single-class subset: ROC-AUC undefined, accuracy uninformative" if single else ""}


def calibration_table(y, p, bins: list[float] | None = None) -> pd.DataFrame:
    """Observed frequency by probability bin (right-closed last bin)."""
    edges = np.asarray(mc.EVAL["calibration_bins"] if bins is None else bins, float)
    y, p = np.asarray(y, int), np.asarray(p, float)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        rows.append({"bin_low": edges[b], "bin_high": edges[b + 1], "n": int(m.sum()),
                     "mean_probability": float(p[m].mean()) if m.any() else np.nan,
                     "observed_frequency": float(y[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Information coefficient
# --------------------------------------------------------------------------- #
def ic_by_date(df: pd.DataFrame, prob_col: str = "probability_mean", ret_col: str = "forward_relative_return_3m",
               min_n: int | None = None) -> pd.DataFrame:
    """One row per forecast date: Spearman (primary) and Pearson IC across subsectors."""
    min_n = int(mc.EVAL["ic_min_cross_section"] if min_n is None else min_n)
    rows = []
    for t, g in df.groupby("month_end", sort=True):
        g = g.dropna(subset=[prob_col, ret_col])
        rec = {"month_end": t, "n_subsectors": len(g), "ic_spearman": np.nan, "ic_pearson": np.nan,
               "valid": False, "reason": ""}
        if len(g) < min_n:
            rec["reason"] = f"fewer_than_{min_n}_subsectors"
        elif g[prob_col].nunique() < 2:
            rec["reason"] = "constant_forecasts"
        elif g[ret_col].nunique() < 2:
            rec["reason"] = "constant_returns"
        else:
            rec.update(ic_spearman=float(stats.spearmanr(g[prob_col], g[ret_col]).statistic),
                       ic_pearson=float(stats.pearsonr(g[prob_col], g[ret_col]).statistic), valid=True)
        rows.append(rec)
    return pd.DataFrame(rows, columns=["month_end", "n_subsectors", "ic_spearman", "ic_pearson", "valid", "reason"])


def ic_summary(ic: pd.DataFrame) -> dict:
    v = ic[ic["valid"]] if len(ic) else ic
    n = len(v)
    out = {"n_forecast_dates": int(len(ic)), "n_valid_ic_dates": int(n), "mean_ic": np.nan, "std_ic": np.nan,
           "icir": np.nan, "pct_positive_ic": np.nan, "mean_ic_pearson": np.nan}
    if n:
        s = v["ic_spearman"]
        sd = float(s.std(ddof=1)) if n > 1 else np.nan
        out.update(mean_ic=float(s.mean()), std_ic=sd,
                   icir=float(s.mean() / sd) if n > 1 and sd > 0 else np.nan,
                   pct_positive_ic=float((s > 0).mean()), mean_ic_pearson=float(v["ic_pearson"].mean()))
    return out


# --------------------------------------------------------------------------- #
# Dependence-aware uncertainty
# --------------------------------------------------------------------------- #
def block_bootstrap_dates(dates, n_resamples: int | None = None, block: int | None = None,
                          seed: int = mc.SEED) -> list[np.ndarray]:
    """Circular moving-block resamples of the ordered unique forecast dates."""
    b = mc.EVAL["bootstrap"]
    n_resamples = int(b["n_resamples"] if n_resamples is None else n_resamples)
    block = int(b["block_length_dates"] if block is None else block)
    u = np.sort(pd.to_datetime(pd.Series(dates)).unique())
    n = len(u)
    if n == 0:
        return []
    rng = np.random.default_rng(int(seed))
    n_blocks = int(np.ceil(n / block))
    out = []
    for _ in range(n_resamples):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
        out.append(u[idx])
    return out


def bootstrap_interval(df: pd.DataFrame, statistic, n_resamples: int | None = None, block: int | None = None,
                       seed: int = mc.SEED, level: float = mc.CI) -> dict:
    """Percentile interval of ``statistic(frame)`` under the date-block bootstrap.

    Whole dates are resampled (with their subsector rows kept together); a date drawn
    twice contributes its rows twice.
    """
    groups = {pd.Timestamp(t): g for t, g in df.groupby("month_end")}
    vals = []
    for dates in block_bootstrap_dates(df["month_end"], n_resamples, block, seed):
        parts = [groups[pd.Timestamp(t)].assign(month_end=pd.Timestamp("2000-01-31") + pd.offsets.MonthEnd(i))
                 for i, t in enumerate(dates)]
        v = statistic(pd.concat(parts, ignore_index=True))
        if v is not None and np.isfinite(v):
            vals.append(v)
    if len(vals) < 20:
        return {"low": np.nan, "high": np.nan, "n_valid_resamples": len(vals)}
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"low": float(lo), "high": float(hi), "n_valid_resamples": len(vals)}


def nonoverlapping_phases(df: pd.DataFrame, statistic, step: int | None = None) -> list[dict]:
    """``statistic`` on each every-``step``-months subsample (non-overlapping label windows)."""
    step = int(mc.EVAL["nonoverlapping_step_months"] if step is None else step)
    m = pd.to_datetime(df["month_end"])
    idx = m.dt.year * 12 + m.dt.month
    out = []
    for ph in range(step):
        g = df[(idx % step == ph).to_numpy()]
        out.append({"phase": ph, "n_rows": len(g), "n_dates": int(g["month_end"].nunique()),
                    "value": statistic(g) if len(g) else np.nan})
    return out


def evaluate(df: pd.DataFrame, prob_col: str = "probability_mean", y_col: str = "outperformance_target",
             ret_col: str = "forward_relative_return_3m") -> dict:
    """All headline metrics for one model on one set of resolved forecasts."""
    out = probability_metrics(df[y_col].astype(int), df[prob_col])
    out["n_dates"] = int(df["month_end"].nunique())
    if ret_col in df:
        out.update(ic_summary(ic_by_date(df, prob_col, ret_col)))
    return out
