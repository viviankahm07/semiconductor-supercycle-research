"""Correlation estimates and their uncertainty for short, serially dependent series.

* Pearson and Spearman on matched pairs (no filling, no winsorizing).
* Effective sample size for autocorrelated pairs (Bartlett / Bayley-Hammersley):
  n_eff = n / (1 + 2 sum_j r_x(j) r_y(j)), j = 1..floor(n/4), clipped to [2, n].
* Fisher-z p-value and interval on n_eff (Spearman: Fieller variance factor 1.06).
  Not reported when n_eff < MIN_EFFECTIVE_N.
* Moving-block bootstrap percentile intervals (block 4 quarters / 6 months,
  2000 draws, seed derived deterministically from the test identity).
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy import stats

from temporal_modelling import config as cfg


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return np.nan
    return pearson(stats.rankdata(x), stats.rankdata(y))


def autocorr(x, j: int) -> float:
    x = np.asarray(x, float)
    if len(x) <= j + 1:
        return 0.0
    x = x - x.mean()
    den = np.sum(x * x)
    return float(np.sum(x[j:] * x[:-j]) / den) if den > 0 else 0.0


def effective_n(x, y) -> float:
    n = len(x)
    if n < 4:
        return float(n)
    L = max(1, n // 4)
    s = sum(autocorr(x, j) * autocorr(y, j) for j in range(1, L + 1))
    return float(np.clip(n / (1 + 2 * s), 2, n))


def fisher(r: float, n_eff: float, rank: bool = False, level: float = cfg.CI_LEVEL) -> tuple[float, float, float]:
    """(p, lo, hi) two-sided on the effective sample size; NaN when not defensible."""
    if not np.isfinite(r) or n_eff < cfg.MIN_EFFECTIVE_N or abs(r) >= 1:
        return np.nan, np.nan, np.nan
    se = np.sqrt((1.06 if rank else 1.0) / (n_eff - 3))
    z = np.arctanh(r)
    crit = stats.norm.ppf(0.5 + level / 2)
    p = 2 * (1 - stats.norm.cdf(abs(z) / se))
    return float(p), float(np.tanh(z - crit * se)), float(np.tanh(z + crit * se))


def seed_for(*parts) -> int:
    return (cfg.SEED + zlib.crc32("|".join(map(str, parts)).encode())) % (2 ** 32)


def block_indices(n: int, block: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap index matrix (draws x n)."""
    block = max(1, min(block, n))
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(draws, -1)[:, :n]
    return idx


def _rowcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (a * b).sum(axis=1) / den
    r[den == 0] = np.nan
    return r


def block_bootstrap(x, y, block: int, seed: int, draws: int = cfg.BOOT_DRAWS,
                    level: float = cfg.CI_LEVEL) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    out = {"boot_pearson_lo": np.nan, "boot_pearson_hi": np.nan, "boot_spearman_lo": np.nan,
           "boot_spearman_hi": np.nan, "boot_valid_draws": 0, "boot_block": block}
    if n < 4:
        return out
    rng = np.random.default_rng(seed)
    idx = block_indices(n, block, draws, rng)
    xb, yb = x[idx], y[idx]
    rp = _rowcorr(xb, yb)
    rs = _rowcorr(stats.rankdata(xb, axis=1), stats.rankdata(yb, axis=1))
    a = (1 - level) / 2
    ok = np.isfinite(rp)
    if ok.sum() >= draws // 2:
        out["boot_pearson_lo"], out["boot_pearson_hi"] = np.quantile(rp[ok], [a, 1 - a])
    ok2 = np.isfinite(rs)
    if ok2.sum() >= draws // 2:
        out["boot_spearman_lo"], out["boot_spearman_hi"] = np.quantile(rs[ok2], [a, 1 - a])
    out["boot_valid_draws"] = int(ok.sum())
    return out


def sign_of(v: float) -> str:
    if not np.isfinite(v):
        return ""
    return "positive" if v > 0 else ("negative" if v < 0 else "zero")


def direction_match(expected: str, r: float):
    """True / False against the hypothesis; None when the hypothesis is ambiguous or r is missing."""
    if not np.isfinite(r) or expected not in ("positive", "negative"):
        return None
    return (r > 0) if expected == "positive" else (r < 0)


def correlation_block(x, y, freq: str, seed: int, bootstrap: bool = True) -> dict:
    """Full set of correlation statistics for one matched sample."""
    n = len(x)
    rp, rs = pearson(x, y), spearman(x, y)
    ne = effective_n(x, y) if n >= 4 else np.nan
    pp, plo, phi = fisher(rp, ne)
    ps, slo, shi = fisher(rs, ne, rank=True)
    d = {"n_pairs": n, "pearson": rp, "spearman": rs, "effective_n": ne,
         "pearson_p_neff": pp, "pearson_ci_lo_neff": plo, "pearson_ci_hi_neff": phi,
         "spearman_p_neff": ps, "spearman_ci_lo_neff": slo, "spearman_ci_hi_neff": shi}
    if bootstrap:
        d.update(block_bootstrap(x, y, cfg.BLOCK[freq], seed))
        d["boot_unreliable"] = bool(n < 3 * cfg.BLOCK[freq])
    return d
