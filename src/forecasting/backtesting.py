"""Long-only research portfolio backtest and performance metrics.

At each monthly formation date the five subsectors are ranked by posterior mean
outperformance probability, the top ``n_long`` are held at equal weight, and the
portfolio is rebalanced the following month. Returns are the actual non-overlapping
monthly holding-period returns of the equal-weighted subsector portfolios (same
execution convention and five-subsector benchmark as the targets); the three-month
forecast returns are never compounded as if they were sequential.

A date without forecasts for every subsector forms no portfolio (primary comparison
requires complete coverage). A missing constituent or benchmark return leaves that
month's portfolio return missing and flagged; weights are never changed after the fact.

Turnover is measured between target weights (drift within the month is ignored):
one-way turnover = max(buys, sells), equal to 1 for the initial purchase. Hypothetical
costs are charged per unit of notional traded (buys + sells); they are illustrative
sensitivity assumptions, not realised transaction costs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting import config as cfg
from forecasting import model_config as mc


def select(probabilities: pd.Series, n_long: int, order: list[str]) -> list[str]:
    """Top ``n_long`` subsectors; exact ties resolved by the fixed ``order``."""
    rank = {s: i for i, s in enumerate(order)}
    ranked = sorted(probabilities.index, key=lambda s: (-float(probabilities[s]), rank[s]))
    return ranked[:n_long]


def run_backtest(pred: pd.DataFrame, subsector_returns: pd.DataFrame, benchmark: pd.DataFrame,
                 n_long: int | None = None, order: list[str] | None = None, cost_bps: list[float] | None = None,
                 prob_col: str = "probability_mean", require_all: bool | None = None):
    """Backtest one model's forecasts. Returns (monthly table, constituent weights table)."""
    n_long = int(mc.PORTFOLIO["n_long"] if n_long is None else n_long)
    order = list(cfg.SUBSECTORS if order is None else order)
    cost_bps = list(mc.PORTFOLIO["transaction_cost_bps"] if cost_bps is None else cost_bps)
    require_all = bool(mc.PORTFOLIO["require_all_subsector_forecasts"] if require_all is None else require_all)
    sr = subsector_returns.set_index(["subsector", "formation_date"])
    bm = benchmark.set_index("formation_date")
    prev = {s: 0.0 for s in order}
    monthly, weights = [], []
    for t, g in pred.groupby("month_end", sort=True):
        p = g.set_index("subsector")[prob_col].dropna()
        rec = {"formation_date": t, "n_forecasts": int(len(p)), "selected": "", "status": "ok",
               "portfolio_return": np.nan, "benchmark_return": np.nan, "active_return": np.nan,
               "buys": np.nan, "sells": np.nan, "turnover_one_way": np.nan, "notional_traded": np.nan,
               "execution_start": pd.NaT, "execution_end": pd.NaT}
        if (require_all and set(p.index) != set(order)) or len(p) < n_long:
            rec["status"] = "incomplete_forecast_coverage"
            monthly.append(rec)
            continue
        chosen = select(p, n_long, [s for s in order if s in p.index])
        w = {s: (1.0 / n_long if s in chosen else 0.0) for s in order}
        buys = sum(max(w[s] - prev[s], 0.0) for s in order)
        sells = sum(max(prev[s] - w[s], 0.0) for s in order)
        rec.update(selected=";".join(chosen), buys=buys, sells=sells, turnover_one_way=max(buys, sells),
                   notional_traded=buys + sells)
        rets, missing = [], []
        for s in order:
            r = sr.loc[(s, t)] if (s, t) in sr.index else None
            ok = r is not None and r["return_status"] == "complete"
            weights.append({"formation_date": t, "subsector": s, "probability": float(p.get(s, np.nan)),
                            "weight": w[s], "previous_weight": prev[s],
                            "holding_return": float(r["subsector_return"]) if ok else np.nan,
                            "return_status": r["return_status"] if r is not None else "not_constructed"})
            if w[s] > 0:
                if ok:
                    rets.append(w[s] * float(r["subsector_return"]))
                else:
                    missing.append(s)
        b = bm.loc[t] if t in bm.index else None
        if missing:
            rec["status"] = "missing_constituent_return:" + ",".join(missing)
        elif b is None or b["return_status"] != "complete":
            rec["status"] = "missing_benchmark_return"
        else:
            sel = sr.loc[[(s, t) for s in chosen]]
            rec.update(portfolio_return=float(sum(rets)), benchmark_return=float(b["benchmark_return"]),
                       execution_start=sel["execution_start_min"].min(), execution_end=sel["execution_end_max"].max())
            rec["active_return"] = rec["portfolio_return"] - rec["benchmark_return"]
        prev = w
        monthly.append(rec)
    m = pd.DataFrame(monthly)
    if len(m):
        for c in cost_bps:
            cost = m["notional_traded"] * float(c) / 1e4
            m[f"portfolio_return_net_{c:g}bps"] = m["portfolio_return"] - cost
            m[f"active_return_net_{c:g}bps"] = m[f"portfolio_return_net_{c:g}bps"] - m["benchmark_return"]
    return m, pd.DataFrame(weights)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compound(returns) -> float:
    r = np.asarray(returns, float)
    return float(np.prod(1.0 + r) - 1.0) if len(r) else np.nan


def max_drawdown(returns) -> float:
    """Largest peak-to-trough loss of the compounded wealth path (a non-positive number)."""
    r = np.asarray(returns, float)
    if not len(r):
        return np.nan
    w = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    return float((w / np.maximum.accumulate(w) - 1.0).min())


def information_ratio(active) -> float:
    a = np.asarray(active, float)
    sd = a.std(ddof=1) if len(a) > 1 else np.nan
    return float(a.mean() / sd) if len(a) > 1 and sd > 0 else np.nan


def performance_metrics(monthly: pd.DataFrame, cost_bps: float = 0, periods_per_year: int | None = None) -> dict:
    """Metrics over months with a complete portfolio and benchmark return."""
    ppy = int(mc.PORTFOLIO["periods_per_year"] if periods_per_year is None else periods_per_year)
    col = f"portfolio_return_net_{cost_bps:g}bps"
    ok = monthly[monthly["status"].eq("ok")] if len(monthly) else monthly
    n = len(ok)
    out = {"transaction_cost_bps": cost_bps, "n_months": n, "n_months_skipped": int(len(monthly) - n),
           "first_formation": ok["formation_date"].min() if n else pd.NaT,
           "last_formation": ok["formation_date"].max() if n else pd.NaT}
    if not n:
        return out
    r, b = ok[col].to_numpy(float), ok["benchmark_return"].to_numpy(float)
    a = r - b
    cum, bcum = compound(r), compound(b)
    ir = information_ratio(a)
    out.update({"cumulative_return": cum, "benchmark_cumulative_return": bcum,
                "relative_wealth": (1 + cum) / (1 + bcum),
                "annualized_return": float((1 + cum) ** (ppy / n) - 1),
                "benchmark_annualized_return": float((1 + bcum) ** (ppy / n) - 1),
                "annualized_volatility": float(r.std(ddof=1) * np.sqrt(ppy)) if n > 1 else np.nan,
                "mean_active_return": float(a.mean()),
                "tracking_error": float(a.std(ddof=1)) if n > 1 else np.nan,
                "information_ratio": ir, "information_ratio_annualized": ir * np.sqrt(ppy) if np.isfinite(ir) else np.nan,
                "max_drawdown": max_drawdown(r), "benchmark_max_drawdown": max_drawdown(b),
                "mean_turnover_one_way": float(ok["turnover_one_way"].mean()),
                "mean_turnover_one_way_ex_initial": float(ok["turnover_one_way"].iloc[1:].mean()) if n > 1 else np.nan,
                "hit_rate_active": float((a > 0).mean())})
    return out


def backtest_summary(monthly: pd.DataFrame, cost_bps: list[float] | None = None) -> pd.DataFrame:
    cost_bps = list(mc.PORTFOLIO["transaction_cost_bps"] if cost_bps is None else cost_bps)
    return pd.DataFrame([performance_metrics(monthly, c) for c in cost_bps])
