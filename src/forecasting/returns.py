"""Company, subsector and benchmark monthly holding-period returns.

Convention (config/forecasting_config.json -> execution_convention):

* Formation at calendar month-end t, using only information available then.
* Execution at the close of each company's first priced session strictly after t
  (its own exchange calendar). Information is cut at the end of the month-end day, so
  no execution close can precede information used by the forecast.
* Holding period t: execution close after t -> execution close after t+1, so
  R_i,t = prod(1 + r_d) - 1 over priced days d in (exec_t, exec_t+1].
* Execution uses the next executable close. If that is more than
  ``max_execution_delay_days`` after the month-end the holding period is unavailable
  (a continuing suspension), unless every other universe company on the same exchange
  was also unpriced (an exchange-wide closure, e.g. Lunar New Year). Short halts within
  the tolerance are executed at the resumption close and flagged. Nothing is interpolated.
* Subsector: equal weight over companies eligible at formation; any eligible constituent
  without a complete return makes the subsector return incomplete (its weight is never
  redistributed). Benchmark: equal-weighted mean of the five subsectors, all five required.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting import config as cfg


def month_ends(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start) + pd.offsets.MonthEnd(0), end, freq="ME")


def next_month_end(d: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(d) + pd.offsets.MonthEnd(1)


# --------------------------------------------------------------------------- #
# Execution dates
# --------------------------------------------------------------------------- #
def priced_days(daily: pd.DataFrame) -> pd.DataFrame:
    """Trading observations with a price (market-cap-only rows are not tradable)."""
    d = daily[daily["is_trading_observation"] & daily["has_price"]].copy()
    return d.sort_values(["ric", "date"]).reset_index(drop=True)


def execution_dates(px: pd.DataFrame, months: pd.DatetimeIndex, data_end: pd.Timestamp,
                    max_delay: int = cfg.MAX_EXEC_DELAY, daily: pd.DataFrame | None = None,
                    companies: pd.DataFrame | None = None) -> pd.DataFrame:
    """First priced session strictly after each month-end, per company.

    Status (gaps are never interpolated; the actual next executable close is used):
    * ``ok``: the session is within ``max_delay`` days (``halt_before_execution`` marks a
      short suspension, i.e. market-cap-only rows, before it), or later but every other
      universe company on the same exchange was unpriced in between too (an
      exchange-wide closure such as Lunar New Year; ``exchange_closure`` = True);
    * ``suspended_at_execution``: a longer gap with suspension rows (no executable close);
    * ``execution_delayed``: a longer gap that cannot be attributed to a closure
      (single-company exchanges cannot be checked against peers);
    * ``beyond_data_end`` / ``no_price_after_month_end``: no later priced session.
    """
    exch = {} if companies is None else dict(zip(companies["ric"], companies["exchange"]))
    halted = {}
    if daily is not None:
        nt = daily[~(daily["is_trading_observation"] & daily["has_price"])]
        halted = {r: np.sort(g["date"].to_numpy()) for r, g in nt.groupby("ric")}
    priced = {r: g["date"].to_numpy() for r, g in px.groupby("ric", sort=True)}
    rows = []
    for ric, dates in priced.items():
        pos = np.searchsorted(dates, months.to_numpy(), side="right")
        peers = [r for r, e in exch.items() if e == exch.get(ric) and r != ric and r in priced]
        for m, p in zip(months, pos):
            ex = pd.Timestamp(dates[p]) if p < len(dates) else pd.NaT
            closure = halt = False
            if pd.isna(ex):
                status = "beyond_data_end" if (data_end - m).days <= max_delay else "no_price_after_month_end"
                delay = np.nan
            else:
                delay = (ex - m).days
                h = halted.get(ric)
                lo, hi = np.datetime64(m), np.datetime64(ex)
                halt = bool(h is not None and ((h > lo) & (h < hi)).any())
                if delay <= max_delay:
                    status = "ok"
                elif halt:
                    status = "suspended_at_execution"
                else:
                    peer_traded = [((priced[q] > lo) & (priced[q] < hi)).any() for q in peers]
                    # a peer must be priced on both sides of the gap to show a common closure
                    peer_live = [(priced[q] >= hi).any() and (priced[q] <= lo).any() for q in peers]
                    closure = bool(peers) and any(peer_live) and not any(peer_traded)
                    status = "ok" if closure else "execution_delayed"
            rows.append({"ric": ric, "month_end": m, "execution_date": ex, "execution_delay_days": delay,
                         "execution_status": status, "exchange_closure": closure,
                         "halt_before_execution": bool(halt and status == "ok")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Company returns
# --------------------------------------------------------------------------- #
def formation_eligibility(company_monthly: pd.DataFrame, companies: pd.DataFrame,
                          months: pd.DatetimeIndex) -> pd.DataFrame:
    """Eligibility at formation from information available at the month-end only."""
    grid = pd.MultiIndex.from_product([companies["ric"], months], names=["ric", "month_end"]).to_frame(index=False)
    grid = grid.merge(companies[["ric", "company", "subsector"]], on="ric", how="left")
    cm = company_monthly[["ric", "month_end", "is_listed", "eligible_for_market_analysis", "market_date"]]
    g = grid.merge(cm, on=["ric", "month_end"], how="left")
    listed = g["is_listed"].eq(True)
    mkt = g["eligible_for_market_analysis"].eq(True)
    g["formation_eligible"] = listed & mkt
    g["eligibility_reason"] = np.select([~listed, ~mkt], ["not_listed_at_formation", "no_price_within_10_days"],
                                        "eligible")
    return g.drop(columns=["is_listed", "eligible_for_market_analysis"])


def company_returns(daily: pd.DataFrame, company_monthly: pd.DataFrame, companies: pd.DataFrame,
                    months: pd.DatetimeIndex, data_end: pd.Timestamp) -> pd.DataFrame:
    """One row per company x formation month-end."""
    px = priced_days(daily)
    all_m = months.append(pd.DatetimeIndex([next_month_end(months[-1])]))
    ex = execution_dates(px, all_m, data_end, daily=daily, companies=companies).set_index(["ric", "month_end"])
    elig = formation_eligibility(company_monthly, companies, months)
    by_ric = {r: g for r, g in px.groupby("ric", sort=True)}
    out = []
    for r in elig.itertuples(index=False):
        t, t1 = r.month_end, next_month_end(r.month_end)
        row = r._asdict()
        s = ex.loc[(r.ric, t)] if (r.ric, t) in ex.index else None
        e = ex.loc[(r.ric, t1)] if (r.ric, t1) in ex.index else None
        row.update(execution_start=s["execution_date"] if s is not None else pd.NaT,
                   execution_end=e["execution_date"] if e is not None else pd.NaT,
                   start_status=s["execution_status"] if s is not None else "no_price_data",
                   end_status=e["execution_status"] if e is not None else "no_price_data",
                   execution_start_delay_days=s["execution_delay_days"] if s is not None else np.nan,
                   execution_via_exchange_closure=bool((s is not None and s["exchange_closure"])
                                                       or (e is not None and e["exchange_closure"])),
                   execution_after_short_halt=bool((s is not None and s["halt_before_execution"])
                                                   or (e is not None and e["halt_before_execution"])),
                   n_return_days=0, n_missing_daily_returns=0, contains_trading_gap=False,
                   contains_extreme_daily_return=False, holding_return=np.nan)
        if not r.formation_eligible:
            status = "not_eligible"
        elif row["start_status"] != "ok":
            status = f"start_{row['start_status']}"
        elif row["end_status"] != "ok":
            status = f"end_{row['end_status']}"
        else:
            g = by_ric[r.ric]
            w = g[(g["date"] > row["execution_start"]) & (g["date"] <= row["execution_end"])]
            rr = w[cfg.RETURN_COL]
            row["n_return_days"] = int(len(w))
            row["n_missing_daily_returns"] = int(rr.isna().sum())
            row["contains_trading_gap"] = bool((w["days_since_prev_price"] > cfg.GAP_DAYS).any())
            row["contains_extreme_daily_return"] = bool(w["extreme_return_flag"].any())
            if len(w) == 0:
                status = "no_return_days"
            elif row["n_missing_daily_returns"]:
                status = "missing_daily_return"
            else:
                row["holding_return"] = float(np.prod(1.0 + rr.to_numpy()) - 1.0)
                status = "complete"
        row["return_status"] = status
        row["return_available_date"] = row["execution_end"] if status == "complete" else pd.NaT
        out.append(row)
    df = pd.DataFrame(out).rename(columns={"month_end": "formation_date"})
    df["holding_period_end_month"] = df["formation_date"] + pd.offsets.MonthEnd(1)
    df["research_period"] = cfg.period_of(df["formation_date"]).to_numpy()
    cols = ["ric", "company", "subsector", "formation_date", "holding_period_end_month", "research_period",
            "formation_eligible", "eligibility_reason", "market_date", "execution_start", "start_status",
            "execution_end", "end_status", "execution_start_delay_days", "execution_via_exchange_closure", "execution_after_short_halt", "n_return_days", "n_missing_daily_returns", "contains_trading_gap",
            "contains_extreme_daily_return", "holding_return", "return_status", "return_available_date"]
    return df[cols].sort_values(["subsector", "ric", "formation_date"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Subsector portfolios and benchmark
# --------------------------------------------------------------------------- #
def subsector_returns(cr: pd.DataFrame, subsectors: list[str] = cfg.SUBSECTORS,
                      min_constituents: int = cfg.MIN_CONSTITUENTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Equal-weighted monthly portfolios; returns (subsector returns, constituent weights)."""
    c = cr[cr["subsector"].isin(subsectors)].copy()
    n = c[c["formation_eligible"]].groupby(["subsector", "formation_date"]).size()
    c["n_eligible"] = [int(n.get((s, t), 0)) for s, t in zip(c["subsector"], c["formation_date"])]
    c["weight"] = np.where(c["formation_eligible"], 1.0 / c["n_eligible"].clip(lower=1), 0.0)
    c["weighted_return"] = np.where(c["formation_eligible"], c["weight"] * c["holding_return"], np.nan)
    weights = c[["subsector", "formation_date", "ric", "company", "formation_eligible", "eligibility_reason",
                 "n_eligible", "weight", "execution_start", "execution_end", "holding_return", "return_status",
                 "contains_trading_gap", "weighted_return"]].sort_values(["subsector", "formation_date", "ric"])
    rows = []
    for (s, t), g in c.groupby(["subsector", "formation_date"], sort=True):
        e = g[g["formation_eligible"]]
        bad = e[e["return_status"] != "complete"]
        rec = {"subsector": s, "formation_date": t, "n_companies": len(g), "n_eligible": len(e),
               "constituents": ";".join(sorted(e["ric"])),
               "n_incomplete_constituents": len(bad),
               "incomplete_constituents": ";".join(f"{x.ric}:{x.return_status}" for x in bad.itertuples()),
               "contains_trading_gap": bool(e["contains_trading_gap"].any()),
               "execution_start_min": e["execution_start"].min(), "execution_start_max": e["execution_start"].max(),
               "execution_end_max": e["execution_end"].max()}
        if len(e) < min_constituents:
            rec.update(subsector_return=np.nan, return_status="no_eligible_constituents")
        elif len(bad) and bad["return_status"].str.contains("beyond_data_end").all():
            rec.update(subsector_return=np.nan, return_status="window_beyond_data_end")
        elif len(bad):
            rec.update(subsector_return=np.nan, return_status="incomplete_constituent_return")
        else:
            rec.update(subsector_return=float((e["holding_return"] / len(e)).sum()), return_status="complete")
        rec["return_available_date"] = rec["execution_end_max"] if rec["return_status"] == "complete" else pd.NaT
        rows.append(rec)
    sr = pd.DataFrame(rows)
    sr["research_period"] = cfg.period_of(sr["formation_date"]).to_numpy()
    return sr.sort_values(["subsector", "formation_date"]).reset_index(drop=True), weights.reset_index(drop=True)


def benchmark_returns(sr: pd.DataFrame, subsectors: list[str] = cfg.SUBSECTORS) -> pd.DataFrame:
    """Equal-weighted five-subsector benchmark; every subsector required."""
    rows = []
    for t, g in sr.groupby("formation_date", sort=True):
        g = g.set_index("subsector")
        missing = [s for s in subsectors if s not in g.index or g.loc[s, "return_status"] != "complete"]
        rec = {"formation_date": t, "n_subsectors": len(subsectors), "n_complete_subsectors": len(subsectors) - len(missing),
               "incomplete_subsectors": ";".join(missing)}
        if missing:
            rec.update(benchmark_return=np.nan, return_status="incomplete_subsector_return", return_available_date=pd.NaT)
        else:
            rec.update(benchmark_return=float(g.loc[subsectors, "subsector_return"].mean()), return_status="complete",
                       return_available_date=g.loc[subsectors, "return_available_date"].max())
        rows.append(rec)
    b = pd.DataFrame(rows)
    b["research_period"] = cfg.period_of(b["formation_date"]).to_numpy()
    return b
