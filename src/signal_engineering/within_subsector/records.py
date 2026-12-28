"""Company x fiscal-period component records for quarterly aggregation.

Reuses the company-level native quarterly base (``quarterly_base.build_qframe``):
fiscal-identifier lags (never row shifts), standalone USD CAPEX with the
preprocessing negative-period flag excluded, CAPEX availability that includes
the prior-YTD period, ``days_in_period`` and the point-in-time eligibility of
every period. Nothing is recomputed from raw data.

For each period f of company i the record holds component values at fiscal
lags k (``revenue_t4`` = revenue of f-4) and their availability dates
(``revenue_t4__av``). A component is missing when the lag period is absent,
the value is missing or negative, CAPEX does not cover three months
(semiannual filers), or, for turnover/DIO, the reporting duration is outside
QUARTER_DAYS_RANGE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering.common import Issues, combine_availability
from signal_engineering.quarterly_base import build_qframe
from signal_engineering.within_subsector import config
from signal_engineering.within_subsector.catalog import VARIABLES

LAGS = {"revenue": (0, 1, 4, 5), "cogs": (0, 1, 4, 5), "inventory": (0, 1, 2, 4, 5, 6), "capex": (0, 1, 4, 5),
        "ppe": (0, 1, 4, 5)}
AV = {"revenue": "is_av", "cogs": "is_av", "inventory": "bs_av", "capex": "capex_av", "ppe": "bs_av"}


def build_records(fund: pd.DataFrame, issues: Issues) -> pd.DataFrame:
    qf = build_qframe(fund, Issues())          # company-level base; its info issues were logged at company level
    df = qf.df
    base = df[["ric", "subsector", "fiscal_period_end", "fiscal_year", "fiscal_quarter"]].copy()
    rec: dict[str, pd.Series] = {}
    av_cols: dict[str, pd.Series] = {}
    ex_cols: dict[str, pd.Series] = {}
    n_neg = 0
    for var, col in VARIABLES.items():
        for k in LAGS[var]:
            v = qf.lag(col, k)
            if var == "capex":
                v = v.where(qf.lag("capex_period_months", k) == 3)
            neg = v < 0
            n_neg += int(neg.sum()) if k == 0 else 0
            rec[f"{var}_t{k}"] = v.mask(neg)
            ex_cols[f"{var}_t{k}"] = qf.exists(k)
            av_cols[f"{var}_t{k}"] = qf.lag(AV[var], k).where(qf.exists(k))
    days_ok = {}
    lo, hi = config.QUARTER_DAYS_RANGE
    for k in (0, 1, 4, 5):
        d = qf.lag("days_in_period", k)
        days_ok[k] = d.between(lo, hi)
        rec[f"days_t{k}"] = d
        rec[f"gp_t{k}"] = rec[f"revenue_t{k}"] - rec[f"cogs_t{k}"]
        av_cols[f"gp_t{k}"] = _latest(av_cols[f"revenue_t{k}"], av_cols[f"cogs_t{k}"])
        ex_cols[f"gp_t{k}"] = ex_cols[f"revenue_t{k}"]
        rec[f"avginv_t{k}"] = (rec[f"inventory_t{k}"] + rec[f"inventory_t{k + 1}"]) / 2.0
        av_cols[f"avginv_t{k}"] = _latest(av_cols[f"inventory_t{k}"], av_cols[f"inventory_t{k + 1}"])
        ex_cols[f"avginv_t{k}"] = ex_cols[f"inventory_t{k}"] & ex_cols[f"inventory_t{k + 1}"]
        rec[f"cogsday_t{k}"] = (rec[f"cogs_t{k}"] / d).where(days_ok[k])
        av_cols[f"cogsday_t{k}"] = av_cols[f"cogs_t{k}"]
        ex_cols[f"cogsday_t{k}"] = ex_cols[f"cogs_t{k}"]
    rec["ric"] = base["ric"]
    out_of_range = rec["days_t0"].notna() & ~days_ok[0]
    if out_of_range.any():
        issues.add("info", "reporting_duration_outside_range",
                   f"fiscal periods outside {config.QUARTER_DAYS_RANGE} days excluded from turnover/DIO (WS-A02)",
                   signal="inventory_turnover,dio_*", ric=",".join(sorted(rec.loc[out_of_range, "ric"].unique())),
                   n=int(out_of_range.sum()))
    if n_neg:
        issues.add("info", "negative_component_excluded", f"{n_neg} negative monetary component values excluded "
                   "(never zero-filled)", n=n_neg)
    for k, v in av_cols.items():
        rec[f"{k}__av"] = v
        rec[f"{k}__exists"] = ex_cols[k]
    rec["first_available"] = df["is_av"].groupby(df["ric"]).transform("min")
    rec["capex_semiannual"] = df["capex_semiannual"].astype(bool)
    rec.pop("ric")
    return pd.concat([base, pd.DataFrame(rec, index=base.index)], axis=1)


def _latest(a: pd.Series, b: pd.Series) -> pd.Series:
    out = a.where(a >= b, b)
    return out.where(a.notna() & b.notna())


def spec_availability(rec: pd.DataFrame, components: list[str]) -> pd.Series:
    """Latest availability of every component whose lag period exists. A period
    with an unknown (non point-in-time) component availability never becomes
    available, exactly as in the company-level alignment."""
    return combine_availability(*[(rec[f"{comp}__av"], rec[f"{comp}__exists"]) for comp in components])


def observable_entry(rec: pd.DataFrame) -> pd.Series:
    """ric -> date the company entered the observable universe (first fundamentals availability)."""
    return rec.groupby("ric")["first_available"].min()


def structurally_unavailable(rec: pd.DataFrame) -> dict[str, set[str]]:
    """Variables a company never reports in comparable form (WS-A03): semiannual CAPEX, no inventory."""
    out: dict[str, set[str]] = {}
    g = rec.groupby("ric")
    semi = g["capex_semiannual"].all()
    no_inv = g["inventory_t0"].apply(lambda s: s.notna().sum() == 0)
    for ric in rec["ric"].unique():
        s = set()
        if semi.get(ric, False):
            s.add("capex")
        if no_inv.get(ric, False):
            s |= {"inventory", "avginv"}
        out[ric] = s
    return out


def comp_var(comp: str) -> str:
    return comp.rsplit("_t", 1)[0]


__all__ = ["build_records", "spec_availability", "observable_entry", "structurally_unavailable", "comp_var", "np"]
