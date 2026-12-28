"""Coverage report: valid observations for every signal by company, subsector
and research period, at native frequency and (for quarterly signals) after
monthly alignment."""
from __future__ import annotations

import pandas as pd

from signal_engineering import schema

PERIOD_ORDER = ["initialization", "analysis", "testing", "unassigned", "all"]


def _summ(long: pd.DataFrame, frequency: str, date_col: str) -> pd.DataFrame:
    """long: ric, company, subsector, research_period, signal, value, <date_col>."""
    d = long.assign(valid=long["value"].notna())
    d = pd.concat([d, d.assign(research_period="all")], ignore_index=True)
    vd = d[date_col].where(d["valid"])
    d = d.assign(_vd=vd)
    out = []
    for level, keys in (("company", ["subsector", "ric", "company"]), ("subsector", ["subsector"]), ("universe", [])):
        k = keys + ["research_period", "signal"]
        s = d.groupby(k, dropna=False).agg(n_observations=("valid", "size"), n_valid=("valid", "sum"),
                                           first_valid_date=("_vd", "min"), last_valid_date=("_vd", "max"))
        nco = d[d["valid"]].groupby(k, dropna=False)["ric"].nunique().rename("n_companies_valid")
        s = s.join(nco).reset_index()
        s["n_companies_valid"] = s["n_companies_valid"].fillna(0).astype(int)
        s["level"] = level
        out.append(s)
    c = pd.concat(out, ignore_index=True)
    c["frequency"] = frequency
    c["n_missing"] = c["n_observations"] - c["n_valid"]
    c["pct_valid"] = (100.0 * c["n_valid"] / c["n_observations"]).round(2)
    return c


def coverage(quarterly: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    q = quarterly[["ric", "company", "subsector", "research_period", "signal", "value", "fiscal_period_end"]]
    parts = [_summ(q.rename(columns={"fiscal_period_end": "date"}), "quarterly", "date")]
    idc = ["ric", "company", "subsector", "research_period", "month_end"]
    mnames = schema.names("monthly")
    qnames = schema.names("quarterly")
    for names, freq in ((mnames, "monthly"), (qnames, "monthly_aligned")):
        long = monthly[idc + names].melt(id_vars=idc, value_vars=names, var_name="signal", value_name="value")
        parts.append(_summ(long.rename(columns={"month_end": "date"}), freq, "date"))
    c = pd.concat(parts, ignore_index=True)
    c["research_period"] = pd.Categorical(c["research_period"], PERIOD_ORDER, ordered=True)
    lvl = pd.Categorical(c["level"], ["universe", "subsector", "company"], ordered=True)
    c = c.assign(_l=lvl).sort_values(["frequency", "signal", "_l", "subsector", "ric", "research_period"],
                                     kind="mergesort", na_position="first").drop(columns="_l")
    c["research_period"] = c["research_period"].astype(str)
    cols = ["frequency", "signal", "level", "subsector", "ric", "company", "research_period", "n_observations",
            "n_valid", "n_missing", "pct_valid", "n_companies_valid", "first_valid_date", "last_valid_date"]
    return c[cols].reset_index(drop=True)


def schema_coverage(cov: pd.DataFrame) -> pd.DataFrame:
    """Per-signal totals at native frequency, merged into signal_schema.csv."""
    q = schema.names("quarterly")
    nat = cov[(cov["research_period"] == "all") &
              (((cov["frequency"] == "quarterly") & cov["signal"].isin(q)) |
               ((cov["frequency"] == "monthly") & ~cov["signal"].isin(q)))]
    tot = nat[nat["level"] == "universe"].set_index("signal")[["n_observations", "n_valid"]]
    comp = nat[nat["level"] == "company"]
    n_cos = comp[comp["n_valid"] > 0].groupby("signal")["ric"].nunique()
    none = comp[comp["n_valid"] == 0].groupby("signal")["ric"].agg(lambda r: ",".join(sorted(r)))
    out = tot.assign(n_companies_with_valid=n_cos, companies_without_valid=none).reset_index()
    out = out.rename(columns={"signal": "signal_name", "n_observations": "native_observations",
                              "n_valid": "native_valid_observations"})
    out["companies_without_valid"] = out["companies_without_valid"].fillna("")
    out["n_companies_with_valid"] = out["n_companies_with_valid"].fillna(0).astype(int)
    return out
