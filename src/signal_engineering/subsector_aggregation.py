"""Within-subsector aggregation of company z-scores (project-notes/aggregation-methodology.md).

For subsector s, retained company signal k and month-end t:

    z_equal(s,k,t)         = mean of z(i,k,t) over contributors C
    z_marketcap(s,k,t)     = sum over C_m of w(i,t) z(i,k,t),  w = MC(i,t) / sum over C_m of MC(j,t)
    z_equal_matched(s,k,t) = mean of z(i,k,t) over C_m

Eligible  = in the subsector, listed at t, and a valid raw value of k observable by t (SA-06).
C         = eligible companies with a valid z that is not stale (SA-05).
C_m       = C restricted to companies with a positive market cap known at t, at most 10 days old (SA-07).
Fewer than MIN_CONTRIBUTORS contributors -> the aggregate is missing and flagged; the
individual observations stay in the contributions file. Nothing is zero-filled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signal_engineering import subsector_config as cfg
from signal_engineering.common import FLAG_SEP, assign_period

METHODS = ("z_equal", "z_marketcap", "z_equal_matched")


def market_caps(panel: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time month-end market cap (USD) from the processed monthly company panel."""
    mc = panel[["ric", "month_end", "market_cap_usd", "market_date"]].copy()
    mc["month_end"] = pd.to_datetime(mc["month_end"])
    mc["market_date"] = pd.to_datetime(mc["market_date"])
    age = (mc["month_end"] - mc["market_date"]).dt.days
    ok = mc["market_cap_usd"].gt(0) & mc["market_date"].le(mc["month_end"]) & age.le(cfg.MCAP_MAX_AGE)
    mc["market_cap_age_days"] = age
    mc["market_cap_valid"] = ok
    return mc


def contributions(zp: pd.DataFrame, retained: dict[str, list[str]], companies: pd.DataFrame,
                  mc: pd.DataFrame) -> pd.DataFrame:
    """One row per (subsector, signal, month-end, company in the subsector) with its status and weights."""
    sub_of = dict(zip(companies["ric"], companies["subsector"]))
    rows = []
    for sub, sigs in retained.items():
        part = zp[zp["signal"].isin(sigs) & (zp["ric"].map(sub_of) == sub)].copy()
        part.insert(0, "agg_subsector", sub)
        rows.append(part)
    c = pd.concat(rows, ignore_index=True).sort_values(["agg_subsector", "signal", "ric", "month_end"])
    first_obs = (c.assign(_av=c["month_end"].where(c["raw_value"].notna()))
                 .groupby(["agg_subsector", "signal", "ric"])["_av"].transform("min"))
    listed = c["is_listed"].astype(bool) if cfg.REQUIRE_LISTED else True
    c["eligible"] = listed & first_obs.notna() & (c["month_end"] >= first_obs)
    c = c.merge(mc[["ric", "month_end", "market_cap_usd", "market_cap_age_days", "market_cap_valid"]],
                on=["ric", "month_end"], how="left")
    c["market_cap_valid"] = c["market_cap_valid"].fillna(False).astype(bool)
    c["contrib_equal"] = c["eligible"] & c["z"].notna() & ~c["stale"].astype(bool)
    c["contrib_mcap"] = c["contrib_equal"] & c["market_cap_valid"]
    st = np.select(
        [~c["is_listed"].astype(bool), ~c["eligible"], c["stale"].astype(bool) & c["z"].notna(),
         c["z"].isna(), ~c["market_cap_valid"]],
        ["not_listed", "not_yet_observable", "stale_excluded", "z_missing", "no_valid_market_cap"],
        default="contributing")
    c["status"] = st
    g = ["agg_subsector", "signal", "month_end"]
    n_e = c.groupby(g)["contrib_equal"].transform("sum")
    mcap = c["market_cap_usd"].where(c["contrib_mcap"])
    tot = mcap.groupby([c[k] for k in g]).transform("sum")
    n_m = c.groupby(g)["contrib_mcap"].transform("sum")
    c["w_equal"] = np.where(c["contrib_equal"] & (n_e >= cfg.MIN_CONTRIBUTORS), 1.0 / n_e.where(n_e > 0), np.nan)
    c["w_marketcap"] = np.where(c["contrib_mcap"] & (n_m >= cfg.MIN_CONTRIBUTORS), mcap / tot.where(tot > 0), np.nan)
    c["w_equal_matched"] = np.where(c["contrib_mcap"] & (n_m >= cfg.MIN_CONTRIBUTORS),
                                    1.0 / n_m.where(n_m > 0), np.nan)
    for m, w in (("z_equal", "w_equal"), ("z_marketcap", "w_marketcap"), ("z_equal_matched", "w_equal_matched")):
        c[f"contribution_{m}"] = c[w] * c["z"]
    return c.rename(columns={"agg_subsector": "subsector_agg"})


def _ids(s: pd.Series) -> str:
    return ";".join(sorted(s))


def aggregate(c: pd.DataFrame) -> pd.DataFrame:
    """Aggregates and diagnostics per (subsector, signal, month-end)."""
    g = ["subsector_agg", "signal", "month_end"]
    el = c[c["eligible"]]
    base = c.groupby(g).size().rename("n_companies_in_subsector").reset_index()
    stats = el.groupby(g).agg(n_eligible=("ric", "size"),
                              n_stale_excluded=("status", lambda s: int((s == "stale_excluded").sum()))).reset_index()
    ce = c[c["contrib_equal"]]
    eq = ce.groupby(g).agg(n_contrib_equal=("ric", "size"), contributors_equal=("ric", _ids),
                           mean_z=("z", "mean"), median_z=("z", "median"),
                           cs_std_z=("z", lambda s: s.std(ddof=1) if len(s) > 1 else np.nan)).reset_index()
    cm = c[c["contrib_mcap"]]
    mw = cm.assign(_w=cm["market_cap_usd"] / cm.groupby(g)["market_cap_usd"].transform("sum"))
    mk = mw.groupby(g).agg(n_contrib_marketcap=("ric", "size"), contributors_marketcap=("ric", _ids),
                           wz=("_w", lambda s: 0.0), mean_z_matched=("z", "mean"),
                           max_weight_marketcap=("_w", "max"), hhi_marketcap=("_w", lambda s: float((s ** 2).sum())))
    mk["wz"] = (mw["_w"] * mw["z"]).groupby([mw[k] for k in g]).sum()
    mk["max_weight_company"] = mw.loc[mw.groupby(g)["_w"].idxmax(), g + ["ric"]].set_index(g)["ric"]
    mk = mk.reset_index()
    out = base.merge(stats, on=g, how="left").merge(eq, on=g, how="left").merge(mk, on=g, how="left")
    for k in ("n_eligible", "n_stale_excluded", "n_contrib_equal", "n_contrib_marketcap"):
        out[k] = out[k].fillna(0).astype(int)
    ok_e = out["n_contrib_equal"] >= cfg.MIN_CONTRIBUTORS
    ok_m = out["n_contrib_marketcap"] >= cfg.MIN_CONTRIBUTORS
    out["z_equal"] = out["mean_z"].where(ok_e)
    out["z_marketcap"] = out["wz"].where(ok_m)
    out["z_equal_matched"] = out["mean_z_matched"].where(ok_m)
    out["coverage_pct_equal"] = 100 * out["n_contrib_equal"] / out["n_eligible"].where(out["n_eligible"] > 0)
    out["coverage_pct_marketcap"] = 100 * out["n_contrib_marketcap"] / out["n_eligible"].where(out["n_eligible"] > 0)
    out["hhi_equal"] = (1 / out["n_contrib_equal"].where(ok_e))
    for k in ("max_weight_marketcap", "hhi_marketcap", "max_weight_company"):
        out[k] = out[k].where(ok_m)
    out["effective_n_marketcap"] = 1 / out["hhi_marketcap"]
    flags = []
    for e, m, n, mw in zip(ok_e, ok_m, out["n_contrib_equal"], out["max_weight_marketcap"]):
        f = []
        if not e:
            f.append(f"insufficient_subsector_coverage_equal:{n}")
        if not m:
            f.append("insufficient_subsector_coverage_marketcap")
        if mw > 0.5:
            f.append("dominant_company_marketcap")
        flags.append(FLAG_SEP.join(f))
    out["flags"] = flags
    out["research_period"] = assign_period(out["month_end"])
    out = out.rename(columns={"subsector_agg": "subsector"})
    cols = ["subsector", "signal", "month_end", "research_period", "z_equal", "z_marketcap", "z_equal_matched",
            "n_companies_in_subsector", "n_eligible", "n_contrib_equal", "n_contrib_marketcap", "n_stale_excluded",
            "coverage_pct_equal", "coverage_pct_marketcap", "contributors_equal", "contributors_marketcap",
            "cs_std_z", "median_z", "max_weight_marketcap", "max_weight_company", "hhi_marketcap",
            "effective_n_marketcap", "hhi_equal", "flags"]
    return out[cols].sort_values(["subsector", "signal", "month_end"]).reset_index(drop=True)


def master_long(agg: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for m, n in (("z_equal", "n_contrib_equal"), ("z_marketcap", "n_contrib_marketcap"),
                 ("z_equal_matched", "n_contrib_marketcap")):
        p = agg[["subsector", "signal", "month_end", "research_period", m, n, "n_eligible", "flags"]].rename(
            columns={m: "value", n: "n_contributors"})
        p.insert(3, "method", m)
        parts.append(p)
    return pd.concat(parts, ignore_index=True).sort_values(["subsector", "signal", "method", "month_end"],
                                                           kind="mergesort").reset_index(drop=True)
