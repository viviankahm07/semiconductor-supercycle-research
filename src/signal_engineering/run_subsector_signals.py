"""Signal selection, company standardization, standardized subsector aggregation and
final monthly research panels.

    python3 src/signal_engineering/run_subsector_signals.py            # full run
    python3 src/signal_engineering/run_subsector_signals.py --dry-run  # compute and validate, write nothing

Requires the company-level, within-subsector and cross-subsector outputs. Writes
config/signal_selection.json and data/signals/{standardized,subsector_level,final}/
only; every input directory and the exploratory documents are hashed before and
after the run and must be unchanged.

The exploratory documents are private. When they hold no decisions, the committed
config/signal_selection.json is validated, used unchanged and not rewritten.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signal_engineering import signal_selection as sel_mod  # noqa: E402
from signal_engineering import standardization as stdz  # noqa: E402
from signal_engineering import subsector_aggregation as agg_mod  # noqa: E402
from signal_engineering import subsector_config as cfg  # noqa: E402
from signal_engineering.common import Issues, SignalError, assign_period, hash_tree, sha256, write_csv  # noqa: E402
from signal_engineering.cross_subsector.standardization import rolling_z  # noqa: E402

log = logging.getLogger("subsector_signals")


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def load() -> dict:
    for k, p in cfg.INPUTS.items():
        if not p.exists():
            raise SystemExit(f"missing input {k}: {p} (run the earlier pipeline stages first)")
    q = pd.read_csv(cfg.INPUTS["quarterly"], low_memory=False,
                    parse_dates=["fiscal_period_end", "available_date"])
    m = pd.read_csv(cfg.INPUTS["monthly"], low_memory=False, parse_dates=["month_end", "expectations_as_of_date"])
    m["is_listed"] = m["is_listed"].astype(str).str.lower().eq("true")
    return {"quarterly": q, "monthly": m, "schema": pd.read_csv(cfg.INPUTS["schema"]),
            "panel": pd.read_csv(cfg.INPUTS["panel"], low_memory=False),
            "companies": pd.read_csv(cfg.INPUTS["companies"], parse_dates=["first_price_date"]),
            "cross": pd.read_csv(cfg.INPUTS["cross_signals"], low_memory=False,
                                 parse_dates=["obs_date", "available_date"]),
            "registry": pd.read_csv(cfg.INPUTS["cross_registry"])}


# --------------------------------------------------------------------------- #
# Standardization
# --------------------------------------------------------------------------- #
def to_standardize(sel: dict, schema: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(quarterly, monthly) company signals retained in at least one subsector (SA-04)."""
    freq = schema.set_index("signal_name")["native_calculation_frequency"].astype(str)
    names = sorted({s for v in sel_mod.retained_company(sel).values() for s in v} - cfg.ALREADY_STANDARDIZED)
    return [s for s in names if freq[s].startswith("quarterly")], [s for s in names if freq[s] == "monthly"]


def standardize(data: dict, q_sigs: list[str], m_sigs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    q = data["quarterly"]
    qz = stdz.quarterly_z(q[q["signal"].isin(q_sigs)].copy())
    qz["research_period"] = assign_period(qz["available_date"])
    zp = pd.concat([stdz.align_quarterly(data["monthly"], qz, q_sigs),
                    stdz.monthly_panel(data["monthly"], m_sigs)], ignore_index=True)
    zp["research_period"] = assign_period(zp["month_end"])
    zp = zp.sort_values(["signal", "ric", "month_end"], kind="mergesort").reset_index(drop=True)
    return qz, zp


QZ_COLS = ["ric", "company", "subsector", "signal", "fiscal_year", "fiscal_quarter", "fiscal_period_end",
           "available_date", "research_period", "value", "z", "hist_mean", "hist_std", "hist_n",
           "hist_first_period", "hist_last_period", "z_available_date", "z_flags"]
ZP_COLS = ["ric", "company", "subsector", "month_end", "research_period", "is_listed", "signal", "native_frequency",
           "raw_value", "z", "hist_mean", "hist_std", "hist_n", "hist_first_period", "hist_last_period",
           "source_period_end", "available_date", "z_available_date", "info_age_days", "stale", "z_flags"]


def std_coverage(zp: pd.DataFrame) -> pd.DataFrame:
    g = zp.groupby(["signal", "native_frequency", "subsector", "ric", "research_period"])
    out = g.agg(n_months=("month_end", "size"), n_raw_valid=("raw_value", lambda s: int(s.notna().sum())),
                n_z_valid=("z", lambda s: int(s.notna().sum()))).reset_index()
    first = zp[zp["z"].notna()].groupby(["signal", "ric"])["month_end"].min().rename("first_valid_z_month")
    out = out.merge(first.reset_index(), on=["signal", "ric"], how="left")
    out["pct_z_of_raw"] = (100 * out["n_z_valid"] / out["n_raw_valid"].where(out["n_raw_valid"] > 0)).round(2)
    return out


# --------------------------------------------------------------------------- #
# Cross-subsector integration
# --------------------------------------------------------------------------- #
def cross_series(data: dict, sel: dict) -> pd.DataFrame:
    """Retained cross-subsector signals at their native calendar-quarter dates; retained raw variants
    also get a series-level z (SA-10). Long: target_subsector, obs_date, column, value, available_date."""
    xs = data["cross"]
    rows = []
    for e in sel_mod.retained_cross(sel):
        s = xs[xs["signal"] == e["signal"]].sort_values("obs_date")
        base = pd.DataFrame({"target_subsector": e["target_subsector"], "obs_date": s["obs_date"].to_numpy(),
                             "column": f"xs__{e['signal']}", "signal": e["signal"],
                             "value": s["value"].to_numpy(dtype=float),
                             "available_date": s["available_date"].to_numpy()})
        rows.append(base)
        if e["variant"] != "standardized":
            z = rolling_z(s[["obs_date", "value", "available_date"]].assign(is_repeat_observation=False),
                          lookback=cfg.XS_LOOKBACK, min_history=cfg.XS_MIN_OBS, ddof=cfg.DDOF,
                          window_basis="calendar")
            rows.append(pd.DataFrame({"target_subsector": e["target_subsector"], "obs_date": z["obs_date"],
                                      "column": f"xs__{e['signal']}__series_z", "signal": e["signal"],
                                      "value": z["z"].to_numpy(dtype=float),
                                      "available_date": z["z_available_date"]}))
    return pd.concat(rows, ignore_index=True)


def cross_monthly(cs: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """Month-end m takes the latest calendar quarter-end observation on or before m (SA-11)."""
    qe = pd.Series(months, index=months).apply(lambda d: d if d.is_quarter_end else d - pd.offsets.QuarterEnd(1))
    mm = pd.DataFrame({"month_end": months, "obs_date": qe.to_numpy()})
    out = mm.merge(cs, on="obs_date", how="inner")
    bad = out["value"].notna() & ~(out["available_date"] <= out["month_end"])
    if bad.any():
        raise RuntimeError(f"cross-subsector value available after its month-end: {int(bad.sum())} rows")
    return out


# --------------------------------------------------------------------------- #
# Final panels
# --------------------------------------------------------------------------- #
PANEL_METHOD = {"equal": ("z_equal", "z_ew"), "mcap": ("z_marketcap", "z_mcw")}


def panels(agg: pd.DataFrame, xm: pd.DataFrame, sel: dict, months: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    retained = sel_mod.retained_company(sel)
    grid = pd.MultiIndex.from_product([cfg.SUBSECTORS, months], names=["subsector", "month_end"])
    sigs = sorted({s for v in retained.values() for s in v} - cfg.ALREADY_STANDARDIZED)
    xcols = sorted(xm["column"].unique())
    xw = xm.pivot_table(index=["target_subsector", "month_end"], columns="column", values="value", aggfunc="first",
                        dropna=False)
    xw.index.names = ["subsector", "month_end"]
    out = {}
    for key, (m, suffix) in PANEL_METHOD.items():
        a = agg[agg.apply(lambda r: r["signal"] in retained[r["subsector"]], axis=1)]
        w = a.pivot_table(index=["subsector", "month_end"], columns="signal", values=m, aggfunc="first",
                          dropna=False).reindex(columns=sigs)
        w.columns = [f"ws__{s}__{suffix}" for s in w.columns]
        p = pd.DataFrame(index=grid).join(w).join(xw.reindex(columns=xcols))
        p = p.reset_index()
        p.insert(2, "research_period", assign_period(p["month_end"]).to_numpy())
        out[key] = p.sort_values(["subsector", "month_end"]).reset_index(drop=True)
    return out


def schema_rows(sel: dict, panel_cols: list[str], suffix: str, method: str) -> list[dict]:
    by = {}
    for e in sel["entries"]:
        by.setdefault((e["level"], e["signal"]), []).append(e)
    rows = [{"column": c, "level": "identifier"} for c in ("subsector", "month_end", "research_period")]
    for c in panel_cols:
        if c.startswith("ws__"):
            sig = c[4:].rsplit("__", 1)[0]
            es = [e for e in by[("company", sig)] if e["decision"] == "Retain"]
            e = es[0]
            rows.append({"column": c, "level": "within_subsector", "signal": sig, "family": e["family"],
                         "method": method, "applicable_subsectors": ";".join(x["target_subsector"] for x in es),
                         "native_frequency": e["native_frequency"], "original_units": e["units"],
                         "units": "z-score units (company history), aggregated",
                         "standardization": e["standardization"], "economic_interpretation":
                             e["economic_interpretation"], "direction": "original economic direction preserved "
                             "(higher z = higher raw signal relative to the company's own history)",
                         "availability": "month-end cutoff; company z available on its source availability date"})
        elif c.startswith("xs__"):
            sig = c[4:].removesuffix("__series_z")
            e = by[("cross_subsector", sig)][0]
            sz = c.endswith("__series_z")
            rows.append({"column": c, "level": "cross_subsector", "signal": sig, "family": e["family"],
                         "method": "series_z" if sz else e["variant"],
                         "applicable_subsectors": e["target_subsector"], "source_subsector": e["source_subsector"],
                         "target_subsector": e["target_subsector"], "native_frequency": e["native_frequency"],
                         "original_units": e["units"], "units": "z-score units (series history)" if sz else e["units"],
                         "standardization": e["standardization"], "economic_interpretation":
                             e["economic_interpretation"], "formula": e.get("formula"),
                         "direction": "original direction preserved (first term minus second term)",
                         "availability": f"{e['availability']}; monthly: {cfg.DECISIONS['SA-11']}"})
    return rows


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate(data, sel, qz, zp, c, agg, xm, pans, issues: Issues) -> None:
    for x in sel["conflicts"]:
        issues.add("warning", "decision_conflict", f"{x['document']}: {x['issue']}; used {x['used']}",
                   signal=x["signal"])
    q_sigs = set(data["quarterly"]["signal"]); m_cols = set(data["monthly"].columns)
    for sub, sigs in sel_mod.retained_company(sel).items():
        for s in sigs:
            if s not in q_sigs and s not in m_cols:
                issues.add("critical", "retained_signal_missing", f"{sub}: not in company-level datasets", signal=s)
    xs_names = set(data["cross"]["signal"])
    for e in sel_mod.retained_cross(sel):
        if e["signal"] not in xs_names:
            issues.add("critical", "retained_signal_missing", "not in cross_subsector_signals.csv", signal=e["signal"])
    w = pd.read_csv(cfg.WITHIN_DIR / "quarterly_signals.csv", usecols=["subsector", "signal", "value",
                                                                       "research_period"])
    have = set(zip(w.loc[w["value"].notna() & (w["research_period"] == "analysis"), "subsector"],
                   w.loc[w["value"].notna() & (w["research_period"] == "analysis"), "signal"]))
    for d in sel["dependencies"]:
        agg_sub, agg_sig = d["within_subsector_aggregate"].split(".")
        if (agg_sub, agg_sig) not in have:
            issues.add("critical", "dependency_missing", f"{d['within_subsector_aggregate']} has no analysis-period "
                       "values in data/signals/within_subsector", signal=d["signal"])
        if d["standalone_decision"] != "Retain":
            issues.add("info", "dependency_not_retained_standalone",
                       f"{d['subsector']}.{d['signal']} ({d['standalone_decision']}) kept: required by "
                       + ", ".join(d["required_by"]), signal=d["signal"])
    # point in time
    bad = zp["z"].notna() & ~(zp["z_available_date"] <= zp["month_end"])
    if bad.any():
        issues.add("critical", "z_after_month_end", "company z used before it was available", n=int(bad.sum()))
    bad = qz["z"].notna() & (qz["hist_last_period"] >= qz["fiscal_period_end"])
    if bad.any():
        issues.add("critical", "current_in_history", "history contains the current or a later period", n=int(bad.sum()))
    fp = data["companies"].set_index("ric")["first_price_date"]
    pre = c["contrib_equal"] & (c["month_end"] < c["ric"].map(fp))
    if pre.any():
        issues.add("critical", "pre_ipo_contributor", "company contributes before listing", n=int(pre.sum()))
    ok = agg["z_marketcap"].notna()
    sums = c[c["w_marketcap"].notna()].groupby(["subsector_agg", "signal", "month_end"])["w_marketcap"].sum()
    if not np.allclose(sums.to_numpy(), 1.0):
        issues.add("critical", "weights_not_normalized", "market-cap weights do not sum to one")
    if (agg.loc[ok, "contributors_marketcap"].isna()).any():
        issues.add("critical", "matched_contributors", "market-cap aggregate without contributor list")
    low = agg["n_contrib_equal"].lt(cfg.MIN_CONTRIBUTORS) & agg["z_equal"].notna()
    if low.any():
        issues.add("critical", "coverage_rule", "aggregate below minimum contributors", n=int(low.sum()))
    for k, p in pans.items():
        if p.duplicated(["subsector", "month_end"]).any():
            issues.add("critical", "duplicate_keys", f"{k} panel has duplicate subsector-month keys")
        if (p["research_period"] != assign_period(p["month_end"])).any():
            issues.add("critical", "research_period", f"{k} panel period labels wrong")
        retained = sel_mod.retained_company(sel)
        for col in [x for x in p.columns if x.startswith("ws__")]:
            sig = col[4:].rsplit("__", 1)[0]
            na = ~p["subsector"].isin([s for s, v in retained.items() if sig in v])
            if p.loc[na, col].notna().any():
                issues.add("critical", "non_applicable_value", f"{col} has values in subsectors that deprioritized it")
        xcols = [x for x in p.columns if x.startswith("xs__")]
        tgt = {f"xs__{e['signal']}": e["target_subsector"] for e in sel_mod.retained_cross(sel)}
        for col in xcols:
            t = tgt[col.removesuffix("__series_z")]
            if p.loc[p["subsector"] != t, col].notna().any():
                issues.add("critical", "cross_target", f"{col} has values outside its target subsector {t}")
    a = agg[agg["research_period"] == "analysis"]
    dom = a[a["max_weight_marketcap"] > 0.5]
    if len(dom):
        top = dom.groupby(["subsector", "max_weight_company"]).size().sort_values(ascending=False).head(8)
        issues.add("warning", "marketcap_concentration", "analysis-period aggregates with one company above 50% "
                   "weight: " + "; ".join(f"{s}/{r} {n}" for (s, r), n in top.items()), n=len(dom))
    diff = a[a["n_contrib_equal"] != a["n_contrib_marketcap"]]
    if len(diff):
        issues.add("info", "contributor_difference", "analysis-period aggregates where market-cap weighting has "
                   "fewer contributors than equal weighting (no valid market cap)", n=len(diff))
    ext = int(zp["z_flags"].astype(str).str.contains("extreme_z").sum())
    nz = int(zp["z_flags"].astype(str).str.contains("near_zero_historical_std").sum())
    issues.add("info", "extreme_z", f"company-month z-scores with |z| > {cfg.EXTREME_Z} (kept, flagged)", n=ext)
    if nz:
        issues.add("warning", "near_zero_std", "company-month z set missing for near-zero historical s.d.", n=nz)
    for k, v in cfg.DECISIONS.items():
        issues.add("info", "implementation_choice", f"{k}: {v}")


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def compute(data: dict) -> dict:
    sel, sel_source = sel_mod.resolve(data["schema"], data["registry"])
    log.info("signal selection source: %s", sel_source)
    q_sigs, m_sigs = to_standardize(sel, data["schema"])
    log.info("standardizing %d quarterly and %d monthly signals", len(q_sigs), len(m_sigs))
    qz, zp = standardize(data, q_sigs, m_sigs)
    mc = agg_mod.market_caps(data["panel"])
    c = agg_mod.contributions(zp, sel_mod.retained_company(sel), data["companies"], mc)
    agg = agg_mod.aggregate(c)
    months = pd.DatetimeIndex(sorted(data["monthly"]["month_end"].unique()))
    xm = cross_monthly(cross_series(data, sel), months)
    pans = panels(agg, xm, sel, months)
    return {"sel": sel, "sel_source": sel_source, "qz": qz, "zp": zp, "c": c, "agg": agg, "xm": xm, "pans": pans}


def run(dry_run: bool = False) -> int:
    protected = [p for p in cfg.PROTECTED if p.exists()]
    def snap():
        h = {}
        for p in protected:
            h.update(hash_tree(p) if p.is_dir() else {str(p): sha256(p)})
        return h
    before = snap()
    data = load()
    r = compute(data)
    issues = Issues()
    issues.add("info", "signal_selection_source", r["sel_source"])
    validate(data, r["sel"], r["qz"], r["zp"], r["c"], r["agg"], r["xm"], r["pans"], issues)
    after = snap()
    if before != after:
        issues.add("critical", "protected_changed", "protected inputs changed during the run")
    w = lambda df, k: write_csv(df, cfg.OUTPUTS[k], dry_run, write_root=cfg.WRITE_ROOT)  # noqa: E731
    w(r["qz"][QZ_COLS].sort_values(["signal", "ric", "fiscal_year", "fiscal_quarter"]), "std_quarterly")
    w(r["zp"][ZP_COLS], "std_monthly")
    w(std_coverage(r["zp"]), "std_coverage")
    w(r["c"].rename(columns={"subsector_agg": "aggregation_subsector"})[
        ["aggregation_subsector", "signal", "month_end", "ric", "research_period", "status", "eligible",
         "raw_value", "z", "z_flags", "stale", "market_cap_usd", "market_cap_age_days", "w_equal", "w_marketcap",
         "w_equal_matched", "contribution_z_equal", "contribution_z_marketcap", "contribution_z_equal_matched"]]
      .sort_values(["aggregation_subsector", "signal", "month_end", "ric"]), "contributions")
    w(r["agg"], "diagnostics")
    w(agg_mod.master_long(r["agg"]), "master")
    cov = (r["agg"].groupby(["subsector", "signal", "research_period"])
           .agg(n_months=("month_end", "size"), n_valid_equal=("z_equal", lambda s: int(s.notna().sum())),
                n_valid_marketcap=("z_marketcap", lambda s: int(s.notna().sum())),
                first_valid_equal=("month_end", lambda s: s[r["agg"].loc[s.index, "z_equal"].notna()].min()),
                mean_n_contrib_equal=("n_contrib_equal", "mean"),
                mean_n_contrib_marketcap=("n_contrib_marketcap", "mean"),
                mean_max_weight_marketcap=("max_weight_marketcap", "mean")).round(3).reset_index())
    w(cov, "sub_coverage")
    sch_e = schema_rows(r["sel"], list(r["pans"]["equal"].columns[3:]), "z_ew", "z_equal")
    sch_m = schema_rows(r["sel"], list(r["pans"]["mcap"].columns[3:]), "z_mcw", "z_marketcap")
    w(pd.DataFrame(sch_e + [x for x in sch_m if x["column"].startswith("ws__")]).drop_duplicates("column"),
      "final_schema")
    desc = cfg.P["aggregation"]["methods"]
    sch = data["schema"].set_index("signal_name")
    w(pd.DataFrame([{"signal": s, "method": m, "method_description": desc[m],
                     "native_frequency": sch.loc[s, "native_calculation_frequency"],
                     "original_units": sch.loc[s, "units"], "units": "z-score units (company history), aggregated",
                     "subsectors": ";".join(k for k, v in sel_mod.retained_company(r["sel"]).items() if s in v),
                     "min_contributors": cfg.MIN_CONTRIBUTORS}
                    for s in sorted(r["agg"]["signal"].unique()) for m in agg_mod.METHODS]), "sub_schema")
    w(r["pans"]["equal"], "panel_equal")
    w(r["pans"]["mcap"], "panel_mcap")
    iss = issues.frame()
    w(iss, "final_validation")
    w(iss[iss["check"].isin(["z_after_month_end", "current_in_history", "near_zero_std", "extreme_z"])],
      "std_validation")
    if not dry_run:
        if r["sel_source"] == sel_mod.FROM_DOCUMENTS:      # the committed selection is never rewritten
            cfg.SELECTION_FILE.parent.mkdir(exist_ok=True)
            cfg.SELECTION_FILE.write_text(json.dumps(r["sel"], indent=2, default=str) + "\n", encoding="utf-8")
        cfg.OUTPUTS["selection_summary"].write_text(sel_mod.summary_markdown(r["sel"]), encoding="utf-8")
    n_c = len(issues.criticals())
    log.info("issues: %d critical, %d warning, %d info", n_c, (iss["severity"] == "warning").sum(),
             (iss["severity"] == "info").sum())
    return 1 if n_c else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(message)s")
    try:
        return run(a.dry_run)
    except SignalError as e:
        log.error("FAILED: %s", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
