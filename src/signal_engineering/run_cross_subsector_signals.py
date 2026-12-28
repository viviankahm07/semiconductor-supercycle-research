"""Single entry point: cross-subsector signals, Sections 3.1-3.4.

    python3 src/signal_engineering/run_cross_subsector_signals.py            # compute, validate, write
    python3 src/signal_engineering/run_cross_subsector_signals.py --dry-run  # compute and validate, write nothing

Specification: project-notes/signal-engineering.md, Section 3.
Inputs (read-only): data/signals/company_level/quarterly_signals.csv (native
fiscal-period growth rates), data/processed/panels/quarterly_fundamentals_panel.csv
(standalone USD CAPEX for combined manufacturing CAPEX),
data/processed/metadata/companies.csv (company -> subsector).
Outputs: data/signals/cross_subsector/*.csv

Pipeline: calendar-quarter timeline -> company as-of snapshots (temporal
alignment) -> PROVISIONAL within-subsector aggregation (swappable) + combined
manufacturing CAPEX (monetary sum) -> rolling standardization -> 3.1, 3.2, 3.3
spreads -> dependency registry -> validation -> coverage -> write.

Raw data, processed data and company-level signal outputs are hashed before
and after the run; any change fails the run. Nothing is written when a critical
validation issue exists. No lead-lag analysis, selection or evaluation.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402

from signal_engineering import config as base  # noqa: E402
from signal_engineering.common import Issues, SignalError, hash_tree, load_inputs, log, write_csv  # noqa: E402
from signal_engineering.cross_subsector import (capacity_investment, config, demand_transmission,  # noqa: E402
                                                dependencies, imbalances, manufacturing_capex, standardization,
                                                timeline, validation)
from signal_engineering.cross_subsector.aggregation import ProvisionalEqualWeightAggregator, aggregate_all  # noqa: E402
from signal_engineering.cross_subsector.interface import SeriesPanel  # noqa: E402

FAMILIES = [demand_transmission, imbalances, capacity_investment]


def all_relationships():
    return [r for m in FAMILIES for r in m.RELATIONSHIPS]


def needed_series(relationships) -> list[tuple[str, str, str]]:
    need: list[tuple[str, str, str]] = []
    for r in relationships:
        for leg in (r.first, r.second):
            if leg.subsector == config.COMBINED:
                continue
            forms = ["g"] + (["a"] if "acceleration" in r.transforms else [])
            for f in forms:
                if (leg.subsector, leg.metric, f) not in need:
                    need.append((leg.subsector, leg.metric, f))
    return need


def load(issues: Issues) -> dict:
    data = load_inputs({"quarterly": config.INPUTS["fundamentals"], "companies": config.INPUTS["companies"]})
    q = pd.read_csv(config.INPUTS["company_quarterly"], low_memory=False,
                    parse_dates=["fiscal_period_end", "available_date"])
    log.info("  loaded company signals %d rows", len(q))
    comp = data["companies"]
    known = set(config.SUBSECTORS)
    if set(comp["subsector"]) != known:
        raise SignalError(f"companies.csv subsectors {sorted(set(comp['subsector']))} != expected {sorted(known)}")
    if not set(q["ric"]) <= set(comp["ric"]):
        raise SignalError("company signals contain companies absent from companies.csv")
    mism = q[["ric", "subsector"]].drop_duplicates().merge(comp[["ric", "subsector"]], on="ric", suffixes=("", "_meta"))
    if (mism["subsector"] != mism["subsector_meta"]).any():
        raise SignalError("company-level subsector labels differ from companies.csv")
    return {"fund": data["quarterly"], "companies": comp, "qsig": q}


def compute(data: dict, issues: Issues, aggregator=None) -> dict:
    aggregator = aggregator or ProvisionalEqualWeightAggregator()
    rels = all_relationships()
    snapshot = data["fund"]["is_available_date"].max()
    tl = timeline.calendar_timeline(snapshot)
    log.info("Timeline: %d calendar quarter ends %s .. %s (data snapshot %s)", len(tl), tl[0].date(), tl[-1].date(),
             snapshot.date())
    issues.add("info", "timeline", f"calendar quarter ends {tl[0].date()}..{tl[-1].date()}; data snapshot "
               f"{snapshot.date()} (CS-U06)", n=len(tl))

    need = needed_series(rels)
    signals_needed = sorted({config.METRICS[m][f] for _, m, f in need})
    log.info("Temporal alignment: %d company-level signals as of each observation date", len(signals_needed))
    snaps = timeline.signal_snapshots(data["qsig"], signals_needed, tl, data["companies"])

    log.info("Within-subsector aggregation: %s (%d series)", aggregator.method, len(need))
    series = aggregate_all(aggregator, snaps, data["companies"], need)
    log.info("Combined manufacturing CAPEX (monetary sum, matched sample)")
    mfg_series, mfg_detail, mfg_snaps = manufacturing_capex.combined_capex(data["fund"], data["companies"], tl, issues)
    series = pd.concat([series, mfg_series], ignore_index=True)
    log.info("Standardization: L=%d, min history=%d", config.LOOKBACK_L, config.MIN_HISTORY)
    series = standardization.standardize_all(series)
    series["research_period"] = timeline_period(series["obs_date"])

    panel = SeriesPanel(series, tl)
    parts = [m.compute(panel) for m in FAMILIES]
    sig = pd.concat(parts, ignore_index=True)
    log.info("Cross-subsector signals: %d signals x %d observation dates", sig["signal"].nunique(), len(tl))

    reg = dependencies.registry(rels, sig)
    constituents = pd.concat([
        snaps.assign(component="subsector_aggregation"),
        mfg_snaps.assign(component="combined_manufacturing_capex"),
    ], ignore_index=True, sort=False)
    mfg_detail["research_period"] = timeline_period(mfg_detail["obs_date"])
    return {"series": series, "signals": sig, "registry": reg, "constituents": constituents,
            "mfg_detail": mfg_detail, "timeline": tl, "relationships": rels}


def timeline_period(d: pd.Series) -> pd.Series:
    from signal_engineering.common import assign_period
    return assign_period(d)


def coverage(res: dict) -> pd.DataFrame:
    rows = []
    for (name, period), g in res["signals"].groupby(["signal", "research_period"], sort=False):
        v = g[g["value"].notna()]
        rows.append({"level": "signal", "name": name, "research_period": period, "n_obs": len(g), "n_valid": len(v),
                     "first_valid": v["obs_date"].min(), "last_valid": v["obs_date"].max(),
                     "mean_constituents": None, "n_insufficient_coverage": None, "n_constituent_set_changed": None})
    for (sub, metric, form, period), g in res["series"].groupby(["subsector", "metric", "form", "research_period"],
                                                               sort=False):
        v = g[g["value"].notna()]
        rows.append({"level": "subsector_input", "name": f"{sub}.{metric}[{form}]", "research_period": period,
                     "n_obs": len(g), "n_valid": len(v), "first_valid": v["obs_date"].min(),
                     "last_valid": v["obs_date"].max(), "mean_constituents": g["n_constituents"].mean(),
                     "n_insufficient_coverage": int((~g["coverage_sufficient"].astype(bool)).sum()),
                     "n_constituent_set_changed": int(g["constituent_set_changed"].astype(bool).sum())})
    return pd.DataFrame(rows)


def wide(signals: pd.DataFrame) -> pd.DataFrame:
    w = signals.pivot(index="obs_date", columns="signal", values="value")
    av = signals.pivot(index="obs_date", columns="signal", values="available_date").max(axis=1)
    out = w.reset_index()
    out.insert(1, "research_period", timeline_period(out["obs_date"]))
    out.insert(2, "latest_input_available_date", av.to_numpy())
    return out


def run(args) -> int:
    t0 = time.time()
    log.info("Cross-subsector signal engineering | mode: %s", "DRY RUN" if args.dry_run else "write")
    before = {}
    for d in config.PROTECTED:
        before.update(hash_tree(d))
    issues = Issues()
    for k, (param, val, why) in config.UNRESOLVED.items():
        issues.add("warning", "unresolved_parameter", f"{k} {param} = {val}: {why}")
    issues.add("warning", "provisional_aggregation", f"{config.AGGREGATION_METHOD}: {config.AGGREGATION_DESCRIPTION}. "
               "Section 2 (within-subsector aggregation) is not finalized; replace the aggregator without changing "
               "Section 3 formulas.")
    data = load(issues)
    res = compute(data, issues)

    log.info("Validation")
    validation.run_checks(res["series"], res["signals"], res["relationships"], res["registry"], res["mfg_detail"],
                          data["companies"], base.SPEC_DOC.read_text(encoding="utf-8"), issues)
    validation.stale_impact(res["series"], issues)
    cov = coverage(res)
    after = {}
    for d in config.PROTECTED:
        after.update(hash_tree(d))
    if before != after:
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        issues.add("critical", "input_integrity", f"protected files changed during the run: {changed[:10]}")
    else:
        issues.add("info", "input_integrity", f"{len(before)} raw, processed and company-level signal files unchanged",
                   n=len(before))
    iss = issues.frame()
    if issues.criticals():
        for c in issues.criticals():
            log.error("CRITICAL %s: %s", c["check"], c["message"])
        log.error("Critical validation failures: nothing written.")
        return 1

    log.info("Writing outputs to %s", config.OUT_DIR.relative_to(config.ROOT))
    out = config.OUTPUTS
    cons_cols = ["component", "obs_date", "subsector", "ric", "signal", "status", "value", "fiscal_period_end",
                 "fiscal_year", "fiscal_quarter", "available_date", "info_age_days", "period_age_days", "stale",
                 "repeated_snapshot", "company_signal_flags", "capex_t0", "capex_t1", "capex_t4", "capex_t5"]
    cons = res["constituents"].reindex(columns=cons_cols)
    for df, key in ((res["signals"], "signals"), (wide(res["signals"]), "panel"), (res["series"], "subsector_inputs"),
                    (cons, "constituents"), (res["mfg_detail"], "manufacturing_capex"),
                    (res["registry"], "dependencies"), (cov, "coverage"), (iss, "validation")):
        write_csv(df, out[key], args.dry_run, write_root=config.WRITE_ROOT)
    log.info("Done in %.1fs | issues: %s", time.time() - t0, iss["severity"].value_counts().to_dict())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="compute and validate everything, write nothing")
    p.add_argument("-v", "--verbose", action="store_true", help="also log info-level issues")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    try:
        return run(args)
    except SignalError as e:
        log.error("FAILED: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
