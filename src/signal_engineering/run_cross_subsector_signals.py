"""Single entry point: cross-subsector signals, Sections 3.1-3.4.

    python3 src/signal_engineering/run_cross_subsector_signals.py            # compute, validate, write
    python3 src/signal_engineering/run_cross_subsector_signals.py --dry-run  # compute and validate, write nothing

Specification: project-notes/supply-demand-signal-engineering.md, Section 3 (Section 4.1 standardization).
Inputs (read-only): data/signals/within_subsector/quarterly_signals.csv (Section 2
aggregates, incl. combined manufacturing CAPEX; run run_within_subsector_signals.py
first), data/processed/panels/quarterly_fundamentals_panel.csv (data snapshot date),
data/processed/metadata/companies.csv (company -> subsector).
Outputs: data/signals/cross_subsector/*.csv

Pipeline: calendar-quarter timeline -> finalized Section 2 subsector inputs
(interface contract) -> rolling standardization (4.1 calendar window) -> 3.1,
3.2, 3.3 spreads -> dependency registry -> validation -> coverage -> write.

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

from signal_engineering.common import Issues, SignalError, hash_tree, load_inputs, log, write_csv  # noqa: E402
from signal_engineering.cross_subsector import (capacity_investment, config, demand_transmission,  # noqa: E402
                                                dependencies, finalized_inputs, imbalances, standardization,
                                                timeline, validation)
from signal_engineering.cross_subsector.interface import SeriesPanel  # noqa: E402

SPEC_DOC = config.ROOT / "project-notes" / "supply-demand-signal-engineering.md"
FAMILIES = [demand_transmission, imbalances, capacity_investment]


def all_relationships():
    return [r for m in FAMILIES for r in m.RELATIONSHIPS]


def needed_series(relationships) -> list[tuple[str, str, str]]:
    need: list[tuple[str, str, str]] = []
    for r in relationships:
        for leg in (r.first, r.second):
            forms = ["g"] + (["a"] if "acceleration" in r.transforms else [])
            for f in forms:
                if (leg.subsector, leg.metric, f) not in need:
                    need.append((leg.subsector, leg.metric, f))
    return need


def load(issues: Issues) -> dict:
    data = load_inputs({"quarterly": config.INPUTS["fundamentals"], "companies": config.INPUTS["companies"]})
    path = config.INPUTS["within_quarterly"]
    if not path.exists():
        raise SignalError(f"{path.relative_to(config.ROOT)} missing: run run_within_subsector_signals.py first")
    ws = pd.read_csv(path, low_memory=False, parse_dates=["obs_date", "available_date"])
    log.info("  loaded within-subsector aggregates %d rows", len(ws))
    comp = data["companies"]
    known = set(config.SUBSECTORS)
    if set(comp["subsector"]) != known:
        raise SignalError(f"companies.csv subsectors {sorted(set(comp['subsector']))} != expected {sorted(known)}")
    if not set(ws["subsector"]) <= known | {config.COMBINED}:
        raise SignalError("within-subsector aggregates contain an unknown subsector")
    return {"fund": data["quarterly"], "companies": comp, "within": ws}


def compute(data: dict, issues: Issues, series: pd.DataFrame | None = None) -> dict:
    """``series``: any subsector input frame satisfying interface.SERIES_COLUMNS; default = the Section 2
    within-subsector aggregates. The Section 3 formulas do not depend on how it was built."""
    rels = all_relationships()
    snapshot = data["fund"]["is_available_date"].max()
    tl = timeline.calendar_timeline(snapshot)
    log.info("Timeline: %d calendar quarter ends %s .. %s (data snapshot %s)", len(tl), tl[0].date(), tl[-1].date(),
             snapshot.date())
    issues.add("info", "timeline", f"calendar quarter ends {tl[0].date()}..{tl[-1].date()}; data snapshot "
               f"{snapshot.date()} (CS-U06)", n=len(tl))

    need = needed_series(rels)
    if series is None:
        log.info("Subsector inputs: Section 2 within-subsector aggregates (%d series)", len(need))
        series = finalized_inputs.load_series(data["within"], need, tl)
    log.info("Standardization: L=%d calendar quarters, min history=%d", config.LOOKBACK_L, config.MIN_HISTORY)
    series = standardization.standardize_all(series)
    series["research_period"] = timeline_period(series["obs_date"])

    panel = SeriesPanel(series, tl)
    parts = [m.compute(panel) for m in FAMILIES]
    sig = pd.concat(parts, ignore_index=True)
    log.info("Cross-subsector signals: %d signals x %d observation dates", sig["signal"].nunique(), len(tl))

    reg = dependencies.registry(rels, sig)
    return {"series": series, "signals": sig, "registry": reg, "timeline": tl, "relationships": rels}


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
    issues.add("info", "aggregation_method", f"{config.AGGREGATION_METHOD}: {config.AGGREGATION_DESCRIPTION}")
    data = load(issues)
    res = compute(data, issues)

    log.info("Validation")
    validation.run_checks(res["series"], res["signals"], res["relationships"], res["registry"], data["within"],
                          data["companies"], SPEC_DOC.read_text(encoding="utf-8"), issues)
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
    for df, key in ((res["signals"], "signals"), (wide(res["signals"]), "panel"), (res["series"], "subsector_inputs"),
                    (res["registry"], "dependencies"), (cov, "coverage"), (iss, "validation")):
        write_csv(df, out[key], args.dry_run, write_root=config.WRITE_ROOT)
    for p in config.OBSOLETE_OUTPUTS:
        if p.exists() and not args.dry_run:
            p.unlink()
            log.info("  removed obsolete provisional output %s", p.relative_to(config.ROOT))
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
