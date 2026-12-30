"""Single entry point: within-subsector signals, Section 2 (2.1-2.3) with Section 4 data handling.

    python3 src/signal_engineering/run_within_subsector_signals.py            # compute, validate, write
    python3 src/signal_engineering/run_within_subsector_signals.py --dry-run  # compute and validate, write nothing

Specification: project-notes/supply-demand-signal-engineering.md, Sections 2 and 4.
Inputs (read-only): data/processed/panels/quarterly_fundamentals_panel.csv (USD monetary
values and availability dates), data/processed/panels/monthly_company_panel.csv
(market capitalisation for the aggregate sales yield), data/signals/company_level/
monthly_signals.csv (point-in-time monthly company signals), data/processed/metadata/
companies.csv (company -> subsector) and the six subsector exploratory documents
(researcher Retain / Deprioritize decisions, parsed read-only). Those documents are
private; without them the committed config/signal_selection.json supplies the decisions.
Outputs: data/signals/within_subsector/*.csv and aggregation_validation_summary.md.

Run this BEFORE run_cross_subsector_signals.py, which consumes the quarterly
aggregates. Raw data, processed data and company-level signal outputs are hashed
before and after the run; nothing is written when a critical issue exists.
No standardization is applied here (Section 4.1: only where a signal requires it;
Section 3 standardizes its own inputs).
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

from signal_engineering.common import (Issues, SignalError, assign_period, hash_tree, load_inputs, log,  # noqa: E402
                                       write_csv)
from signal_engineering.cross_subsector import (capacity_investment, demand_transmission, imbalances,  # noqa: E402
                                                timeline)
from signal_engineering.cross_subsector import config as cs  # noqa: E402
from signal_engineering.within_subsector import catalog, config, diagnostics, monthly, quarterly, records  # noqa: E402
from signal_engineering.within_subsector.summary import render_summary  # noqa: E402

RELATIONSHIP_MODULES = [demand_transmission, imbalances, capacity_investment]


def relationships():
    return [r for m in RELATIONSHIP_MODULES for r in m.RELATIONSHIPS]


def consumers(rels) -> dict[tuple[str, str], list[str]]:
    out: dict[tuple[str, str], list[str]] = {}
    for r in rels:
        for t in r.transforms:
            form = "a" if t == "acceleration" else "g"
            for leg in (r.first, r.second):
                name = cs.METRICS[leg.metric][form]
                if name:
                    out.setdefault((leg.subsector, name), []).append(r.signal_name(t))
    return out


def load() -> dict:
    d = load_inputs({"quarterly": config.INPUTS["fundamentals"], "companies": config.INPUTS["companies"],
                     "monthly": cs.base.INPUTS["monthly"]})
    ms = pd.read_csv(config.INPUTS["monthly_signals"], low_memory=False,
                     parse_dates=["month_end", "market_date", "expectations_as_of_date", "pe_available_date",
                                  "revenue_surprise__available_date", "eps_surprise__available_date",
                                  "revenue_ttm_usd__available_date",
                                  "realized_revenue_growth_yoy_ibes__available_date"])
    comp = d["companies"]
    if comp["ric"].duplicated().any():
        raise SignalError("a company is assigned to more than one subsector in companies.csv")
    if set(comp["subsector"]) != set(config.SUBSECTORS):
        raise SignalError(f"companies.csv subsectors {sorted(set(comp['subsector']))} != {config.SUBSECTORS}")
    for name, df in (("fundamentals", d["quarterly"]), ("monthly signals", ms)):
        m = df[["ric", "subsector"]].drop_duplicates().merge(comp[["ric", "subsector"]], on="ric", suffixes=("", "_m"))
        if (m["subsector"] != m["subsector_m"]).any():
            raise SignalError(f"{name}: subsector labels differ from companies.csv")
    return {"fund": d["quarterly"], "panel": d["monthly"], "monthly_signals": ms, "companies": comp}


def compute(data: dict, issues: Issues) -> dict:
    rels = relationships()
    mcols = set(data["monthly_signals"].columns)
    sels = {g: catalog.select(g, rels, mcols) for g in config.SUBSECTORS + [config.COMBINED]}
    for g, s in sels.items():
        if s.unmapped:
            issues.add("warning", "retained_signal_not_aggregated", f"retained company signals without an "
                       f"aggregation rule: {s.unmapped}", signal=g)
        log.info("  %-24s quarterly %2d  monthly %2d", g, len(s.quarterly), len(s.monthly))
    snapshot = data["fund"]["is_available_date"].max()
    tl = timeline.calendar_timeline(snapshot)
    log.info("Quarterly timeline: %d quarter ends %s .. %s", len(tl), tl[0].date(), tl[-1].date())

    rec = records.build_records(data["fund"], issues)
    entry = records.observable_entry(rec)
    unavailable = records.structurally_unavailable(rec)
    for ric, v in unavailable.items():
        if v:
            issues.add("info", "structurally_ineligible", f"not eligible for {sorted(v)} aggregates (WS-A03)", ric=ric)
    q, snaps = quarterly.run_quarterly(rec, sels, data["companies"], tl, entry, unavailable)
    q["research_period"] = assign_period(q["obs_date"])
    log.info("Quarterly aggregates: %d rows (%d valid)", len(q), int(q["value"].notna().sum()))

    mm = monthly.prepare(data["monthly_signals"], data["panel"])
    m = monthly.run_monthly(mm, sels, data["companies"])
    m["research_period"] = assign_period(m["month_end"])
    log.info("Monthly aggregates: %d rows (%d valid)", len(m), int(m["value"].notna().sum()))

    required = catalog.section3_dependencies(rels)
    reg = diagnostics.registry(sels, q, m, consumers(rels))
    return {"quarterly": q, "monthly": m, "snaps": snaps, "selections": sels, "registry": reg,
            "required": required, "timeline": tl}


def run(args) -> int:
    t0 = time.time()
    log.info("Within-subsector signal engineering | mode: %s", "DRY RUN" if args.dry_run else "write")
    before = {}
    for d in config.PROTECTED:
        before.update(hash_tree(d))
    issues = Issues()
    for k, (param, val, why) in config.AMBIGUITIES.items():
        issues.add("warning", "methodology_ambiguity", f"{k} {param} = {val}: {why}")
    data = load()
    res = compute(data, issues)

    log.info("Validation")
    diagnostics.validate(res["quarterly"], res["monthly"], res["snaps"], data["companies"], res["selections"],
                         res["required"], issues)
    diagnostics.stale_impact(res["quarterly"], issues)
    cov = diagnostics.coverage_summary(res["quarterly"], res["monthly"])
    dom = diagnostics.dominance_summary(res["quarterly"])
    after = {}
    for d in config.PROTECTED:
        after.update(hash_tree(d))
    if before != after:
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        issues.add("critical", "input_integrity", f"protected files changed during the run: {changed[:10]}")
    else:
        issues.add("info", "input_integrity", f"{len(before)} raw, processed and company-level files unchanged",
                   n=len(before))
    iss = issues.frame()
    if issues.criticals():
        for c in issues.criticals():
            log.error("CRITICAL %s: %s", c["check"], c["message"])
        log.error("Critical validation failures: nothing written.")
        return 1

    cons_cols = ["signal", "obs_date", "subsector", "ric", "status", "eligible", "fiscal_period_end", "fiscal_year",
                 "fiscal_quarter", "available_date", "info_age_days", "period_age_days", "stale", "repeated_snapshot"]
    cons = res["snaps"].reindex(columns=cons_cols)
    out = config.OUTPUTS
    for df, key in ((res["quarterly"], "quarterly"), (res["monthly"], "monthly"), (cons, "constituents"),
                    (res["registry"], "registry"), (cov, "coverage"), (dom, "dominance"), (iss, "validation")):
        write_csv(df, out[key], args.dry_run, write_root=config.WRITE_ROOT)
    text = render_summary(res, cov, dom, iss)
    if args.dry_run:
        log.info("  [dry-run] would write %s", out["summary"].relative_to(config.ROOT))
    else:
        out["summary"].write_text(text, encoding="utf-8")
        log.info("  wrote %s", out["summary"].relative_to(config.ROOT))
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
