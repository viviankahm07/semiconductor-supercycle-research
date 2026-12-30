"""Single entry point: company-level signals, Sections 1.1-1.7.

    python3 src/signal_engineering/run_company_signals.py            # compute, validate, write
    python3 src/signal_engineering/run_company_signals.py --dry-run  # compute and validate, write nothing

Specification: project-notes/supply-demand-signal-engineering.md (Sections 1.1-1.7).
Inputs (read-only): data/processed/panels/*, data/processed/cleaned/{expectations,
ibes_actuals,historical_pe,fx_data}.csv, data/processed/metadata/companies.csv.
Outputs: data/signals/company_level/{quarterly_signals,monthly_signals,
coverage_summary,validation_issues,signal_schema}.csv

Order: quarterly base -> 1.1 growth -> 1.2 inventory -> 1.3 profitability ->
1.4 capacity -> 1.7 TTM revenue -> 1.5 surprises -> quarterly long output ->
1.1 market momentum -> 1.5 revisions / expected growth -> 1.6 dispersion ->
monthly alignment + 1.7 valuation -> validation -> coverage -> schema -> write.

Raw and processed data are hashed before and after the run; any change fails
the run. Outputs are written only when no critical validation issue exists.
Nothing is standardized, ranked, aggregated or evaluated here.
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

from signal_engineering import (capacity, config, coverage, expectations, growth, inventory, monthly,  # noqa: E402
                                profitability, schema, uncertainty, validation, valuation)
from signal_engineering.common import Issues, SignalError, hash_tree, load_inputs, log, write_csv  # noqa: E402
from signal_engineering.quarterly_base import build_qframe  # noqa: E402


def compute(data: dict[str, pd.DataFrame], issues: Issues) -> dict[str, pd.DataFrame]:
    q = data["quarterly"]
    log.info("Quarterly signals (Sections 1.1-1.4, 1.5 surprises, 1.7 TTM revenue)")
    qf = build_qframe(q, issues)
    growth.add_fundamental_growth(qf, issues)
    inventory.add_inventory_signals(qf, issues)
    profitability.add_profitability_signals(qf, issues)
    capacity.add_capacity_signals(qf, issues)
    valuation.add_ttm_revenue(qf)

    est = expectations.split_estimates(data["expectations"])
    scale = expectations.EstimateScale(data["monthly"], data["fx"])
    act_rev = expectations.actual_table(data["ibes_actuals"], "revenue_actual", issues)
    act_eps = expectations.actual_table(data["ibes_actuals"], "eps_actual", issues)
    for base, act in (("revenue", act_rev), ("eps", act_eps)):
        s = expectations.surprises(est["consensus"], act, base, scale, issues)
        expectations.attach_surprises(qf, s, base, issues)

    # Order signals as in the schema registry.
    qnames = schema.names("quarterly")
    if set(qnames) != set(qf.signals):
        raise SignalError(f"quarterly signals vs registry: missing {set(qnames) - set(qf.signals)}, "
                          f"unregistered {set(qf.signals) - set(qnames)}")
    qf.signals = {n: qf.signals[n] for n in qnames}
    qlong = qf.long()
    log.info("  quarterly signals: %d rows (%d fiscal periods x %d signals)", len(qlong), len(qf.df), len(qnames))

    log.info("Monthly signals (Sections 1.1 momentum, 1.5, 1.6, 1.7)")
    mom = growth.market_momentum(data["monthly"], data["daily"], issues)
    revs = expectations.consensus_revisions(est["consensus"], scale, issues)
    exp_q, exp_y = expectations.expected_growth(est["consensus"], act_rev, scale, issues)
    real = expectations.realized_growth(act_rev)
    disp = uncertainty.dispersion(est, scale, issues)
    disp_chg = uncertainty.dispersion_change(disp, issues)
    snaps = monthly.expectation_snapshots(est, revs, exp_q, exp_y, disp, disp_chg, real, issues)

    def valuation_fn(ttm_aligned):
        return valuation.valuation_signals(data["monthly"], data["historical_pe"], ttm_aligned, issues)

    mpanel = monthly.assemble(data["monthly"], mom, snaps, qf, valuation_fn, issues)
    mnames = schema.names("monthly")
    id_cols = ["research_period" if c == "period" else c for c in monthly.ID_COLS]
    lineage = [c for c in mpanel.columns if c not in id_cols and c not in mnames
               and c not in qnames and c != "signal_flags"]
    ordered = id_cols[:]
    for n in mnames:
        ordered.append(n)
    ordered += [c for c in lineage if not any(c.startswith(q + "__") for q in qnames)]
    for n in qnames:
        ordered += [n, n + "__source_period_end", n + "__available_date"]
    ordered.append("signal_flags")
    if sorted(ordered) != sorted(mpanel.columns):
        raise SignalError(f"monthly column ordering lost columns: {set(mpanel.columns) ^ set(ordered)}")
    mpanel = mpanel[ordered]
    log.info("  monthly signals: %d rows x %d columns", *mpanel.shape)
    return {"quarterly": qlong, "monthly": mpanel, "n_fiscal_rows": len(qf.df)}


def run(args) -> int:
    t0 = time.time()
    log.info("Company-level signal engineering | mode: %s", "DRY RUN" if args.dry_run else "write")
    guarded = [config.RAW_DIR, config.PROCESSED_DIR]
    before = {}
    for d in guarded:
        before.update(hash_tree(d))
    data = load_inputs()
    issues = Issues()
    res = compute(data, issues)

    log.info("Validation")
    validation.run_checks(res["quarterly"], res["monthly"], data["monthly"], res["n_fiscal_rows"], issues)
    cov = coverage.coverage(res["quarterly"], res["monthly"])
    sch = schema.schema_frame(coverage.schema_coverage(cov))
    after = {}
    for d in guarded:
        after.update(hash_tree(d))
    if before != after:
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        issues.add("critical", "input_integrity", f"raw/processed files changed during the run: {changed[:10]}")
    else:
        issues.add("info", "input_integrity", f"{len(before)} raw and processed files hashed before and after the run: unchanged",
                   n=len(before))
    iss = issues.frame()
    crit = issues.criticals()
    counts = iss["severity"].value_counts().to_dict()
    if crit:
        for c in crit:
            log.error("CRITICAL %s: %s", c["check"], c["message"])
        log.error("Critical validation failures: nothing written.")
        return 1

    log.info("Writing outputs to %s", config.OUT_DIR.relative_to(config.ROOT))
    write_csv(res["quarterly"], config.OUTPUTS["quarterly_signals"], args.dry_run)
    write_csv(res["monthly"], config.OUTPUTS["monthly_signals"], args.dry_run)
    write_csv(cov, config.OUTPUTS["coverage_summary"], args.dry_run)
    write_csv(iss, config.OUTPUTS["validation_issues"], args.dry_run)
    write_csv(sch, config.OUTPUTS["signal_schema"], args.dry_run)
    log.info("Done in %.1fs | issues: %s", time.time() - t0, counts)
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
