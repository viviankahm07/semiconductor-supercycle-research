"""Single entry point for the preprocessing pipeline.

    python3 src/preprocessing/run_preprocessing.py                 # full run
    python3 src/preprocessing/run_preprocessing.py --dry-run       # validate, write nothing
    python3 src/preprocessing/run_preprocessing.py --datasets market,fx
    python3 src/preprocessing/run_preprocessing.py --list-datasets

Execution order (dependencies): market -> historical_pe -> fx -> ibes_actuals
-> expectations -> fundamentals -> industry -> companies -> panels
-> validation -> period splits -> company/subsector files -> diagnostics.

Every dataset is always computed in memory (all steps are fast) so that
downstream joins are consistent; --datasets only limits which outputs are
WRITTEN. Raw files are hashed before and after the run; any change fails the
run. Outputs are written only after all integrity checks pass. Nothing under
data/raw/ or data/processed/fundamentals/ is ever written.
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

from preprocessing import (config, diagnostics, estimates, fundamentals, fx, industry, market,  # noqa: E402
                           metadata, organize, panels, validation)
from preprocessing.common import PipelineError, RunContext, hash_tree, log, write_csv  # noqa: E402

DATASETS = ["companies", "fundamentals", "market", "historical_pe", "fx", "expectations", "ibes_actuals",
            "industry", "panels"]
CLEANED_NAMES = {"fundamentals": "fundamentals", "market": "market_data", "historical_pe": "historical_pe",
                 "fx": "fx_data", "expectations": "expectations", "ibes_actuals": "ibes_actuals",
                 "industry": "industry_data"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="run every step and check, write nothing")
    p.add_argument("--datasets", default="all",
                   help=f"comma-separated outputs to write: {','.join(DATASETS)} (default: all)")
    p.add_argument("--skip-period-splits", action="store_true", help="do not write periods/ subsets")
    p.add_argument("--skip-organize", action="store_true", help="do not write companies/ and subsectors/")
    p.add_argument("--list-datasets", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    if a.list_datasets:
        print("\n".join(DATASETS))
        sys.exit(0)
    sel = DATASETS if a.datasets == "all" else [s.strip() for s in a.datasets.split(",") if s.strip()]
    bad = sorted(set(sel) - set(DATASETS))
    if bad:
        p.error(f"unknown datasets {bad}; choose from {DATASETS}")
    a.selected = set(sel)
    return a


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)


def run(args) -> int:
    t0 = time.time()
    ctx = RunContext(dry_run=args.dry_run)
    log.info("Repository root: %s", config.ROOT)
    log.info("Mode: %s | outputs: %s", "DRY RUN" if args.dry_run else "write", ",".join(sorted(args.selected)))
    missing_raw = [k for k, p in config.RAW_FILES.items() if not p.exists()]
    for k in missing_raw:
        ctx.issue("warning", k, "dataset_unavailable", f"{config.RAW_FILES[k].name} not found")
    raw_before = hash_tree(config.RAW_DIR)
    log.info("Hashed %d raw files", len(raw_before))

    # ------------------------------------------------------------------ cleaning
    mk = market.clean_market(ctx); ctx.fail_if_critical("market_data")
    calendars = market.trading_calendars(mk)
    pe = market.clean_historical_pe(ctx, mk); ctx.fail_if_critical("historical_pe")
    fxd = fx.clean_fx(ctx); ctx.fail_if_critical("fx_data")
    ib = estimates.clean_ibes_actuals(ctx, calendars); ctx.fail_if_critical("ibes_actuals")
    ex = estimates.clean_expectations(ctx, estimates.actual_report_dates(ib)); ctx.fail_if_critical("expectations")
    fye = estimates.fiscal_year_end_months(ex)
    fu, capex_per = fundamentals.clean_fundamentals(ctx, calendars, fye); ctx.fail_if_critical("fundamentals")
    ind = industry.clean_industry(ctx); ctx.fail_if_critical("industry_data")
    co = metadata.build_companies(ctx, mk, fu, ex, ib, fye, capex_per, pe)
    ctx.fail_if_critical("companies")

    # ------------------------------------------------------------------ panels
    last_obs = mk["date"].max()
    last_month_end = last_obs + pd.offsets.MonthEnd(0)
    if last_month_end > last_obs:
        last_month_end = last_obs - pd.offsets.MonthEnd(1)
    daily = panels.build_daily_panel(ctx, mk, fxd, co)
    quarterly = panels.build_quarterly_panel(ctx, fu, ib, fxd, co)
    monthly = panels.build_monthly_panel(ctx, co, mk, fxd, pe, fu, ex, ind, last_month_end)
    for n in ["daily_market_panel", "quarterly_fundamentals_panel", "monthly_company_panel"]:
        ctx.fail_if_critical(n)

    # ------------------------------------------------------------------ validation
    pit = validation.point_in_time_checks(ctx, monthly, quarterly, daily, ex, fu, co)
    align = validation.date_alignment_issues(fu, mk, pe, ib, quarterly)
    raw_after = hash_tree(config.RAW_DIR)
    if not raw_before.equals(raw_after):
        ctx.issue("critical", "raw", "raw_data_changed", "raw files changed during the run")
    prev_manifest = config.OUT["diagnostics"] / "raw_file_hashes.csv"
    if prev_manifest.exists():
        prev = pd.read_csv(prev_manifest)
        changed = prev.merge(raw_after, on="path", how="outer", suffixes=("_prev", "_now"), indicator=True)
        diff = changed.loc[(changed["_merge"] != "both") | (changed["sha256_prev"] != changed["sha256_now"])]
        if len(diff):
            ctx.issue("warning", "raw", "raw_changed_since_last_run",
                      f"{len(diff)} raw files added/removed/changed since the previous run: "
                      f"{diff['path'].tolist()[:10]}", len(diff))
        else:
            ctx.issue("info", "raw", "raw_unchanged_since_last_run", "raw file hashes match previous run")

    crit = ctx.criticals()
    if crit:
        _write_failure(ctx)
        raise PipelineError(f"{len(crit)} critical validation failure(s); no outputs written. "
                            f"First: {crit[0]['dataset']}/{crit[0]['check']}: {crit[0]['message']}")

    # ------------------------------------------------------------------ write
    sel = args.selected
    C = config.OUT["cleaned"]
    cleaned = {"fundamentals": fu, "market": mk, "historical_pe": pe, "fx": fxd, "expectations": ex,
               "ibes_actuals": ib, "industry": ind}
    for k, df in cleaned.items():
        if k in sel:
            write_csv(ctx, df, C / f"{CLEANED_NAMES[k]}.csv", kind="cleaned")
    if "companies" in sel:
        write_csv(ctx, co, config.OUT["metadata"] / "companies.csv", kind="metadata")
        write_csv(ctx, capex_per, config.OUT["diagnostics"] / "capex_periodicity.csv", kind="diagnostic")
    panel_frames = {"daily_market_panel": daily, "quarterly_fundamentals_panel": quarterly,
                    "monthly_company_panel": monthly}
    split_summary = pd.DataFrame()
    if "panels" in sel:
        for n, df in panel_frames.items():
            write_csv(ctx, df, config.OUT["panels"] / f"{n}.csv", kind="panel")
        if not args.skip_period_splits:
            split_summary = organize.split_and_write(ctx, panel_frames)
        if not args.skip_organize:
            organize.write_company_and_subsector(ctx, monthly)

    # ------------------------------------------------------------------ diagnostics
    all_frames = {"companies": co, "fundamentals": fu, "market_data": mk, "historical_pe": pe, "fx_data": fxd,
                  "expectations": ex, "ibes_actuals": ib, "industry_data": ind, **panel_frames}
    D = config.OUT["diagnostics"]
    write_csv(ctx, diagnostics.schema_table(all_frames), config.OUT["metadata"] / "dataset_schema.csv", kind="metadata")
    write_csv(ctx, diagnostics.missing_values(all_frames), D / "missing_values.csv", kind="diagnostic")
    write_csv(ctx, diagnostics.coverage_summary(co, daily, quarterly, monthly, ex, ib, pe),
              D / "coverage_summary.csv", kind="diagnostic")
    write_csv(ctx, diagnostics.duplicate_report(all_frames, []), D / "duplicate_report.csv", kind="diagnostic")
    write_csv(ctx, align, D / "date_alignment_issues.csv", kind="diagnostic")
    write_csv(ctx, pit, D / "point_in_time_checks.csv", kind="diagnostic")
    if len(split_summary):
        write_csv(ctx, split_summary, D / "period_split_summary.csv", kind="diagnostic")
    write_csv(ctx, raw_after, D / "raw_file_hashes.csv", kind="diagnostic")
    write_csv(ctx, pd.DataFrame(ctx.issues), D / "validation_issues.csv", kind="diagnostic")
    write_csv(ctx, pd.DataFrame(ctx.ledger), D / "preprocessing_summary.csv", kind="diagnostic")
    if not args.dry_run:
        write_csv(ctx, pd.DataFrame(ctx.written), D / "output_manifest.csv", kind="diagnostic")

    sev = pd.Series([i["severity"] for i in ctx.issues]).value_counts().to_dict()
    log.info("Done in %.1fs | issues: %s | files %s: %d", time.time() - t0, sev,
             "planned" if args.dry_run else "written", len(ctx.written))
    log.info("Raw data unchanged (%d files, sha256 verified before and after).", len(raw_after))
    return 0


def _write_failure(ctx: RunContext) -> None:
    if ctx.dry_run:
        return
    p = config.OUT["diagnostics"] / "FAILED_validation_issues.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ctx.issues).to_csv(p, index=False)
    log.error("Wrote %s", p.relative_to(config.ROOT))


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    try:
        return run(args)
    except PipelineError as exc:
        log.error("PIPELINE FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
