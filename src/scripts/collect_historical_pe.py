"""Collect monthly TR.PE for the existing 23-company market-data universe.

Imports collect_market_data.py from the same directory. Run from the project root:
    python3 src/scripts/collect_historical_pe.py --smoke-test
    python3 src/scripts/collect_historical_pe.py
    python3 src/scripts/collect_historical_pe.py --merge-only

The full collection saves separate CSVs; --merge-only updates the existing
market master and its diagnostics after saving backups. No forward filling.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path
import shutil
import time

import pandas as pd

from collect_market_data import (
    COMPANIES, START, END, OUT, BATCH_SIZE, KEYS, METRICS,
    ISSUE_COLUMNS, pull_field, year_ranges,
)

FIELD = "TR.PE"
METRIC = "historical_pe"


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    tmp.replace(path)
    print(f"Saved {len(frame):,} rows: {path}")


def add_metadata(frame):
    for i, col in enumerate(["company", "subsector", "currency"]):
        frame[col] = frame["ric"].map(lambda r: COMPANIES[r][i])
    return frame


def collect(ld, rics, start, end):
    pieces, issues = [], []
    for lo, hi in year_ranges(start, end):
        print(f"Collecting {FIELD}: {lo} to {hi}", flush=True)
        for offset in range(0, len(rics), BATCH_SIZE):
            batch = rics[offset:offset + BATCH_SIZE]
            try:
                frame = pull_field(ld, batch, METRIC, FIELD, "M", {}, lo, hi)
                pieces.append(frame)
                for ric in batch:
                    n = int((frame["ric"] == ric).sum())
                    if n == 0:
                        msg = "No dated non-null P/E; may be pre-listing or unavailable"
                    elif lo.endswith("01-01") and hi.endswith("12-31") and n < 9:
                        msg = f"Sparse full-year P/E: {n} observations"
                    else:
                        continue
                    issues.append([ric, METRIC, lo, hi, msg])
            except Exception as exc:
                print(f"WARNING {batch}: {exc}", flush=True)
                for ric in batch:
                    issues.append([ric, METRIC, lo, hi, f"Request failed: {exc}"])
            time.sleep(0.25)

    pe = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(
        columns=[*KEYS, METRIC]
    )
    if pe.duplicated(KEYS).any():
        raise ValueError("Duplicate P/E keys; inspect provider data.")
    # A monthly request should not produce several observations for a single month.
    if not pe.empty:
        counts = pe.groupby(["ric", pe["date"].dt.to_period("M")]).size()
        for (ric, month), n in counts[counts > 1].items():
            issues.append([ric, METRIC, str(month.start_time.date()),
                           str(month.end_time.date()),
                           f"Multiple observations for one month: {n}"])
    pe = add_metadata(pe)
    pe = pe[["ric", "company", "subsector", "date", "currency", METRIC]]
    pe = pe.sort_values(KEYS).reset_index(drop=True)
    coverage = []
    for ric in rics:
        group = pe.loc[pe.ric == ric]
        coverage.append({
            "ric": ric, "company": COMPANIES[ric][0],
            "subsector": COMPANIES[ric][1],
            "historical_pe_non_null": len(group),
            "first_date": group["date"].min(),
            "last_date": group["date"].max(),
        })
    return pe, pd.DataFrame(coverage), pd.DataFrame(issues, columns=ISSUE_COLUMNS)


def market_coverage(master):
    rows = []
    for ric, (company, subsector, currency) in COMPANIES.items():
        group = master.loc[master.ric == ric]
        dates = group.loc[group.close_price_local.notna(), "date"]
        row = dict(ric=ric, company=company, subsector=subsector,
                   currency=currency, dates_returned=len(group),
                   first_price_date=dates.min(), last_price_date=dates.max())
        for metric in METRICS:
            dates = group.loc[group[metric].notna(), "date"]
            row.update({
                f"{metric}_non_null": len(dates),
                f"{metric}_first_date": dates.min(),
                f"{metric}_last_date": dates.max(),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def read_dates(path):
    frame = pd.read_csv(path, parse_dates=["date"])
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"Invalid or duplicate keys in {path}")
    if not set(frame.ric).issubset(COMPANIES):
        raise ValueError(f"Unknown RIC in {path}; check the universe.")
    return frame


def merge_only():
    master_path = OUT / "market_data_master.csv"
    cover_path = OUT / "market_data_coverage.csv"
    issues_path = OUT / "market_data_issues.csv"
    pe = read_dates(OUT / "historical_pe_master.csv")
    new_issues = pd.read_csv(OUT / "historical_pe_issues.csv")
    if pe.empty or pe[METRIC].notna().sum() == 0:
        raise RuntimeError("No P/E data; refusing to replace existing column.")
    if new_issues["issue"].str.contains(
        "Request failed|Multiple observations", regex=True, na=False
    ).any():
        raise RuntimeError("Collection errors or unexpected frequency; review P/E issues before merging.")
    master = read_dates(master_path)
    missing = set(master.ric) - set(pe.loc[pe[METRIC].notna(), "ric"])
    if missing:
        raise RuntimeError(f"No P/E for {sorted(missing)}; review coverage before merging.")
    old_count = master[METRIC].notna().sum()
    if pe[METRIC].notna().sum() <= old_count:
        raise RuntimeError("New P/E coverage did not improve; refusing replacement.")

    # Remove old PE-only rows so obsolete dates do not survive the replacement.
    daily = master.drop(columns=[METRIC]).dropna(
        subset=["close_price_local", "total_return_pct", "market_cap_usd"], how="all"
    )
    # Exact dates only. If monthly dates are not trading days, keep PE-only
    # observations rather than relabeling dates or filling market columns.
    updated = daily.merge(pe[[*KEYS, METRIC]], on=KEYS,
                          how="outer", validate="one_to_one")
    updated = add_metadata(updated)[master.columns].sort_values(KEYS).reset_index(drop=True)
    # Confirm no existing daily measurements changed.
    daily_cols = [*KEYS, "close_price_local", "total_return_pct", "market_cap_usd"]
    check = updated.loc[updated[daily_cols[2:]].notna().any(axis=1), daily_cols]
    pd.testing.assert_frame_equal(
        daily[daily_cols].sort_values(KEYS).reset_index(drop=True),
        check.sort_values(KEYS).reset_index(drop=True),
        check_dtype=False,
    )
    coverage = market_coverage(updated)
    old_issues = pd.read_csv(issues_path) if issues_path.exists() else pd.DataFrame(
        columns=ISSUE_COLUMNS
    )
    combined_issues = pd.concat(
        [old_issues.loc[old_issues.metric != METRIC], new_issues], ignore_index=True
    )
    backup = OUT / "backups" / datetime.now().strftime("pre_pe_%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True, exist_ok=False)
    for path in [master_path, cover_path, issues_path]:
        if path.exists():
            shutil.copy2(path, backup / path.name)
    print(f"Original files backed up to {backup}")
    save(updated, master_path)
    save(coverage, cover_path)
    save(combined_issues, issues_path)
    print(f"P/E observations: {old_count:,} -> {updated[METRIC].notna().sum():,}")
    print("All existing daily market measurements preserved.")
    print(f"PE-only rows: {len(updated) - len(daily):,}; leave them sparse.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke-test", action="store_true")
    modes.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    if args.merge_only:
        merge_only()
        return

    import lseg.data as ld
    rics = ["NVDA.O", "AMZN.O", "2330.TW"] if args.smoke_test else list(COMPANIES)
    start, end = ("2019-01-01", "2019-12-31") if args.smoke_test else (START, END)
    prefix = "historical_pe_smoke" if args.smoke_test else "historical_pe"

    ld.open_session("desktop.workspace")
    try:
        pe, coverage, issues = collect(ld, rics, start, end)
    finally:
        ld.close_session()

    save(coverage, OUT / f"{prefix}_coverage.csv")
    save(issues, OUT / f"{prefix}_issues.csv")
    if pe.empty:
        raise RuntimeError("No P/E observations returned; existing master not changed.")
    save(pe, OUT / f"{prefix}_master.csv")
    print("\nCoverage:")
    print(coverage.to_string(index=False))
    if not args.smoke_test:
        print("\nReview coverage and issues first; then run with --merge-only.")
    print("No raw values were filled. Verify trailing EPS definition in Workspace.")


if __name__ == "__main__":
    main()
