"""Collect historical daily FX rates from a logged-in LSEG Workspace session.

Run from the project root:
    python3 src/scripts/collect_fx_data.py
    python3 src/scripts/collect_fx_data.py --smoke-test
Or from src/scripts/: python3 collect_fx_data.py

Writes fx_rates_master.csv, fx_rates_coverage.csv, fx_rates_issues.csv
to data/raw/ relative to the repository root (or --out-dir).
FX is quoted as local-currency units per USD. The inverse midpoint is
USD per local-currency unit. No forward fills or stock return conversions.
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
import time

import numpy as np
import pandas as pd

START = "2014-01-01"
END = min(date.today().isoformat(), "2026-12-31")
PAIRS = {"KRW=": "KRW", "TWD=": "TWD", "JPY=": "JPY", "CNY=": "CNY"}
KEYS = ["currency", "date"]
COLUMNS = ["ric", "currency", "pair", "date", "bid", "ask",
           "local_per_usd", "usd_per_local"]
ISSUE_COLUMNS = ["ric", "currency", "start", "end", "issue"]


def default_output_dir():
    # Actual project layout: <repo>/src/scripts/collect_fx_data.py.
    # Resolve relative to this file, never the terminal working directory.
    script = Path(__file__).resolve()
    if script.parent.name == "scripts" and script.parent.parent.name == "src":
        return script.parents[2] / "data" / "raw"

    # Also support placing the script elsewhere inside the same Git repo.
    for parent in script.parents:
        if (parent / ".git").exists():
            return parent / "data" / "raw"
    raise RuntimeError("Place this script in src/scripts/ or specify --out-dir.")


def year_ranges(start, end):
    for year in range(int(start[:4]), int(end[:4]) + 1):
        yield max(start, f"{year}-01-01"), min(end, f"{year}-12-31")


def pull_pair(ld, ric, start, end):
    # Request one instrument to keep API limits and column parsing simple.
    # The extra day plus explicit filtering covers inclusive/exclusive end dates.
    raw = ld.get_history(
        universe=[ric],
        fields=["BID", "ASK"],
        interval="1D",
        start=start,
        end=(date.fromisoformat(end) + timedelta(days=1)).isoformat(),
    )
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLUMNS)

    def find_field(field):
        matches = []
        for col in raw.columns:
            parts = col if isinstance(col, tuple) else (col,)
            if field in [str(p).strip().upper() for p in parts]:
                matches.append(col)
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {field} column; got {list(raw.columns)}")
        return pd.to_numeric(raw[matches[0]], errors="coerce").astype(float)

    if not isinstance(raw.index, pd.DatetimeIndex):
        # Do not accidentally interpret positional row numbers as dates.
        if pd.api.types.is_numeric_dtype(raw.index.dtype):
            raise ValueError("Expected a date index, got a numeric index")
    dates = pd.DatetimeIndex(pd.to_datetime(raw.index, errors="coerce"))
    if dates.tz is not None:
        # Keep the calendar date as returned by the daily series.
        dates = dates.tz_localize(None)
    dates = dates.normalize()
    df = pd.DataFrame({
        "date": dates,
        "bid": find_field("BID").to_numpy(),
        "ask": find_field("ASK").to_numpy(),
    })
    df = df.loc[df.date.between(pd.Timestamp(start), pd.Timestamp(end))]
    df = df.drop_duplicates().reset_index(drop=True)
    if df.date.duplicated().any():
        raise ValueError("Conflicting quotes for the same daily date")

    # Preserve the raw quotes even when a midpoint is unsafe to calculate.
    valid = (np.isfinite(df.bid) & np.isfinite(df.ask) &
             (df.bid > 0) & (df.ask >= df.bid))
    df["local_per_usd"] = ((df.bid + df.ask) / 2).where(valid)
    df["usd_per_local"] = 1 / df["local_per_usd"]
    df["ric"] = ric
    df["currency"] = PAIRS[ric]
    df["pair"] = "USD/" + PAIRS[ric]
    return df[COLUMNS]


def collect(ld, start, end):
    pieces, issues = [], []

    def flag(ric, lo, hi, message):
        issues.append([ric, PAIRS[ric], lo, hi, message])

    for ric, currency in PAIRS.items():
        print(f"\nCollecting USD/{currency} ({ric})", flush=True)
        for lo, hi in year_ranges(start, end):
            print(f"  {lo} to {hi}", flush=True)
            try:
                df = pull_pair(ld, ric, lo, hi)
                if df.empty:
                    flag(ric, lo, hi, "No dated observations")
                else:
                    pieces.append(df)
                    n = int(df.local_per_usd.notna().sum())
                    bad = len(df) - n
                    if bad:
                        flag(ric, lo, hi, f"{bad} missing/invalid/crossed bid-ask quotes; midpoint left missing")
                    if lo.endswith("01-01") and hi.endswith("12-31") and n < 200:
                        flag(ric, lo, hi, f"Sparse full year: {n} valid midpoints")
            except Exception as exc:
                flag(ric, lo, hi, f"Request failed: {exc}")
                print(f"  WARNING: {exc}", flush=True)
            time.sleep(0.25)

    master = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=COLUMNS)
    if master.duplicated(KEYS).any():
        raise ValueError("Duplicate currency/date rows")
    master = master.sort_values(KEYS).reset_index(drop=True)
    coverage = []
    for ric, currency in PAIRS.items():
        group = master.loc[master.ric == ric]
        valid = group.loc[group.local_per_usd.notna()]
        coverage.append({
            "ric": ric, "currency": currency,
            "observations": len(group),
            "bid_non_null": int(group.bid.notna().sum()),
            "ask_non_null": int(group.ask.notna().sum()),
            "valid_midpoints": len(valid),
            "first_date": valid.date.min(),
            "last_date": valid.date.max(),
            "min_local_per_usd": valid.local_per_usd.min(),
            "max_local_per_usd": valid.local_per_usd.max(),
        })
        if valid.empty:
            flag(ric, start, end, "No valid midpoint for entire period")
    return master, pd.DataFrame(coverage), pd.DataFrame(issues, columns=ISSUE_COLUMNS)


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    tmp.replace(path)
    print(f"Saved {len(frame):,} rows: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = default_output_dir()
    args.out_dir = args.out_dir.expanduser().resolve()
    print(f"Output directory: {args.out_dir}")
    start, end, prefix = ("2015-01-01", "2015-01-31", "fx_rates_smoke") if args.smoke_test else (START, END, "fx_rates")

    import lseg.data as ld
    ld.open_session("desktop.workspace")
    try:
        master, coverage, issues = collect(ld, start, end)
    finally:
        ld.close_session()

    save(coverage, args.out_dir / f"{prefix}_coverage.csv")
    save(issues, args.out_dir / f"{prefix}_issues.csv")
    if master.empty or master.usd_per_local.notna().sum() == 0:
        raise RuntimeError("No valid FX midpoints; existing master not overwritten.")
    if issues.issue.str.contains("Request failed|No dated observations|No valid midpoint", regex=True).any():
        # Do not silently overwrite a good master with a failed partial collection.
        save(master, args.out_dir / f"{prefix}_partial_master.csv")
        raise RuntimeError("Incomplete collection; inspect issues and partial master.")
    save(master, args.out_dir / f"{prefix}_master.csv")
    print("\nCoverage:")
    print(coverage.to_string(index=False))
    print("\nQuote convention: local_per_usd = (bid + ask)/2")
    print("usd_per_local = 1/local_per_usd")
    print("No dates filled. Check historical FX fixing time and align to return windows before conversion.")
    if len(issues):
        print(f"WARNING: {len(issues)} coverage/quote flags; review issues CSV.")


if __name__ == "__main__":
    main()
