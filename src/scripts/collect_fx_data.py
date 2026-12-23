"""Collect historical daily FX rates from a logged-in LSEG Workspace session.

Run from the project root:
    python3 src/scripts/collect_fx_data.py
    python3 src/scripts/collect_fx_data.py --smoke-test
    python3 src/scripts/collect_fx_data.py --eur-only
    python3 src/scripts/collect_fx_data.py --eur-only --smoke-test
Or from src/scripts/: python3 collect_fx_data.py

Writes fx_rates_master.csv, fx_rates_coverage.csv, fx_rates_issues.csv
to data/raw/ relative to the repository root (or --out-dir).
FX is stored as local-currency units per USD. The inverse midpoint is
USD per local-currency unit. No forward fills or stock return conversions.

Quotation direction of the LSEG spot RICs:
    KRW=, TWD=, JPY=, CNY=  quoted as local currency per USD (e.g. ~1,300 KRW)
    EUR=                    quoted as USD per EUR (e.g. ~1.08), i.e. EUR is
                            the base currency, opposite to the others.
EUR quotes are therefore inverted before storage so every row of the master
uses the same convention: local_per_usd = (bid + ask) / 2 in local per USD.
Inverting a quote swaps its sides: bid_local = 1 / ask_raw and
ask_local = 1 / bid_raw. The untouched provider quotes are kept separately in
fx_rates_eur_raw_quotes.csv.

--eur-only collects only EUR= and APPENDS it to the existing master,
coverage and issues files (backups are saved first). Existing currencies are
never altered; duplicate currency/date rows are refused.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

START = "2014-01-01"
END = min(date.today().isoformat(), "2026-12-31")
PAIRS = {"KRW=": "KRW", "TWD=": "TWD", "JPY=": "JPY", "CNY=": "CNY", "EUR=": "EUR"}
# How each RIC is quoted by LSEG. "usd_per_local" quotes are inverted.
QUOTED_AS = {"KRW=": "local_per_usd", "TWD=": "local_per_usd", "JPY=": "local_per_usd",
             "CNY=": "local_per_usd", "EUR=": "usd_per_local"}
# Plausibility band for the PROVIDER quote (before inversion), used to verify
# direction at run time. EUR/USD has traded ~0.95-1.40 USD per EUR since 2014;
# if the median falls outside this band the direction assumption is wrong.
RAW_QUOTE_BAND = {"EUR=": (0.85, 1.60)}
KEYS = ["currency", "date"]
COLUMNS = ["ric", "currency", "pair", "date", "bid", "ask",
           "local_per_usd", "usd_per_local"]
RAW_QUOTE_COLUMNS = ["ric", "date", "raw_bid", "raw_ask", "raw_quote_convention"]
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
    """Return (standardized rows, raw provider quotes) for one RIC and range."""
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
        return pd.DataFrame(columns=COLUMNS), pd.DataFrame(columns=RAW_QUOTE_COLUMNS)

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
    quotes = pd.DataFrame({
        "date": dates,
        "raw_bid": find_field("BID").to_numpy(),
        "raw_ask": find_field("ASK").to_numpy(),
    })
    quotes = quotes.loc[quotes.date.between(pd.Timestamp(start), pd.Timestamp(end))]
    quotes = quotes.drop_duplicates().reset_index(drop=True)
    if quotes.date.duplicated().any():
        raise ValueError("Conflicting quotes for the same daily date")

    df = pd.DataFrame({"date": quotes.date})
    if QUOTED_AS[ric] == "local_per_usd":
        df["bid"], df["ask"] = quotes.raw_bid, quotes.raw_ask
    else:
        # USD per local -> local per USD. Inversion swaps bid and ask.
        with np.errstate(divide="ignore", invalid="ignore"):
            df["bid"] = 1 / quotes.raw_ask.where(quotes.raw_ask > 0)
            df["ask"] = 1 / quotes.raw_bid.where(quotes.raw_bid > 0)

    # Preserve the quotes even when a midpoint is unsafe to calculate.
    valid = (np.isfinite(df.bid) & np.isfinite(df.ask) &
             (df.bid > 0) & (df.ask >= df.bid))
    df["local_per_usd"] = ((df.bid + df.ask) / 2).where(valid)
    df["usd_per_local"] = 1 / df["local_per_usd"]
    df["ric"] = ric
    df["currency"] = PAIRS[ric]
    df["pair"] = "USD/" + PAIRS[ric]
    quotes["ric"] = ric
    quotes["raw_quote_convention"] = QUOTED_AS[ric]
    return df[COLUMNS], quotes[RAW_QUOTE_COLUMNS]


def verify_direction(ric, raw_quotes):
    """Abort if the provider quotes contradict the assumed direction."""
    if ric not in RAW_QUOTE_BAND or raw_quotes.empty:
        return
    lo, hi = RAW_QUOTE_BAND[ric]
    mid = ((raw_quotes.raw_bid + raw_quotes.raw_ask) / 2).median()
    if not lo <= mid <= hi:
        raise RuntimeError(
            f"{ric}: median provider midpoint {mid:.4f} is outside {lo}-{hi}; the "
            f"assumed quotation ({QUOTED_AS[ric]}) may be wrong. Nothing saved.")
    print(f"  Direction check passed: {ric} median provider midpoint {mid:.4f} "
          f"({QUOTED_AS[ric]}), stored inverted as local per USD ~{1 / mid:.4f}")


def collect(ld, start, end, rics):
    pieces, raw_pieces, issues = [], [], []

    def flag(ric, lo, hi, message):
        issues.append([ric, PAIRS[ric], lo, hi, message])

    for ric in rics:
        currency = PAIRS[ric]
        print(f"\nCollecting USD/{currency} ({ric}, quoted as {QUOTED_AS[ric]})", flush=True)
        for lo, hi in year_ranges(start, end):
            print(f"  {lo} to {hi}", flush=True)
            try:
                df, quotes = pull_pair(ld, ric, lo, hi)
                if df.empty:
                    flag(ric, lo, hi, "No dated observations")
                else:
                    pieces.append(df)
                    raw_pieces.append(quotes)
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
        if QUOTED_AS[ric] == "usd_per_local":
            got = [q for q in raw_pieces if len(q) and q.ric.iloc[0] == ric]
            if got:
                verify_direction(ric, pd.concat(got, ignore_index=True))
                flag(ric, start, end, "Provider quotes USD per EUR; inverted to local_per_usd "
                     "(bid=1/raw_ask, ask=1/raw_bid). Raw quotes in fx_rates_eur_raw_quotes.csv")

    master = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=COLUMNS)
    raw_quotes = (pd.concat(raw_pieces, ignore_index=True) if raw_pieces
                  else pd.DataFrame(columns=RAW_QUOTE_COLUMNS))
    if master.duplicated(KEYS).any():
        raise ValueError("Duplicate currency/date rows")
    master = master.sort_values(KEYS).reset_index(drop=True)
    return master, coverage_rows(master, rics), pd.DataFrame(issues, columns=ISSUE_COLUMNS), raw_quotes


def coverage_rows(master, rics):
    coverage = []
    for ric in rics:
        group = master.loc[master.ric == ric]
        valid = group.loc[group.local_per_usd.notna()]
        coverage.append({
            "ric": ric, "currency": PAIRS[ric],
            "observations": len(group),
            "bid_non_null": int(group.bid.notna().sum()),
            "ask_non_null": int(group.ask.notna().sum()),
            "valid_midpoints": len(valid),
            "first_date": valid.date.min(),
            "last_date": valid.date.max(),
            "min_local_per_usd": valid.local_per_usd.min(),
            "max_local_per_usd": valid.local_per_usd.max(),
        })
    return pd.DataFrame(coverage)


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    tmp.replace(path)
    print(f"Saved {len(frame):,} rows: {path}")


def failed(issues):
    return issues.issue.str.contains("Request failed|No dated observations|No valid midpoint",
                                     regex=True).any()


def append_to_master(out_dir, new, new_cov, new_issues, raw_quotes):
    """Append newly collected currencies to existing files, preserving all records."""
    master_path = out_dir / "fx_rates_master.csv"
    cover_path = out_dir / "fx_rates_coverage.csv"
    issues_path = out_dir / "fx_rates_issues.csv"
    if not master_path.exists():
        raise RuntimeError(f"{master_path} not found; run the full collection first.")
    old = pd.read_csv(master_path, parse_dates=["date"])
    if list(old.columns) != COLUMNS:
        raise RuntimeError(f"Unexpected master columns {list(old.columns)}; refusing to append.")
    if old.duplicated(KEYS).any():
        raise RuntimeError("Existing master already has duplicate currency/date rows; inspect first.")

    currencies = set(new.currency)
    overlap = old.loc[old.currency.isin(currencies)]
    if len(overlap):
        # Re-run: identical rows are dropped, conflicting rows abort the append.
        both = overlap.merge(new, on=KEYS, how="inner", suffixes=("_old", "_new"))
        num = ["bid", "ask", "local_per_usd"]
        conflict = ~np.all([np.isclose(both[f"{c}_old"], both[f"{c}_new"], equal_nan=True) for c in num], axis=0)
        if conflict.any():
            raise RuntimeError(f"{int(conflict.sum())} existing {sorted(currencies)} rows differ from the new "
                               "collection; nothing changed. Inspect before replacing.")
        new = new.merge(overlap[KEYS], on=KEYS, how="left", indicator=True)
        new = new.loc[new._merge == "left_only", COLUMNS]
        print(f"{len(both):,} {sorted(currencies)} rows already present and identical; skipped.")

    combined = pd.concat([old, new], ignore_index=True)
    if combined.duplicated(KEYS).any():
        raise RuntimeError("Append would create duplicate currency/date rows; nothing changed.")
    combined = combined.sort_values(KEYS).reset_index(drop=True)
    # Existing currencies must be byte-for-byte the same after the append.
    keep = combined.loc[~combined.currency.isin(currencies)].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        old.loc[~old.currency.isin(currencies)].sort_values(KEYS).reset_index(drop=True), keep)

    old_cov = pd.read_csv(cover_path) if cover_path.exists() else pd.DataFrame(columns=new_cov.columns)
    added_cov = coverage_rows(combined, sorted(new_cov.ric))
    for col in ["first_date", "last_date"]:  # match the existing YYYY-MM-DD text format
        added_cov[col] = pd.to_datetime(added_cov[col]).dt.strftime("%Y-%m-%d")
    coverage = pd.concat([old_cov.loc[~old_cov.currency.isin(currencies)], added_cov],
                         ignore_index=True)
    old_issues = pd.read_csv(issues_path) if issues_path.exists() else pd.DataFrame(columns=ISSUE_COLUMNS)
    issues = pd.concat([old_issues, new_issues], ignore_index=True).drop_duplicates()

    backup = out_dir / "backups" / datetime.now().strftime("pre_eur_%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True, exist_ok=False)
    for path in [master_path, cover_path, issues_path]:
        if path.exists():
            shutil.copy2(path, backup / path.name)
    print(f"Original FX files backed up to {backup}")

    save(combined, master_path)
    save(coverage, cover_path)
    save(issues, issues_path)
    raw_path = out_dir / "fx_rates_eur_raw_quotes.csv"
    if raw_path.exists():
        prev = pd.read_csv(raw_path, parse_dates=["date"])
        raw_quotes = pd.concat([prev, raw_quotes], ignore_index=True).drop_duplicates(["ric", "date"])
    save(raw_quotes.sort_values(["ric", "date"]), raw_path)
    print(f"Appended {len(new):,} rows for {sorted(currencies)}; "
          f"{len(old):,} existing rows unchanged; master now {len(combined):,} rows.")
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--eur-only", action="store_true",
                        help="Collect only EUR= and append it to the existing FX master.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = default_output_dir()
    args.out_dir = args.out_dir.expanduser().resolve()
    print(f"Output directory: {args.out_dir}")
    rics = ["EUR="] if args.eur_only else list(PAIRS)
    start, end = ("2015-01-01", "2015-01-31") if args.smoke_test else (START, END)
    prefix = "fx_rates_smoke" + ("_eur" if args.eur_only else "") if args.smoke_test else "fx_rates"

    import lseg.data as ld
    ld.open_session("desktop.workspace")
    try:
        master, coverage, issues, raw_quotes = collect(ld, start, end, rics)
    finally:
        ld.close_session()

    if master.empty or master.usd_per_local.notna().sum() == 0:
        save(issues, args.out_dir / f"{prefix}_{'eur_' if args.eur_only and not args.smoke_test else ''}issues.csv")
        raise RuntimeError("No valid FX midpoints; existing master not changed.")

    if args.smoke_test:
        # Smoke tests never touch the real master files.
        save(master, args.out_dir / f"{prefix}_master.csv")
        save(coverage, args.out_dir / f"{prefix}_coverage.csv")
        save(issues, args.out_dir / f"{prefix}_issues.csv")
        save(raw_quotes, args.out_dir / f"{prefix}_raw_quotes.csv")
    elif args.eur_only:
        if failed(issues):
            save(master, args.out_dir / "fx_rates_eur_partial_master.csv")
            save(issues, args.out_dir / "fx_rates_eur_partial_issues.csv")
            raise RuntimeError("Incomplete EUR collection; existing master not changed. "
                               "Inspect fx_rates_eur_partial_*.csv.")
        coverage = append_to_master(args.out_dir, master, coverage, issues, raw_quotes)
    else:
        save(coverage, args.out_dir / f"{prefix}_coverage.csv")
        save(issues, args.out_dir / f"{prefix}_issues.csv")
        if failed(issues):
            # Do not silently overwrite a good master with a failed partial collection.
            save(master, args.out_dir / f"{prefix}_partial_master.csv")
            raise RuntimeError("Incomplete collection; inspect issues and partial master.")
        save(master, args.out_dir / f"{prefix}_master.csv")
        save(raw_quotes.loc[raw_quotes.ric == "EUR="], args.out_dir / "fx_rates_eur_raw_quotes.csv")

    print("\nCoverage:")
    print(coverage.to_string(index=False))
    print("\nStored convention: local_per_usd = (bid + ask)/2 in local currency per USD")
    print("usd_per_local = 1/local_per_usd. EUR= is inverted from the provider's USD-per-EUR quote.")
    print("No dates filled. Check historical FX fixing time and align to return windows before conversion.")
    if len(issues):
        print(f"NOTE: {len(issues)} coverage/quote flags; review issues CSV.")


if __name__ == "__main__":
    main()
