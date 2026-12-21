"""Collect daily market data and monthly trailing P/E with LSEG Workspace.

Run from the project root with Workspace logged in:
    python3 collect_market_data.py --smoke-test
    python3 collect_market_data.py

Outputs under data/raw/. Never fills gaps or converts local total returns.
FX rates are collected separately. Check field units and currency in the
Data Item Browser before using the data in a backtest.
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import time

import pandas as pd

START = "2014-01-01"
END = min(date.today().isoformat(), "2026-12-31")
OUT = Path("data/raw")
BATCH_SIZE = 5
KEYS = ["ric", "date"]

# Trading currency describes the selected listing, not reporting currency.
COMPANIES = {
    "MSFT.O": ("Microsoft", "end_market_demand", "USD"),
    "AMZN.O": ("Amazon", "end_market_demand", "USD"),
    "GOOGL.O": ("Alphabet", "end_market_demand", "USD"),
    "META.O": ("Meta", "end_market_demand", "USD"),
    "NVDA.O": ("NVIDIA", "chip_design", "USD"),
    "AMD.O": ("AMD", "chip_design", "USD"),
    "AVGO.O": ("Broadcom", "chip_design", "USD"),
    "MRVL.O": ("Marvell", "chip_design", "USD"),
    "000660.KS": ("SK Hynix", "memory", "KRW"),
    "MU.O": ("Micron", "memory", "USD"),
    "005930.KS": ("Samsung Electronics", "memory", "KRW"),
    "2330.TW": ("TSMC", "foundries", "TWD"),
    "INTC.O": ("Intel", "foundries", "USD"),
    "GFS.O": ("GlobalFoundries", "foundries", "USD"),
    "3711.TW": ("ASE Technology", "packaging_testing", "TWD"),
    "AMKR.O": ("Amkor", "packaging_testing", "USD"),
    "600584.SS": ("JCET", "packaging_testing", "CNY"),
    "ASML.O": ("ASML", "equipment", "USD"),
    "AMAT.O": ("Applied Materials", "equipment", "USD"),
    "LRCX.O": ("Lam Research", "equipment", "USD"),
    "KLAC.O": ("KLA", "equipment", "USD"),
    "8035.T": ("Tokyo Electron", "equipment", "JPY"),
    "ACMR.O": ("ACM Research", "equipment", "USD"),
}

# Do not request Curn=USD for local price or total return.
# Values are stored in the provider's native units (return percent, not decimal).
METRICS = {
    "close_price_local": ("TR.PriceClose", "D", {}),
    "total_return_pct": ("TR.TotalReturn1D", "D", {}),
    "market_cap_usd": ("TR.CompanyMarketCap", "D", {"Curn": "USD", "Scale": 0}),
    "historical_pe": ("TR.PE", "M", {}),
}

ISSUE_COLUMNS = ["ric", "metric", "start", "end", "issue"]


def year_ranges(start, end):
    for year in range(int(start[:4]), int(end[:4]) + 1):
        yield max(start, f"{year}-01-01"), min(end, f"{year}-12-31")


def pull_field(ld, rics, name, field, freq, extra, start, end):
    """Pull each field with its own date, avoiding positional joins."""
    date_field = f"{field}.date"
    parameters = {"SDate": start, "EDate": end, "Frq": freq, **extra}
    raw = ld.get_data(
        universe=rics,
        fields=[date_field, field],
        parameters=parameters,
        header_type=ld.HeaderType.NAME,
    )
    raw = raw.copy()
    if str(raw.index.name).lower() == "instrument" and not any(
        str(c).lower() == "instrument" for c in raw.columns
    ):
        raw = raw.reset_index()
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    required = ["instrument", date_field.lower(), field.lower()]
    # Use explicit field identifiers rather than relying on descriptive names.
    if not all(c in raw.columns for c in required):
        raise ValueError(f"Expected {required}; got {list(raw.columns)}")

    df = raw[required].copy()
    df.columns = [*KEYS, name]
    df["ric"] = df["ric"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df[name] = pd.to_numeric(df[name], errors="coerce")
    df = df.loc[df["ric"].isin(rics) & df["date"].between(
        pd.Timestamp(start), pd.Timestamp(end)
    )].dropna(subset=[name]).drop_duplicates()

    conflicts = df.loc[df.duplicated(KEYS, keep=False), "ric"].unique()
    if len(conflicts):
        raise ValueError(f"Conflicting values for same RIC/date: {list(conflicts)}")
    return df


def collect(ld, companies, start, end):
    rics = list(companies)
    issues = []
    master = None

    def issue(ric, metric, lo, hi, message):
        issues.append(dict(zip(ISSUE_COLUMNS, [ric, metric, lo, hi, message])))

    for name, (field, freq, extra) in METRICS.items():
        print(f"\nCollecting {name} ({field}, {freq})")
        pieces = []
        for lo, hi in year_ranges(start, end):
            print(f"  {lo} to {hi}", flush=True)
            for offset in range(0, len(rics), BATCH_SIZE):
                batch = rics[offset:offset + BATCH_SIZE]
                try:
                    frame = pull_field(ld, batch, name, field, freq, extra, lo, hi)
                    pieces.append(frame)
                    for ric in sorted(set(batch) - set(frame["ric"])):
                        issue(ric, name, lo, hi, "No dated non-null observations; may be pre-listing")
                    # A full year should contain roughly a year's trading days
                    # (or 12 monthly values). Flag sparse years, don't impute.
                    if lo.endswith("01-01") and hi.endswith("12-31"):
                        minimum = 180 if freq == "D" else 9
                        for ric, count in frame.groupby("ric").size().items():
                            if count < minimum:
                                issue(ric, name, lo, hi, f"Sparse year: {count} observations")
                except Exception as exc:
                    print(f"  WARNING {batch}: {exc}", flush=True)
                    for ric in batch:
                        issue(ric, name, lo, hi, f"Request failed: {exc}")
                time.sleep(0.25)

        if pieces:
            series = pd.concat(pieces, ignore_index=True)
            if not series.empty:
                master = series if master is None else master.merge(
                    series, on=KEYS, how="outer", validate="one_to_one"
                )

    if master is None or master.empty or "close_price_local" not in master:
        raise RuntimeError("No dated prices returned; no master written.")
    for metric in METRICS:
        if metric not in master:
            master[metric] = float("nan")

    master["company"] = master["ric"].map(lambda r: companies[r][0])
    master["subsector"] = master["ric"].map(lambda r: companies[r][1])
    master["currency"] = master["ric"].map(lambda r: companies[r][2])
    master = master[["ric", "company", "subsector", "date", "currency", *METRICS]]
    master = master.sort_values(KEYS).reset_index(drop=True)

    coverage = []
    for ric, (company, subsector, currency) in companies.items():
        group = master[master["ric"] == ric]
        prices = group.loc[group["close_price_local"].notna(), "date"]
        row = {
            "ric": ric, "company": company, "subsector": subsector,
            "currency": currency, "dates_returned": len(group),
            "first_price_date": prices.min(), "last_price_date": prices.max(),
        }
        for metric in METRICS:
            dates = group.loc[group[metric].notna(), "date"]
            row[f"{metric}_non_null"] = len(dates)
            row[f"{metric}_first_date"] = dates.min()
            row[f"{metric}_last_date"] = dates.max()
            if dates.empty:
                issue(ric, metric, start, end, "No observations across requested period")
        coverage.append(row)

    # These are diagnostic flags only. Preserve all values for manual review.
    for metric, mask in {
        "close_price_local": master["close_price_local"] <= 0,
        "market_cap_usd": master["market_cap_usd"] <= 0,
        "total_return_pct": (master["total_return_pct"] < -100) |
                            (master["total_return_pct"].abs() > 50),
    }.items():
        for ric, group in master.loc[mask.fillna(False)].groupby("ric"):
            issue(ric, metric, start, end, f"{len(group)} unusual values; inspect units/corporate actions")

    return master, pd.DataFrame(coverage), pd.DataFrame(issues, columns=ISSUE_COLUMNS)


def main():
    import lseg.data as ld

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--start", default=START, help="YYYY-MM-DD")
    parser.add_argument("--end", default=END, help="YYYY-MM-DD")
    args = parser.parse_args()
    start, end = args.start, args.end
    companies = COMPANIES
    prefix = "market_data"
    if args.smoke_test:
        companies = {r: COMPANIES[r] for r in
                     ["NVDA.O", "2330.TW", "000660.KS", "ASML.O"]}
        start, end, prefix = "2015-01-01", "2015-03-31", "market_data_smoke"
    # Custom ranges use separate filenames to avoid overwriting the full master.
    elif (start, end) != (START, END):
        prefix = f"market_data_{start}_{end}"

    if not (date.fromisoformat(start) <= date.fromisoformat(end) <= date.today()):
        parser.error("Dates must be ordered and cannot extend into the future.")

    ld.open_session("desktop.workspace")
    try:
        master, coverage, issues = collect(ld, companies, start, end)
    finally:
        ld.close_session()

    OUT.mkdir(parents=True, exist_ok=True)
    for frame, suffix in [(master, "master"), (coverage, "coverage"), (issues, "issues")]:
        path = OUT / f"{prefix}_{suffix}.csv"
        temp = path.with_suffix(".csv.tmp")
        frame.to_csv(temp, index=False, date_format="%Y-%m-%d")
        temp.replace(path)
        print(f"Saved {len(frame):,} rows: {path}")

    print("\nCoverage:")
    print(coverage[["ric", "first_price_date", "last_price_date"] +
                   [f"{m}_non_null" for m in METRICS]].to_string(index=False))
    print("\nReview issues and verify return units, price adjustments and USD market cap.")
    print("Monthly P/E is intentionally sparse; no raw data has been forward-filled.")
    print("Local total returns must still be converted using separately collected FX rates.")
    if len(issues):
        print(f"WARNING: {len(issues)} coverage/quality flags; inspect issues CSV before analysis.")


if __name__ == "__main__":
    main()
