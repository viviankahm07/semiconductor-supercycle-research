"""Collect monthly historical I/B/E/S consensus and quarterly actuals.

Place in src/scripts/ beside collect_market_data.py.
From the project root:
    python3 src/scripts/collect_expectations.py --smoke-test
    python3 src/scripts/collect_expectations.py

The outputs are long-format CSVs in project-root data/raw/. Estimates
retain the calculation date AND target period; actuals retain report
timestamps. Values are native provider units, with currency metadata
when available. No signals, imputation or premature joins are performed.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path
import time

import pandas as pd

from collect_market_data import COMPANIES

START = "2014-01-01"
END = min(date.today().isoformat(), "2026-12-31")
HORIZONS = ("FQ1", "FQ2", "FY1")
# One year x 23 companies x 12 months x 4 fields is a modest request.
# On a failed batch, retry in smaller groups.
BATCH_SIZE = 23
FIELDS = {
    "revenue_consensus": "TR.RevenueMean",
    "eps_consensus": "TR.EPSMean",
    "capex_consensus": "TR.CAPEXMean",
    "revenue_stddev": "TR.RevenueStdDev",
    "eps_stddev": "TR.EPSStdDev",
    "revenue_analyst_count": "TR.RevenueNumOfEst",
    "eps_analyst_count": "TR.EPSNumOfEst",
}
ACTUALS = {
    "revenue_actual": "TR.RevenueActValue",
    "eps_actual": "TR.EPSActValue",
}
METADATA = ["ric", "company", "subsector", "listing_currency"]
EST_KEYS = ["ric", "metric", "horizon", "as_of_date", "target_period_end"]
ACT_KEYS = ["ric", "metric", "target_period_end", "report_timestamp"]
EST_COLS = [*METADATA, "metric", "field", "horizon", "as_of_date",
            "target_period_end", "estimate", "currency"]
ACT_COLS = [*METADATA, "metric", "field", "target_period_end",
            "report_timestamp", "actual", "currency"]
ISSUE_COLS = ["dataset", "ric", "metric", "horizon", "start", "end", "severity", "issue"]


def output_dir():
    script = Path(__file__).resolve()
    if script.parent.name == "scripts" and script.parent.parent.name == "src":
        return script.parents[2] / "data" / "raw"
    for parent in script.parents:
        if (parent / ".git").exists():
            return parent / "data" / "raw"
    raise RuntimeError("Place in src/scripts/ or pass --out-dir.")


def years(start, end):
    for y in range(int(start[:4]), int(end[:4]) + 1):
        yield max(start, f"{y}-01-01"), min(end, f"{y}-12-31")


def add_metadata(df):
    for i, column in enumerate(METADATA[1:]):
        df[column] = df.ric.map(lambda r: COMPANIES[r][i])
    return df


def request(ld, rics, field, horizon, start, end, actual=False,
            with_currency=True):
    item = f"{field}(Period={horizon})"
    suffixes = ["periodenddate", "announcedate"] if actual else ["calcdate", "periodenddate"]
    fields = [f"{item}.{s}" for s in suffixes] + [item]
    if with_currency:
        fields.append(f"{item}.currency")
    raw = ld.get_data(
        universe=rics, fields=fields,
        parameters={"SDate": start, "EDate": end, "Frq": "FQ" if actual else "M"},
        header_type=ld.HeaderType.NAME,
    ).copy()
    if str(raw.index.name).lower() == "instrument" and not any(
        str(c).lower() == "instrument" for c in raw.columns
    ):
        raw = raw.reset_index()
    raw.columns = [str(c).strip().lower().replace(f"(period={horizon.lower()})", "")
                   for c in raw.columns]
    base = field.lower()
    required = ["instrument", *[f"{base}.{s}" for s in suffixes], base]
    if not all(c in raw.columns for c in required):
        raise ValueError(f"Missing fields {required}; got {list(raw.columns)}")
    df = raw[required].copy()
    df.columns = (["ric", "target_period_end", "report_timestamp", "actual"]
                  if actual else ["ric", "as_of_date", "target_period_end", "estimate"])
    df["ric"] = df.ric.astype(str).str.strip()
    df["currency"] = (raw[f"{base}.currency"].astype("string").str.strip().str.upper()
                      if f"{base}.currency" in raw else pd.NA)
    df["target_period_end"] = pd.to_datetime(df.target_period_end, errors="coerce").dt.normalize()
    if actual:
        # Retain the original provider timestamp string (including offset if
        # supplied). Calendar date is used for the request-range check only.
        df["report_timestamp"] = df.report_timestamp.astype("string").str.strip()
        df["report_day"] = pd.to_datetime(
            df.report_timestamp.str.slice(0, 10), errors="coerce"
        ).dt.normalize()
        df["actual"] = pd.to_numeric(df.actual, errors="coerce")
    else:
        df["as_of_date"] = pd.to_datetime(df.as_of_date, errors="coerce").dt.normalize()
        df["estimate"] = pd.to_numeric(df.estimate, errors="coerce")
    return df


def collect(ld, rics, start, end, actual_only=False, estimates_only=False):
    issues = []
    est_pieces, act_pieces = [], []
    # Cache explicitly observed currency-metadata failures. Never guess
    # estimates' currency from the listing currency (e.g. ASML.O).
    no_currency = set()

    def issue(dataset, ric, metric, horizon, lo, hi, severity, message):
        issues.append([dataset, ric, metric, horizon, lo, hi, severity, message])

    def fetch(batch, metric, field, horizon, lo, hi, actual):
        dataset = "actuals" if actual else "expectations"
        money = not metric.endswith("analyst_count")
        currency_key = (field, horizon)
        try:
            try:
                frame = request(ld, batch, field, horizon, lo, hi, actual,
                                money and currency_key not in no_currency)
            except Exception as first:
                if not money or currency_key in no_currency:
                    raise
                # Base value/date fields already passed the audit; test them
                # alone if the optional currency suffix is not accepted.
                frame = request(ld, batch, field, horizon, lo, hi, actual, False)
                no_currency.add(currency_key)
                issue(dataset, ",".join(batch), metric, horizon, lo, hi, "warning",
                      f"Currency metadata request failed; values retrieved without it: {first}")
            finally:
                time.sleep(0.15)
        except Exception as exc:
            if len(batch) > 1:
                mid = len(batch) // 2
                return (fetch(batch[:mid], metric, field, horizon, lo, hi, actual) +
                        fetch(batch[mid:], metric, field, horizon, lo, hi, actual))
            issue(dataset, batch[0], metric, horizon, lo, hi, "error", f"Request failed: {exc}")
            print(f"  WARNING {batch[0]}: {exc}", flush=True)
            return []

        value = "actual" if actual else "estimate"
        day = "report_day" if actual else "as_of_date"
        has_value = frame[value].notna()
        complete = frame.loc[has_value & frame[day].notna() & frame.target_period_end.notna()].copy()
        outside = ~complete[day].between(pd.Timestamp(lo), pd.Timestamp(hi))
        if int(has_value.sum()) != len(complete) or outside.any():
            issue(dataset, ",".join(batch), metric, horizon, lo, hi, "warning",
                  f"Excluded {int(has_value.sum()) - len(complete)} undated values and {int(outside.sum())} out-of-range rows")
        frame = complete.loc[~outside & complete.ric.isin(batch)].copy()
        frame["metric"], frame["field"] = metric, field
        if not actual:
            frame["horizon"] = horizon
        keys = ACT_KEYS if actual else EST_KEYS
        cols = ACT_COLS if actual else EST_COLS
        frame = add_metadata(frame)[cols].drop_duplicates()
        conflict = frame.duplicated(keys, keep=False)
        if conflict.any():
            for ric, part in frame.loc[conflict].groupby("ric"):
                issue(dataset, ric, metric, horizon, lo, hi, "error",
                      f"Excluded {len(part)} conflicting keys")
            frame = frame.loc[~conflict].copy()

        full_year = lo.endswith("01-01") and hi.endswith("12-31")
        for ric in batch:
            part = frame.loc[frame.ric == ric]
            n = len(part)
            if not n:
                issue(dataset, ric, metric, horizon, lo, hi, "warning",
                      "No complete observations (may be pre-listing or unavailable)")
            elif full_year and n < (3 if actual else 9):
                issue(dataset, ric, metric, horizon, lo, hi, "warning",
                      f"Sparse full year: {n} observations")
            if n and money and part.currency.isna().any():
                issue(dataset, ric, metric, horizon, lo, hi, "warning",
                      f"{int(part.currency.isna().sum())} values without confirmed currency")
        return [frame] if not frame.empty else []

    jobs = []
    if not actual_only:
        jobs += [(m, f, h, False) for m, f in FIELDS.items() for h in HORIZONS]
    if not estimates_only:
        jobs += [(m, f, "FQ0", True) for m, f in ACTUALS.items()]
    for metric, field, horizon, actual in jobs:
        print(f"\nCollecting {field} ({horizon})", flush=True)
        for lo, hi in years(start, end):
            print(f"  {lo} to {hi}", flush=True)
            for i in range(0, len(rics), BATCH_SIZE):
                pieces = fetch(rics[i:i+BATCH_SIZE], metric, field, horizon, lo, hi, actual)
                (act_pieces if actual else est_pieces).extend(pieces)

    def finish(pieces, cols, keys):
        df = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=cols)
        df = df.drop_duplicates()
        if df.duplicated(keys).any():
            raise ValueError(f"Conflicting cross-batch duplicate keys: {keys}")
        return df.sort_values(keys).reset_index(drop=True)

    est = finish(est_pieces, EST_COLS, EST_KEYS)
    act = finish(act_pieces, ACT_COLS, ACT_KEYS)

    if not est.empty:
        # More than one target for same snapshot/horizon is a diagnostic flag.
        repeated = est.duplicated(["ric", "metric", "horizon", "as_of_date"], keep=False)
        for (ric, metric, horizon), group in est.loc[repeated].groupby(["ric","metric","horizon"]):
            issue("expectations", ric, metric, horizon, start, end, "warning",
                  f"{len(group)} observations share snapshot/horizon with different targets; inspect")
    if not act.empty:
        repeated = act.duplicated(["ric", "metric", "target_period_end"], keep=False)
        for (ric, metric), group in act.loc[repeated].groupby(["ric","metric"]):
            issue("actuals", ric, metric, "FQ0", start, end, "warning",
                  f"{len(group)} actual rows have multiple report timestamps for same period; inspect vintages")

    return est, act, pd.DataFrame(issues, columns=ISSUE_COLS)


def coverage(frame, rics, actual=False):
    rows = []
    fields = ACTUALS if actual else FIELDS
    horizons = ["FQ0"] if actual else HORIZONS
    date_col = "report_timestamp" if actual else "as_of_date"
    for ric in rics:
        subset = frame.loc[frame.ric == ric]
        for metric in fields:
            for horizon in horizons:
                group = subset.loc[subset.metric == metric]
                if not actual:
                    group = group.loc[group.horizon == horizon]
                rows.append({
                    "ric": ric, "company": COMPANIES[ric][0], "metric": metric,
                    "horizon": horizon, "observations": len(group),
                    "first_date": group[date_col].min(), "last_date": group[date_col].max(),
                    "currency_non_null": int(group.currency.notna().sum()),
                    "currencies": ",".join(sorted(set(group.currency.dropna().astype(str)))),
                })
    return pd.DataFrame(rows)


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    tmp.replace(path)
    print(f"Saved {len(df):,} rows: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--actuals-only", action="store_true")
    modes.add_argument("--estimates-only", action="store_true")
    args = parser.parse_args()
    out = args.out_dir.expanduser().resolve() if args.out_dir else output_dir()
    rics = ["MSFT.O", "NVDA.O", "000660.KS", "2330.TW", "ASML.O"] if args.smoke_test else list(COMPANIES)
    start, end = ("2014-01-01", "2014-06-30") if args.smoke_test else (START, END)
    suffix = "_smoke" if args.smoke_test else ""
    print(f"Output directory: {out}")

    import lseg.data as ld
    ld.open_session("desktop.workspace")
    try:
        est, act, issues = collect(ld, rics, start, end, args.actuals_only, args.estimates_only)
    finally:
        ld.close_session()

    for dataset, frame, actual, skip in [
        ("expectations", est, False, args.actuals_only),
        ("ibes_actuals", act, True, args.estimates_only),
    ]:
        if skip:
            continue
        ds_issues = issues.loc[issues.dataset == ("actuals" if actual else "expectations")]
        cov = coverage(frame, rics, actual)
        partial = frame.empty or ds_issues.severity.eq("error").any()
        prefix = dataset + suffix + ("_partial" if partial else "")
        save(cov, out / f"{prefix}_coverage.csv")
        save(ds_issues, out / f"{prefix}_issues.csv")
        save(frame, out / f"{prefix}_master.csv")
        print("\nCoverage (observations):")
        print(cov.pivot(index="ric", columns=["metric", "horizon"],
                        values="observations").to_string())
        if partial:
            print("WARNING: partial collection; existing full master not overwritten.")
    print("\nReview currency, missing coverage, estimate/actual accounting basis and report timestamps.")
    print("Monthly estimates are not necessarily the final pre-announcement consensus.")
    print("No forward fills, FX conversions or joins were performed.")


if __name__ == "__main__":
    main()
