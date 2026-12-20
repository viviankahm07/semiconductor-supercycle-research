"""Collect quarterly company fundamentals with a logged-in LSEG desktop session.

Run from the project root:
    python3 collect_fundamentals.py --smoke-test
    python3 collect_fundamentals.py

Output: data/raw/fundamentals_master.csv and fundamentals_coverage.csv.
The smoke test writes separate files. The RICs and field entitlements must
be verified in Workspace. This script does not build a point-in-time panel.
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
BATCH_SIZE = 6

# Use one listing per company. Local primary listings for non-US companies.
COMPANIES = {
    "MSFT.O": ("Microsoft", "end_market_demand"),
    "AMZN.O": ("Amazon", "end_market_demand"),
    "GOOGL.O": ("Alphabet", "end_market_demand"),
    "META.O": ("Meta", "end_market_demand"),
    "NVDA.O": ("NVIDIA", "chip_design"),
    "AMD.O": ("AMD", "chip_design"),
    "AVGO.O": ("Broadcom", "chip_design"),
    "MRVL.O": ("Marvell", "chip_design"),
    "000660.KS": ("SK Hynix", "memory"),
    "MU.O": ("Micron", "memory"),
    "005930.KS": ("Samsung Electronics", "memory"),
    "2330.TW": ("TSMC", "foundries"),
    "INTC.O": ("Intel", "foundries"),
    "GFS.O": ("GlobalFoundries", "foundries"),
    "3711.TW": ("ASE Technology", "packaging_testing"),
    "AMKR.O": ("Amkor", "packaging_testing"),
    "600584.SS": ("JCET", "packaging_testing"),
    "ASML.AS": ("ASML", "equipment"),
    "AMAT.O": ("Applied Materials", "equipment"),
    "LRCX.O": ("Lam Research", "equipment"),
    "KLAC.O": ("KLA", "equipment"),
    "8035.T": ("Tokyo Electron", "equipment"),
    "ACMR.O": ("ACM Research", "equipment"),
}

# Monetary amounts requested in USD, without a millions/thousands scale.
# Search these codes in Workspace's Data Item Browser if an entitlement
# or field parameter fails. Do not substitute a different definition silently.
METRICS = {
    "revenue_usd": "TR.TotalRevenue",
    "cogs_usd": "TR.CostofRevenueTotal",
    "inventory_usd": "TR.TotalInventory",
    "gross_profit_usd": "TR.GrossProfit",
    "capex_usd": "TR.CapitalExpenditures",
    "ppe_net_usd": "TR.PropertyPlantEquipmentTotalNet",
}

KEYS = ["ric", "fiscal_period_end"]


def params(start: str, end: str) -> dict:
    return {
        "SDate": start,
        "EDate": end,
        "Period": "FQ0",
        "Frq": "FQ",
        "Curn": "USD",
        "Scale": 0,
        "ReportingState": "Orig",
    }


def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if not any(str(c).lower() == "instrument" for c in result.columns):
        if str(result.index.name).lower() == "instrument":
            result = result.reset_index()
    result.columns = [str(c).strip().lower() for c in result.columns]
    return result


def pull_field(ld, rics, name, field, parameters, is_date=False):
    """Fetch a single metric with its own fiscal-period key, not row order."""
    period_field = (
        "TR.ISPeriodEndDate" if is_date else f"{field}.periodenddate"
    )
    calc_field = f"{field}.calcdate"
    requested = [period_field, field] + ([] if is_date else [calc_field])

    try:
        raw = ld.get_data(
            universe=rics,
            fields=requested,
            parameters=parameters,
            header_type=ld.HeaderType.NAME,
        )
    except Exception:
        # A calculation-date suffix is not supported for every data item.
        # Keep the original-report settings; only remove optional metadata.
        if is_date:
            raise
        raw = ld.get_data(
            universe=rics,
            fields=[period_field, field],
            parameters=parameters,
            header_type=ld.HeaderType.NAME,
        )

    raw = normalize_headers(raw)
    required = ["instrument", period_field.lower(), field.lower()]
    absent = [c for c in required if c not in raw.columns]
    if absent:
        raise ValueError(f"Missing columns {absent}; got {list(raw.columns)}")

    result = raw[required].rename(columns={
        "instrument": "ric",
        period_field.lower(): "fiscal_period_end",
        field.lower(): name,
    }).copy()

    result["ric"] = result["ric"].astype(str).str.strip()
    result["fiscal_period_end"] = pd.to_datetime(
        result["fiscal_period_end"], errors="coerce"
    ).dt.normalize()
    result[name] = (
        pd.to_datetime(result[name], errors="coerce").dt.normalize()
        if is_date else pd.to_numeric(result[name], errors="coerce")
    )
    if not is_date:
        result[f"{name}_calc_date"] = (
            pd.to_datetime(raw[calc_field.lower()], errors="coerce").dt.normalize()
            if calc_field.lower() in raw.columns else pd.NaT
        )
    result = result.dropna(subset=KEYS)
    result = result[result["ric"].isin(rics)]
    result = result[result["fiscal_period_end"].between(
        pd.Timestamp(parameters["SDate"]), pd.Timestamp(parameters["EDate"])
    )]
    # Never choose an arbitrary value if conflicting versions were returned.
    result = result.drop_duplicates()
    conflict = result.duplicated(KEYS, keep=False)
    if conflict.any():
        print(f"WARNING: {name}: excluding {conflict.sum()} conflicting rows")
        result = result.loc[~conflict]
    return result


def collect(ld, companies, start, end):
    all_rics = list(companies)
    p = params(start, end)
    master = None
    issues = []
    fields = {**METRICS, "income_statement_announcement_date":
              "TR.ISOriginalAnnouncementDate"}

    for name, field in fields.items():
        print(f"Collecting {name} ({field})")
        pieces = []
        for offset in range(0, len(all_rics), BATCH_SIZE):
            batch = all_rics[offset:offset + BATCH_SIZE]
            try:
                result = pull_field(
                    ld, batch, name, field, p,
                    is_date=(name == "income_statement_announcement_date")
                )
                pieces.append(result)
                missing_rics = set(batch) - set(result.loc[result[name].notna(), "ric"])
                for ric in sorted(missing_rics):
                    issues.append({"ric": ric, "metric": name,
                                   "issue": "No non-null observations returned"})
            except Exception as exc:
                for ric in batch:
                    issues.append({"ric": ric, "metric": name,
                                   "issue": f"Batch request failed: {exc}"})
                print(f"WARNING: {batch}: {exc}")
            time.sleep(0.25)

        if not pieces:
            continue
        series = pd.concat(pieces, ignore_index=True)
        if series.empty:
            continue
        master = (series if master is None else master.merge(
            series, on=KEYS, how="outer", validate="one_to_one"
        ))

    if master is None or master.empty:
        raise RuntimeError("No quarterly records returned; check connection and fields.")

    required = list(fields)
    for name in required:
        if name not in master:
            master[name] = pd.NaT if name.endswith("date") else float("nan")
    if not master[list(METRICS)].notna().any().any():
        raise RuntimeError("No financial values returned; nothing to save.")

    # Gross margin is derived from matched fiscal-quarter amounts.
    master["gross_margin_pct"] = (
        100 * master["gross_profit_usd"] /
        master["revenue_usd"].where(master["revenue_usd"] > 0)
    )
    master["company"] = master["ric"].map(lambda r: companies[r][0])
    master["subsector"] = master["ric"].map(lambda r: companies[r][1])
    master["currency"] = "USD"
    master["reporting_state_requested"] = "Orig"
    first = ["ric", "company", "subsector", "fiscal_period_end",
             "income_statement_announcement_date", "currency", *METRICS,
             "gross_margin_pct", "reporting_state_requested"]
    master = master[first + [c for c in master if c not in first]]
    master = master.sort_values(KEYS).reset_index(drop=True)

    coverage = []
    for ric, (company, subsector) in companies.items():
        group = master[master["ric"] == ric]
        row = {"ric": ric, "company": company, "subsector": subsector,
               "quarters_returned": len(group),
               "first_period": group["fiscal_period_end"].min(),
               "last_period": group["fiscal_period_end"].max()}
        row.update({f"{c}_non_null": int(group[c].notna().sum())
                    for c in [*required, "gross_margin_pct"]})
        coverage.append(row)
    return master, pd.DataFrame(coverage), pd.DataFrame(
        issues, columns=["ric", "metric", "issue"]
    )


def main():
    import lseg.data as ld

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true",
                        help="Test three representative companies on recent history.")
    args = parser.parse_args()
    companies = ({r: COMPANIES[r] for r in
                  ["NVDA.O", "2330.TW", "000660.KS"]}
                 if args.smoke_test else COMPANIES)
    start = "2023-01-01" if args.smoke_test else START
    prefix = "fundamentals_smoke" if args.smoke_test else "fundamentals"

    ld.open_session("desktop.workspace")
    try:
        master, coverage, issues = collect(ld, companies, start, END)
    finally:
        ld.close_session()

    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / f"{prefix}_master.csv", OUT / f"{prefix}_coverage.csv",
             OUT / f"{prefix}_issues.csv"]
    for data, path in zip([master, coverage, issues], paths):
        data.to_csv(path, index=False, date_format="%Y-%m-%d")
        print(f"Saved {len(data):,} rows: {path}")
    print(coverage[["ric", "quarters_returned", "revenue_usd_non_null"]]
          .to_string(index=False))
    print("Before backtesting, verify units, quarterly vs YTD CAPEX, reporting")
    print("vintages and each field's actual release time. Announcement date")
    print("refers to the income statement only; it is NOT a universal availability date.")


if __name__ == "__main__":
    main()
