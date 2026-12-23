"""Audit LSEG I/B/E/S historical estimate coverage; read-only smoke test.

Run from the project root:
    python3 src/scripts/test_expectations.py

Or from src/scripts/:
    python3 test_expectations.py

Tests monthly historical estimates in 2014 and 2024. Prints diagnostics only.
A successful request is not by itself proof of point-in-time integrity.
"""
from __future__ import annotations

import time
import pandas as pd

RICS = [
    "MSFT.O",    # hyperscaler
    "NVDA.O",    # chip designer
    "000660.KS", # memory
    "2330.TW",   # foundry
    "AMKR.O",    # packaging/testing
    "600584.SS", # China
    "8035.T",   # equipment, Japan
    "ASML.O",   # equipment, US-listed
]

WINDOWS = {
    "2014": ("2014-01-01", "2014-06-30"),
    "2024": ("2024-01-01", "2024-06-30"),
}

# Gross-margin and auxiliary field codes are probes: verify in DIB if rejected.
# Annual CAPEX estimates may be much more widely covered than quarterly ones.
FIELDS = {
    "Revenue": "TR.RevenueMean",
    "EPS": "TR.EPSMean",
    "CAPEX": "TR.CAPEXMean",
    "Gross margin": "TR.GrossMarginMean",
    "Gross profit (alternative probe)": "TR.GrossProfitMean",
    "Revenue dispersion": "TR.RevenueStdDev",
    "EPS dispersion": "TR.EPSStdDev",
    "Revenue analysts": "TR.RevenueNumOfEst",
    "EPS analysts": "TR.EPSNumOfEst",
}
HORIZONS = ["FQ1", "FQ2", "FY1"]


def request(ld, field, horizon, start, end, rics=RICS, freq="M"):
    # Put the period inside each field, including the metadata fields.
    item = f"{field}(Period={horizon})"
    raw = ld.get_data(
        universe=rics,
        fields=[f"{item}.calcdate", f"{item}.periodenddate", item],
        parameters={"SDate": start, "EDate": end, "Frq": freq},
        header_type=ld.HeaderType.NAME,
    )
    # The API can return headers with or without the field parameters.
    raw = raw.copy()
    if str(raw.index.name).lower() == "instrument" and not any(
        str(c).lower() == "instrument" for c in raw.columns
    ):
        raw = raw.reset_index()
    raw.columns = [
        str(c).strip().lower().replace(f"(period={horizon.lower()})", "")
        for c in raw.columns
    ]
    base = field.lower()
    required = ["instrument", f"{base}.calcdate", f"{base}.periodenddate", base]
    if not all(c in raw.columns for c in required):
        raise ValueError(f"Missing expected value/date columns; got {list(raw.columns)}")

    result = raw[required].copy()
    result.columns = ["ric", "as_of_date", "target_period_end", "estimate"]
    for col in ["as_of_date", "target_period_end"]:
        result[col] = pd.to_datetime(result[col], errors="coerce").dt.normalize()
    result["estimate"] = pd.to_numeric(result["estimate"], errors="coerce")
    return result


def audit(ld):
    coverage = []
    examples = []
    replay = None
    for window, (start, end) in WINDOWS.items():
        for label, field in FIELDS.items():
            for horizon in HORIZONS:
                print(f"Testing {window} {horizon} {field}", flush=True)
                row = {"window": window, "horizon": horizon, "field": field}
                try:
                    df = request(ld, field, horizon, start, end)
                    has_value = df.estimate.notna()
                    full = df.loc[has_value & df.as_of_date.notna() &
                                  df.target_period_end.notna()].copy()
                    in_range = full.as_of_date.between(pd.Timestamp(start), pd.Timestamp(end))
                    valid = full.loc[in_range].drop_duplicates()
                    row.update({ric: int((valid.ric == ric).sum()) for ric in RICS})
                    row["missing_dates"] = int(has_value.sum() - len(full))
                    row["outside_window"] = int((~in_range).sum())
                    row["duplicate_keys"] = int(valid.duplicated(
                        ["ric", "as_of_date", "target_period_end"], keep=False
                    ).sum())
                    row["status"] = "OK" if len(valid) else "NO COMPLETE OBSERVATIONS"
                    # A target period may have ended but not yet been reported.
                    # Do not reject it merely because it precedes the snapshot.
                    if not valid.empty and window == "2014" and horizon in ["FQ1", "FY1"]:
                        sample = valid.loc[valid.ric == "NVDA.O"]
                        if sample.empty:
                            sample = valid.loc[valid.ric == valid.ric.iloc[0]]
                        sample = sample.sort_values("as_of_date")
                        examples.append(sample.head(6).assign(field=field, horizon=horizon))
                    if field == "TR.RevenueMean" and horizon == "FQ1" and window == "2014":
                        sample = valid.loc[valid.ric == "NVDA.O"].sort_values("as_of_date")
                        if not sample.empty:
                            replay = sample.iloc[0]
                except Exception as exc:
                    row.update({ric: 0 for ric in RICS})
                    row["status"] = f"ERROR: {exc}"
                coverage.append(row)
                time.sleep(0.2)

    print("\n=== COVERAGE: complete observations per company ===")
    print(pd.DataFrame(coverage).to_string(index=False))
    if examples:
        print("\n=== SAMPLE HISTORICAL ESTIMATES (2014) ===")
        print(pd.concat(examples, ignore_index=True).to_string(index=False))

    # Independently request one historical day and compare to the series.
    # Agreement is a useful diagnostic, not proof that the series is unrevised.
    print("\n=== POINT-IN-TIME REPLAY CHECK ===")
    if replay is not None:
        day = replay.as_of_date.strftime("%Y-%m-%d")
        try:
            single = request(ld, "TR.RevenueMean", "FQ1", day, day,
                             rics=["NVDA.O"], freq="D")
            matched = single.loc[
                single.as_of_date.eq(replay.as_of_date) &
                single.target_period_end.eq(replay.target_period_end)
            ]
            print(f"Original monthly snapshot: {replay.to_dict()}")
            print("Independent daily snapshot:")
            print(single.to_string(index=False))
            if len(matched) == 1 and pd.notna(matched.estimate.iloc[0]):
                a, b = float(replay.estimate), float(matched.estimate.iloc[0])
                print("MATCH" if abs(a - b) <= max(1e-8, 1e-8 * abs(a))
                      else "MISMATCH: investigate sampling and units")
            else:
                print("INCONCLUSIVE: no unique matching date and target")
        except Exception as exc:
            print(f"INCONCLUSIVE: {exc}")
    else:
        print("SKIPPED: no usable 2014 NVIDIA revenue estimate")

    print("\n=== I/B/E/S ACTUALS TEST (2024) ===")
    for field in ["TR.RevenueActValue", "TR.EPSActValue"]:
        try:
            item = f"{field}(Period=FQ0)"
            actuals = ld.get_data(
                universe=RICS,
                fields=[f"{item}.periodenddate", f"{item}.announcedate", item],
                parameters={"SDate": "2024-01-01", "EDate": "2024-12-31", "Frq": "FQ"},
            )
            print(f"\n{field}:")
            print(actuals.head(12).to_string(index=False))
            if "Instrument" in actuals.columns:
                print(actuals.groupby("Instrument").count().to_string())
        except Exception as exc:
            print(f"ERROR {field}: {exc}")

    print("\nReview coverage, dates, duplicates, units, and estimate definitions in DIB.")
    print("Do not treat missing estimates as zero or compare unlike target periods.")


def main():
    import lseg.data as ld
    ld.open_session("desktop.workspace")
    try:
        audit(ld)
    finally:
        ld.close_session()


if __name__ == "__main__":
    main()
