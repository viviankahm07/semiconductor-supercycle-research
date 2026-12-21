"""Organize raw Refinitiv fundamentals into company-level and period-level datasets.

Reads   data/raw/fundamentals_master.csv   (never modified)
Writes  data/processed/fundamentals/
            full_history/companies/<subsector>/<RIC>.csv
            {initialization,analysis,testing}/master.csv
            {initialization,analysis,testing}/companies/<subsector>/<RIC>.csv

Periods are assigned by the calendar year of ``fiscal_period_end``:
    initialization  2014        (seed for YoY growth)
    analysis        2015-2021   (signal exploration, lead-lag, modelling)
    testing         2022-2026   (out-of-sample forecasting, IC/IR, backtests)

This is pure reorganization: no imputation, filling, normalization or feature
engineering. Values are read and written as text so they round-trip exactly.

NOTE: these fiscal-period splits are for data organization only. Signal
engineering and backtests must key on data-availability dates
(income_statement_announcement_date / *_calc_date) to avoid look-ahead bias,
and rolling / YoY features should be computed on full_history so that the
first quarters of a period can see the preceding quarters.

The output directory is rebuilt from scratch on every run, so rerun this
script whenever the raw dataset is re-pulled.

Usage:
    python src/preprocessing/organize_fundamentals.py
"""

from __future__ import annotations

import hashlib
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "fundamentals_master.csv"
COVERAGE_PATH = ROOT / "data" / "raw" / "fundamentals_coverage.csv"
OUT_DIR = ROOT / "data" / "processed" / "fundamentals"

PERIODS = {  # name -> inclusive (first_year, last_year)
    "initialization": (2014, 2014),
    "analysis": (2015, 2021),
    "testing": (2022, 2026),
}
SUBSECTORS = [
    "end_market_demand",
    "chip_design",
    "memory",
    "foundries",
    "packaging_testing",
    "equipment",
]
EXPECTED_COMPANIES = 23
KEY = ["ric", "fiscal_period_end"]
METRICS = [
    "revenue_usd",
    "cogs_usd",
    "inventory_usd",
    "gross_profit_usd",
    "capex_usd",
    "ppe_net_usd",
    "gross_margin_pct",
]
DATE_COLS = ["fiscal_period_end", "income_statement_announcement_date"]
MAX_REPORTING_LAG_DAYS = 120  # announcements later than this are flagged, not dropped


class ValidationError(RuntimeError):
    pass


def sanitize_ric(ric: str) -> str:
    """'000660.KS' -> '000660_KS' (safe on every filesystem)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", ric).strip("_")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_master(path: Path) -> pd.DataFrame:
    # Every column as text; only empty cells count as missing. This keeps
    # numbers and dates byte-identical when written back out.
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def assign_period(year: int) -> str | None:
    for name, (lo, hi) in PERIODS.items():
        if lo <= year <= hi:
            return name
    return None


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def check_structure(df: pd.DataFrame) -> list[str]:
    """Hard errors: anything that would make the split wrong or lossy."""
    errors = []
    missing_cols = [c for c in ["ric", "company", "subsector", *DATE_COLS] if c not in df]
    if missing_cols:
        return [f"missing required columns: {missing_cols}"]

    if df["fiscal_period_end"].isna().any():
        errors.append(f"{df['fiscal_period_end'].isna().sum()} rows have no fiscal_period_end")

    bad_dates = df["fiscal_period_end"].notna() & df["_fpe"].isna()
    if bad_dates.any():
        errors.append(f"unparseable fiscal_period_end: {df.loc[bad_dates, 'fiscal_period_end'].unique().tolist()}")

    dupes = df[df.duplicated(KEY, keep=False)]
    if not dupes.empty:
        errors.append(f"{len(dupes)} duplicate company-period rows:\n{dupes[KEY].to_string()}")

    out_of_range = df["_fpe"].notna() & df["_period"].isna()
    if out_of_range.any():
        errors.append(
            "fiscal_period_end outside every period window: "
            f"{df.loc[out_of_range, KEY].to_dict('records')}"
        )

    unknown = sorted(set(df["subsector"].dropna()) - set(SUBSECTORS))
    if unknown:
        errors.append(f"unknown subsectors: {unknown}")

    for col in ["company", "subsector"]:
        multi = df.groupby("ric")[col].nunique()
        if (multi > 1).any():
            errors.append(f"RICs mapped to more than one {col}: {multi[multi > 1].index.tolist()}")

    stems = df.drop_duplicates("ric")["ric"].map(sanitize_ric)
    if stems.duplicated().any():
        errors.append(f"RICs collide after sanitizing: {stems[stems.duplicated(keep=False)].tolist()}")
    return errors


def check_dates(df: pd.DataFrame) -> list[str]:
    """Soft warnings: suspicious but legitimate-looking data is kept as is."""
    warnings = []
    today = pd.Timestamp.today().normalize()
    calc_cols = [c for c in df.columns if c.endswith("_calc_date")]

    for col in ["income_statement_announcement_date", *calc_cols]:
        parsed = pd.to_datetime(df[col], errors="coerce")
        unparseable = df[col].notna() & parsed.isna()
        if unparseable.any():
            warnings.append(f"{col}: {unparseable.sum()} unparseable values")
        early = parsed < df["_fpe"]
        for _, r in df[early].iterrows():
            warnings.append(f"{r.ric} {r.fiscal_period_end}: {col} {r[col]} precedes period end")
        future = parsed > today
        for _, r in df[future].iterrows():
            warnings.append(f"{r.ric} {r.fiscal_period_end}: {col} {r[col]} is in the future")

    future_fpe = df["_fpe"] > today
    for _, r in df[future_fpe].iterrows():
        warnings.append(f"{r.ric}: fiscal_period_end {r.fiscal_period_end} is in the future")

    ann = pd.to_datetime(df["income_statement_announcement_date"], errors="coerce")
    lag = (ann - df["_fpe"]).dt.days
    for _, r in df[lag > MAX_REPORTING_LAG_DAYS].iterrows():
        warnings.append(
            f"{r.ric} {r.fiscal_period_end}: announced {r.income_statement_announcement_date} "
            f"({int((pd.Timestamp(r.income_statement_announcement_date) - r._fpe).days)} days after period end)"
        )
    for _, r in df[df["income_statement_announcement_date"].isna()].iterrows():
        warnings.append(f"{r.ric} {r.fiscal_period_end}: no announcement date")

    # Gaps of more than one quarter inside a company's own history.
    for ric, g in df.sort_values("_fpe").groupby("ric"):
        gaps = g["_fpe"].diff().dt.days
        for idx in g.index[gaps > 120]:
            prev = g["_fpe"].shift().loc[idx]
            warnings.append(
                f"{ric}: gap of {int(gaps.loc[idx])} days between "
                f"{prev.date()} and {g.loc[idx, 'fiscal_period_end']}"
            )
    return warnings


def check_coverage(df: pd.DataFrame) -> list[str]:
    """Cross-check against the collector's coverage report, if present."""
    warnings = []
    n = df["ric"].nunique()
    if n != EXPECTED_COMPANIES:
        warnings.append(f"expected {EXPECTED_COMPANIES} companies, found {n}")
    if not COVERAGE_PATH.exists():
        return warnings
    cov = pd.read_csv(COVERAGE_PATH).set_index("ric")
    counts = df.groupby("ric").size()
    for ric in sorted(set(cov.index) | set(counts.index)):
        expected = cov["quarters_returned"].get(ric)
        actual = counts.get(ric, 0)
        if expected != actual:
            warnings.append(f"{ric}: {actual} rows in master vs {expected} in fundamentals_coverage.csv")
    last = df.groupby("ric")["_fpe"].max()
    stale = last[last < last.max() - pd.Timedelta(days=365)]
    for ric, d in stale.items():
        warnings.append(f"{ric}: history ends {d.date()}, well before the rest of the panel (stale/delisted RIC?)")
    return warnings


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def write_company_files(df: pd.DataFrame, companies_dir: Path, cols: list[str]) -> dict[str, int]:
    counts = {}
    for ric, g in df.groupby("ric", sort=True):
        subsector = g["subsector"].iloc[0]
        path = companies_dir / subsector / f"{sanitize_ric(ric)}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        g.sort_values("_fpe")[cols].to_csv(path, index=False)
        counts[ric] = len(g)
    return counts


def build(df: pd.DataFrame, cols: list[str], out_dir: Path) -> None:
    write_company_files(df, out_dir / "full_history" / "companies", cols)
    for subsector in SUBSECTORS:  # keep all six folders, even if one is empty
        (out_dir / "full_history" / "companies" / subsector).mkdir(parents=True, exist_ok=True)

    for period in PERIODS:
        part = df[df["_period"] == period].sort_values(["ric", "_fpe"])
        period_dir = out_dir / period
        period_dir.mkdir(parents=True, exist_ok=True)
        part[cols].to_csv(period_dir / "master.csv", index=False)
        write_company_files(part, period_dir / "companies", cols)


def verify_outputs(df: pd.DataFrame, cols: list[str], out_dir: Path) -> list[str]:
    """Re-read everything written and confirm it reconstructs the master exactly."""
    errors = []
    canon = lambda d: d[cols].sort_values(KEY).reset_index(drop=True)  # noqa: E731
    expected = canon(df)

    period_frames = {p: load_master(out_dir / p / "master.csv") for p in PERIODS}
    stacked = pd.concat(period_frames.values(), ignore_index=True)
    if len(stacked) != len(df):
        errors.append(f"period masters hold {len(stacked)} rows, raw master holds {len(df)}")
    if not canon(stacked).equals(expected):
        errors.append("period masters do not reconstruct the raw master exactly")

    keys = {p: set(map(tuple, f[KEY].values)) for p, f in period_frames.items()}
    names = list(PERIODS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if keys[a] & keys[b]:
                errors.append(f"{len(keys[a] & keys[b])} rows appear in both {a} and {b}")

    for p, f in period_frames.items():
        years = pd.to_datetime(f["fiscal_period_end"]).dt.year
        lo, hi = PERIODS[p]
        if len(f) and not years.between(lo, hi).all():
            errors.append(f"{p}/master.csv contains years outside {lo}-{hi}")

    for scope in ["full_history", *PERIODS]:
        files = sorted((out_dir / scope / "companies").rglob("*.csv"))
        frames = [load_master(f) for f in files]
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
        target = expected if scope == "full_history" else canon(period_frames[scope])
        if not canon(combined).equals(target):
            errors.append(f"{scope}: company files do not match their master")
        for f, frame in zip(files, frames):
            fpe = pd.to_datetime(frame["fiscal_period_end"])
            if not fpe.is_monotonic_increasing or frame["ric"].nunique() != 1:
                errors.append(f"{f.relative_to(out_dir)} is unsorted or mixes companies")
            if f.parent.name != frame["subsector"].iloc[0]:
                errors.append(f"{f.relative_to(out_dir)} is in the wrong subsector folder")
    return errors


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def print_summary(df: pd.DataFrame, warnings: list[str]) -> None:
    order = list(PERIODS)

    section("Observations per period")
    per = df["_period"].value_counts().reindex(order, fill_value=0)
    for p in order:
        lo, hi = PERIODS[p]
        span = f"{lo}" if lo == hi else f"{lo}-{hi}"
        print(f"  {p:<15} {span:<10} {per[p]:>5}")
    print(f"  {'total':<26} {per.sum():>5}   (raw master: {len(df)})")

    section("Companies per subsector")
    subs = df.drop_duplicates("ric").groupby("subsector")["ric"].apply(sorted)
    for s in SUBSECTORS:
        rics = subs.get(s, [])
        print(f"  {s:<18} {len(rics):>2}   {', '.join(rics)}")
    print(f"  {'total':<18} {df['ric'].nunique():>2}")

    section("Observations per company per period")
    table = (
        df.pivot_table(index=["subsector", "ric"], columns="_period", values="fiscal_period_end",
                       aggfunc="count", fill_value=0)
        .reindex(columns=order, fill_value=0)
        .reindex(SUBSECTORS, level=0)
    )
    table["total"] = table.sum(axis=1)
    span = df.groupby("ric")["_fpe"].agg(["min", "max"])
    table["first"] = table.index.get_level_values("ric").map(lambda r: span.loc[r, "min"].date())
    table["last"] = table.index.get_level_values("ric").map(lambda r: span.loc[r, "max"].date())
    print(table.to_string())

    section("Missing values per metric")
    present = [m for m in METRICS if m in df]
    miss = pd.DataFrame({"missing": df[present].isna().sum(), "pct": df[present].isna().mean() * 100})
    print(miss.to_string(float_format=lambda x: f"{x:.1f}"))
    print("\n  By company (metrics with any gap):")
    by_co = df.groupby("ric")[present].apply(lambda g: g.isna().sum())
    by_co = by_co.loc[by_co.sum(axis=1) > 0, by_co.sum() > 0]
    print(by_co.to_string() if not by_co.empty else "  none")

    section("Duplicates and unexpected dates")
    print("  Duplicate company-period rows: 0")
    if warnings:
        for w in warnings:
            print(f"  WARNING  {w}")
    else:
        print("  No date anomalies found.")


# --------------------------------------------------------------------------- #
def main() -> int:
    if not RAW_PATH.exists():
        print(f"raw dataset not found: {RAW_PATH}", file=sys.stderr)
        return 1
    raw_hash = sha256(RAW_PATH)

    df = load_master(RAW_PATH)
    cols = list(df.columns)  # output keeps exactly the raw columns, in order
    df["_fpe"] = pd.to_datetime(df["fiscal_period_end"], format="%Y-%m-%d", errors="coerce")
    df["_period"] = df["_fpe"].dt.year.map(lambda y: assign_period(int(y)) if pd.notna(y) else None)

    errors = check_structure(df)
    if errors:
        print("Validation failed; nothing written:", *errors, sep="\n  ", file=sys.stderr)
        return 1
    warnings = check_coverage(df) + check_dates(df)

    # Build into a scratch folder, then swap it in, so a failed run never
    # leaves a half-written output tree and stale files never linger.
    tmp_dir = OUT_DIR.with_name(OUT_DIR.name + ".tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    build(df, cols, tmp_dir)

    errors = verify_outputs(df, cols, tmp_dir)
    if sha256(RAW_PATH) != raw_hash:
        errors.append("raw dataset changed during the run")
    if errors:
        print("Output verification failed; previous output left in place:", *errors,
              sep="\n  ", file=sys.stderr)
        return 1

    shutil.rmtree(OUT_DIR, ignore_errors=True)
    tmp_dir.rename(OUT_DIR)

    print_summary(df, warnings)
    section("Result")
    n_files = len(list(OUT_DIR.rglob("*.csv")))
    print(f"  All checks passed. Wrote {n_files} CSV files to {OUT_DIR.relative_to(ROOT)}/")
    print("  Raw dataset unchanged (sha256 verified).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
