import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

logging.getLogger("signal_engineering").setLevel(logging.ERROR)


def make_quarterly(rows: list[dict], ric: str = "TEST.O") -> pd.DataFrame:
    """Synthetic quarterly fundamentals panel with the columns the signal code reads.

    Each row needs fiscal_year, fiscal_quarter, fiscal_period_end; everything else
    defaults to a well-behaved value."""
    out = []
    for r in rows:
        fpe = pd.Timestamp(r["fiscal_period_end"])
        d = {
            "ric": ric, "company": "Test Co", "subsector": "chip_design",
            "fiscal_period_end": fpe, "nominal_period_end": fpe + pd.offsets.MonthEnd(0),
            "fiscal_year": r["fiscal_year"], "fiscal_quarter": r["fiscal_quarter"],
            "is_available_date": fpe + pd.Timedelta(days=30), "bs_cf_available_date": fpe + pd.Timedelta(days=46),
            "pit_eligible": True, "revenue_usd": 1e9, "cogs_usd": 5e8, "inventory_usd": 2e8, "ppe_net_usd": 3e9,
            "capex_period_usd": 1e8, "capex_period_months": 3.0, "capex_derivation": "ytd_difference",
            "capex_period_negative_flag": False, "capex_reporting_cadence": "quarterly",
        }
        d.update({k: v for k, v in r.items() if k not in ("fiscal_period_end",)})
        for c in ("is_available_date", "bs_cf_available_date"):
            d[c] = pd.Timestamp(d[c]) if d[c] is not None and not pd.isna(d[c]) else pd.NaT
        d["gross_profit_usd"] = d["revenue_usd"] - d["cogs_usd"] if pd.notna(d["revenue_usd"]) else float("nan")
        ok = pd.notna(d["revenue_usd"]) and d["revenue_usd"] != 0
        d["gross_margin_pct"] = 100 * d["gross_profit_usd"] / d["revenue_usd"] if ok else float("nan")
        out.append(d)
    return pd.DataFrame(out)


def calendar_quarters(n: int, start_year: int = 2014, **cols) -> list[dict]:
    """n consecutive calendar fiscal quarters (FYE December). Extra kwargs are
    per-row lists or scalars."""
    rows = []
    for i in range(n):
        y, q = start_year + i // 4, i % 4 + 1
        r = {"fiscal_year": y, "fiscal_quarter": q,
             "fiscal_period_end": pd.Timestamp(year=y, month=3 * q, day=1) + pd.offsets.MonthEnd(0)}
        for k, v in cols.items():
            r[k] = v[i] if isinstance(v, (list, tuple)) else v
        rows.append(r)
    return rows


@pytest.fixture(scope="session")
def real_run():
    """Full computation on the processed data, in memory (nothing written)."""
    from signal_engineering import config, validation
    from signal_engineering.common import Issues, hash_tree, load_inputs
    from signal_engineering.run_company_signals import compute

    missing = [p for p in config.INPUTS.values() if not p.exists()]
    if missing:
        pytest.skip(f"processed data not available (licensed data): {len(missing)} input file(s) missing")
    before = {**hash_tree(config.RAW_DIR), **hash_tree(config.PROCESSED_DIR)}
    data = load_inputs()
    issues = Issues()
    res = compute(data, issues)
    validation.run_checks(res["quarterly"], res["monthly"], data["monthly"], res["n_fiscal_rows"], issues)
    after = {**hash_tree(config.RAW_DIR), **hash_tree(config.PROCESSED_DIR)}
    return {"data": data, "res": res, "issues": issues, "hashes": (before, after)}
