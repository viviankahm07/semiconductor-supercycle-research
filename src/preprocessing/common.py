"""Shared utilities: logging, validation reporting, safe joins, IO and dates."""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import config

log = logging.getLogger("preprocessing")


class PipelineError(RuntimeError):
    """Raised when a transformation violates a data-integrity requirement."""


# --------------------------------------------------------------------------- #
# Run context: validation issues, row-count ledger, outputs
# --------------------------------------------------------------------------- #
@dataclass
class RunContext:
    dry_run: bool = False
    issues: list[dict] = field(default_factory=list)
    ledger: list[dict] = field(default_factory=list)
    written: list[dict] = field(default_factory=list)
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)

    # Severity: "critical" (integrity violation; pipeline fails at the end of
    # the step), "warning" (needs attention), "info" (documented, expected).
    def issue(self, severity: str, dataset: str, check: str, message: str,
              n: int | None = None, ric: str | None = None) -> None:
        assert severity in {"critical", "warning", "info"}
        self.issues.append({"severity": severity, "dataset": dataset, "check": check,
                            "ric": ric, "n_affected": n, "message": message})
        level = {"critical": logging.ERROR, "warning": logging.WARNING, "info": logging.DEBUG}[severity]
        log.log(level, "[%s] %s/%s%s: %s", severity.upper(), dataset, check,
                f" ({ric})" if ric else "", message)

    def count(self, step: str, dataset: str, rows_in: int | None, rows_out: int, note: str = "") -> None:
        self.ledger.append({"step": step, "dataset": dataset, "rows_in": rows_in,
                            "rows_out": rows_out,
                            "delta": None if rows_in is None else rows_out - rows_in,
                            "note": note})
        log.info("  %-34s %-28s in=%-8s out=%-8s %s", step, dataset,
                 "-" if rows_in is None else rows_in, rows_out, note)

    def criticals(self, dataset: str | None = None) -> list[dict]:
        return [i for i in self.issues if i["severity"] == "critical"
                and (dataset is None or i["dataset"] == dataset)]

    def fail_if_critical(self, dataset: str) -> None:
        crit = self.criticals(dataset)
        if crit:
            msgs = "\n  ".join(f"{c['check']}: {c['message']}" for c in crit)
            raise PipelineError(f"{dataset}: {len(crit)} critical validation failure(s):\n  {msgs}")


# --------------------------------------------------------------------------- #
# Hashing / IO
# --------------------------------------------------------------------------- #
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != ".DS_Store":
            rows.append({"path": str(p.relative_to(config.ROOT)), "bytes": p.stat().st_size,
                         "sha256": sha256(p)})
    return pd.DataFrame(rows, columns=["path", "bytes", "sha256"])


def read_raw_csv(path: Path, **kw) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, **kw)


def write_csv(ctx: RunContext, df: pd.DataFrame, path: Path, kind: str = "") -> None:
    """Atomic, deterministic CSV write. Refuses to write into protected or raw dirs."""
    path = Path(path)
    resolved = path.resolve()
    if config.RAW_DIR.resolve() in resolved.parents:
        raise PipelineError(f"refusing to write into raw data directory: {path}")
    for protected in config.PROTECTED_OUTPUTS:
        if protected.resolve() in resolved.parents:
            raise PipelineError(f"refusing to overwrite protected output: {path}")
    ctx.written.append({"path": str(path.relative_to(config.ROOT)), "rows": len(df),
                        "columns": df.shape[1], "kind": kind})
    if ctx.dry_run:
        log.info("  [dry-run] would write %s (%d rows)", path.relative_to(config.ROOT), len(df))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, date_format="%Y-%m-%d", float_format="%.10g", lineterminator="\n")
    tmp.replace(path)


def sanitize_ric(ric: str) -> str:
    """'000660.KS' -> '000660_KS' (matches organize_fundamentals.py)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", ric).strip("_")


# --------------------------------------------------------------------------- #
# Joins with explicit validation
# --------------------------------------------------------------------------- #
def safe_merge(left: pd.DataFrame, right: pd.DataFrame, *, on, how: str, validate: str,
               name: str, ctx: RunContext | None = None, expect_rows: int | None = None,
               **kw) -> pd.DataFrame:
    """pd.merge with cardinality validation and a row-inflation guard."""
    n_left = len(left)
    try:
        out = left.merge(right, on=on, how=how, validate=validate, **kw)
    except pd.errors.MergeError as exc:
        raise PipelineError(f"{name}: merge cardinality violated ({validate}): {exc}") from exc
    if how == "left" and len(out) != n_left:
        raise PipelineError(f"{name}: left join changed row count {n_left} -> {len(out)}")
    if expect_rows is not None and len(out) != expect_rows:
        raise PipelineError(f"{name}: expected {expect_rows} rows, got {len(out)}")
    if ctx is not None:
        ctx.count(f"merge:{name}", "join", n_left, len(out), f"{how}/{validate}")
    return out


def asof_join(left: pd.DataFrame, right: pd.DataFrame, *, left_on: str, right_on: str,
              by: str, max_age_days: int | None, name: str, ctx: RunContext | None = None,
              suffix_cols: dict | None = None) -> pd.DataFrame:
    """Backward as-of join: for each left row, the latest right row with
    right_on <= left_on (same `by` key). Never looks forward. Rows older than
    max_age_days are not joined. Returns left with right columns appended."""
    if right[[by, right_on]].duplicated().any():
        raise PipelineError(f"{name}: right side has duplicate ({by}, {right_on}) keys")
    if right[right_on].isna().any():
        raise PipelineError(f"{name}: right side has missing as-of dates; filter them first")
    l = left.reset_index(drop=True).copy()
    l["_order"] = np.arange(len(l))
    r = right.copy()
    if suffix_cols:
        r = r.rename(columns=suffix_cols)
        right_on = suffix_cols.get(right_on, right_on)
    l = l.sort_values(left_on, kind="mergesort")
    r = r.sort_values(right_on, kind="mergesort")
    tol = pd.Timedelta(days=max_age_days) if max_age_days is not None else None
    out = pd.merge_asof(l, r, left_on=left_on, right_on=right_on, by=by,
                        direction="backward", allow_exact_matches=True, tolerance=tol)
    out = out.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    if len(out) != len(left):
        raise PipelineError(f"{name}: as-of join changed row count {len(left)} -> {len(out)}")
    future = out[right_on].notna() & (out[right_on] > out[left_on])
    if future.any():
        raise PipelineError(f"{name}: {int(future.sum())} joined rows use future information")
    if ctx is not None:
        ctx.count(f"asof:{name}", "join", len(left), len(out),
                  f"matched={int(out[right_on].notna().sum())} max_age={max_age_days}")
    return out


def assert_unique(ctx: RunContext, df: pd.DataFrame, keys: list[str], dataset: str) -> None:
    dup = df.duplicated(keys, keep=False)
    if dup.any():
        ctx.issue("critical", dataset, "duplicate_primary_key",
                  f"{int(dup.sum())} rows share a primary key {keys}", int(dup.sum()))
    nulls = df[keys].isna().any(axis=1)
    if nulls.any():
        ctx.issue("critical", dataset, "null_primary_key",
                  f"{int(nulls.sum())} rows have a missing key column {keys}", int(nulls.sum()))


# --------------------------------------------------------------------------- #
# Dates and periods
# --------------------------------------------------------------------------- #
def assign_period(dates: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=dates.index, dtype="object")
    for name, (lo, hi) in config.PERIODS.items():
        out[(dates >= lo) & (dates <= hi)] = name
    return out


def nearest_month_end(dates: pd.Series) -> pd.Series:
    """Map 52/53-week fiscal dates to the nearest calendar month end
    (2014-02-01 -> 2014-01-31; 2026-09-03 -> 2026-08-31)."""
    d = pd.to_datetime(dates)
    this_me = d + pd.offsets.MonthEnd(0)
    prev_me = d - pd.offsets.MonthEnd(1)
    use_prev = (d - prev_me) < (this_me - d)
    return this_me.where(~use_prev, prev_me)


def next_session(dates: pd.Series, rics: pd.Series, calendars: dict[str, np.ndarray],
                 strictly_after: bool = True) -> tuple[pd.Series, pd.Series]:
    """First trading session of each company strictly after (or on) a date.

    Uses the company's own observed trading calendar. Outside the observed
    calendar (e.g. before listing) falls back to the next weekday and labels
    the basis so it can be audited."""
    result = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    basis = pd.Series(pd.NA, index=dates.index, dtype="object")
    for ric, idx in dates.groupby(rics).groups.items():
        d = dates.loc[idx]
        cal = calendars.get(ric)
        valid = d.notna()
        if cal is None or len(cal) == 0:
            bd = d[valid] + (pd.offsets.BDay(1) if strictly_after else pd.offsets.BDay(0))
            result.loc[bd.index] = bd
            basis.loc[bd.index] = "weekday_fallback_no_calendar"
            continue
        side = "right" if strictly_after else "left"
        pos = np.searchsorted(cal, d[valid].values.astype("datetime64[ns]"), side=side)
        in_cal = pos < len(cal)
        before_listing = d[valid].values.astype("datetime64[ns]") < cal[0]
        vals = np.where(in_cal, cal[np.minimum(pos, len(cal) - 1)], np.datetime64("NaT"))
        sub = pd.Series(vals, index=d[valid].index)
        b = pd.Series(np.where(before_listing, "next_trading_session_after_prelisting_date",
                               "next_trading_session"), index=d[valid].index, dtype="object")
        # Beyond the end of the observed calendar: weekday fallback.
        beyond = ~in_cal
        if beyond.any():
            fb = d[valid][beyond] + (pd.offsets.BDay(1) if strictly_after else pd.offsets.BDay(0))
            sub[beyond] = fb.values
            b[beyond] = "weekday_fallback_after_calendar_end"
        result.loc[sub.index] = sub.values
        basis.loc[b.index] = b.values
    return result, basis


def month_ends(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="ME")
