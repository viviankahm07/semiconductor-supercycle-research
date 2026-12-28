"""Shared utilities for company-level signal engineering.

* Issues: validation / data-quality log (severity, check, signal, company).
* load_inputs: read the processed datasets with parsed dates (read-only).
* QFrame: native quarterly frame whose lags are resolved by FISCAL IDENTIFIERS
  (fiscal_year, fiscal_quarter), never by shifting rows, so a missing quarter
  produces a missing lag instead of silently comparing non-adjacent periods.
* safe_div / growth: ratio helpers with explicit zero, negative and near-zero
  denominator handling.
* combine_availability: a signal is available on the LATEST availability date
  of all of its inputs; an input with an unknown availability makes the
  signal's availability unknown.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from signal_engineering import config

log = logging.getLogger("signal_engineering")

FLAG_SEP = "|"


class SignalError(RuntimeError):
    """Raised when a calculation would violate an integrity requirement."""


# --------------------------------------------------------------------------- #
# Issues
# --------------------------------------------------------------------------- #
@dataclass
class Issues:
    rows: list[dict] = field(default_factory=list)

    def add(self, severity: str, check: str, message: str, *, signal: str | None = None,
            ric: str | None = None, first_date=None, last_date=None, n: int | None = None) -> None:
        assert severity in {"critical", "warning", "info"}, severity
        self.rows.append({"severity": severity, "check": check, "signal": signal, "ric": ric,
                          "n_affected": n, "first_date": first_date, "last_date": last_date,
                          "message": message})
        lvl = {"critical": logging.ERROR, "warning": logging.WARNING, "info": logging.DEBUG}[severity]
        log.log(lvl, "[%s] %s%s%s: %s", severity.upper(), check, f" {signal}" if signal else "",
                f" ({ric})" if ric else "", message)

    def criticals(self) -> list[dict]:
        return [r for r in self.rows if r["severity"] == "critical"]

    def frame(self) -> pd.DataFrame:
        cols = ["severity", "check", "signal", "ric", "n_affected", "first_date", "last_date", "message"]
        df = pd.DataFrame(self.rows, columns=cols)
        order = {"critical": 0, "warning": 1, "info": 2}
        df["_o"] = df["severity"].map(order)
        df = df.sort_values(["_o", "check", "signal", "ric"], kind="mergesort", na_position="first")
        return df.drop(columns="_o").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
DATE_COLS = {
    "quarterly": ["fiscal_period_end", "nominal_period_end", "income_statement_announcement_date",
                  "is_available_date", "bs_cf_available_date"],
    "monthly": ["month_end", "first_price_date", "market_date", "fx_date", "pe_available_date", "pe_date",
                "is_fiscal_period_end", "is_announcement_date", "is_available_date", "bscf_fiscal_period_end",
                "bscf_available_date", "expectations_as_of_date"],
    "daily": ["date", "prev_price_date"],
    "expectations": ["as_of_date", "available_date", "target_period_end", "target_report_date"],
    "ibes_actuals": ["target_period_end", "report_datetime", "report_date", "available_date"],
    "companies": ["first_market_date", "last_market_date", "first_price_date", "last_price_date"],
    "historical_pe": ["date", "available_date"],
    "fx": ["date"],
}
BOOL_COLS = {
    "quarterly": ["pit_eligible", "capex_period_negative_flag"],
    "monthly": ["is_listed", "eligible_for_market_analysis", "eligible_for_fundamental_analysis",
                "is_stale_flag", "bscf_stale_flag"],
    "daily": ["is_trading_observation", "has_price", "has_total_return", "trading_gap_flag"],
    "expectations": ["post_announcement_flag", "stddev_unreliable_flag", "abrupt_scale_change_flag",
                     "target_period_ended_flag", "unexpected_value_flag", "target_regression_flag"],
    "historical_pe": ["repeated_value_flag", "extreme_pe_flag"],
    "fx": ["valid_quote"],
}


def _to_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.map({True: True, False: False, "True": True, "False": False}).eq(True)


def load_inputs(paths: dict[str, Path] | None = None) -> dict[str, pd.DataFrame]:
    paths = paths or config.INPUTS
    out = {}
    for name, path in paths.items():
        df = pd.read_csv(path, low_memory=False)
        for c in DATE_COLS.get(name, []):
            if c in df:
                df[c] = pd.to_datetime(df[c], errors="raise")
        for c in BOOL_COLS.get(name, []):
            if c in df:
                df[c] = _to_bool(df[c])
        out[name] = df
        log.info("  loaded %-14s %7d rows x %3d cols  %s", name, len(df), df.shape[1],
                 path.relative_to(config.ROOT))
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(config.ROOT)): sha256(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != ".DS_Store"}


def write_csv(df: pd.DataFrame, path: Path, dry_run: bool, write_root: Path | None = None) -> None:
    """Atomic deterministic write; refuses any path outside ``write_root``
    (default data/signals/company_level)."""
    path = Path(path).resolve()
    root = Path(write_root or config.WRITE_ROOT)
    if root.resolve() not in path.parents:
        raise SignalError(f"refusing to write outside {root}: {path}")
    if dry_run:
        log.info("  [dry-run] would write %s (%d rows x %d cols)", path.relative_to(config.ROOT), *df.shape)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, date_format="%Y-%m-%d", float_format="%.10g", lineterminator="\n")
    tmp.replace(path)
    log.info("  wrote %s (%d rows x %d cols)", path.relative_to(config.ROOT), *df.shape)


# --------------------------------------------------------------------------- #
# Periods
# --------------------------------------------------------------------------- #
def assign_period(dates: pd.Series) -> pd.Series:
    """Research period of a date; 'unassigned' when the date is unknown or outside all periods."""
    d = pd.to_datetime(dates)
    out = pd.Series("unassigned", index=d.index, dtype="object")
    for name, (lo, hi) in config.PERIODS.items():
        out[(d >= lo) & (d <= hi)] = name
    return out


def month_shift(dates: pd.Series, months: int) -> pd.Series:
    """Calendar month-end `months` earlier (negative = later). 2024-02-29, 12 -> 2023-02-28."""
    d = pd.to_datetime(dates)
    return (d - pd.DateOffset(months=months)) + pd.offsets.MonthEnd(0)


# --------------------------------------------------------------------------- #
# Flags
# --------------------------------------------------------------------------- #
def empty_flags(index) -> pd.Series:
    return pd.Series("", index=index, dtype="object")


def add_flag(flags: pd.Series, mask, code: str) -> pd.Series:
    mask = pd.Series(mask, index=flags.index).eq(True)
    if not mask.any():
        return flags
    out = flags.copy()
    cur = out[mask]
    out[mask] = np.where(cur == "", code, cur + FLAG_SEP + code)
    return out


def tag_flags(flags: pd.Series, name) -> pd.Series:
    """Prefix every code with its signal name: 'a|b' -> 'sig:a|sig:b'. `name` may be a Series."""
    nm = name if isinstance(name, pd.Series) else pd.Series(name, index=flags.index)
    out = [FLAG_SEP.join(f"{n}:{c}" for c in f.split(FLAG_SEP)) if f else ""
           for f, n in zip(flags.fillna(""), nm)]
    return pd.Series(out, index=flags.index, dtype="object")


def merge_flags(*flag_series: pd.Series) -> pd.Series:
    """Union of flag codes (order preserved, no duplicates)."""
    idx = flag_series[0].index
    parts = [s.reindex(idx).fillna("") for s in flag_series]

    def _join(vals):
        seen = []
        for v in vals:
            for code in (v.split(FLAG_SEP) if v else []):
                if code not in seen:
                    seen.append(code)
        return FLAG_SEP.join(seen)

    return pd.Series([_join(v) for v in zip(*parts)], index=idx, dtype="object")


# --------------------------------------------------------------------------- #
# Ratios
# --------------------------------------------------------------------------- #
def safe_div(num: pd.Series, den: pd.Series, *, abs_denominator: bool = False,
             require_positive: bool = True, near_zero=None) -> tuple[pd.Series, pd.Series]:
    """num / den with explicit denominator rules.

    * missing numerator or denominator -> missing (no flag: ordinary missing input)
    * den == 0                        -> missing, flag ``zero_denominator``
    * den < 0 and require_positive    -> missing, flag ``negative_denominator``
      (growth of a negative base is not interpretable; formulas that divide by
      |.| are called with abs_denominator=True and require_positive=False)
    * near_zero (bool mask or float threshold on |den|) -> value KEPT, flag
      ``near_zero_denominator``
    * non-finite results              -> missing, flag ``non_finite_result``
    """
    num = pd.to_numeric(num, errors="coerce").astype(float)
    den = pd.to_numeric(den, errors="coerce").astype(float)
    flags = empty_flags(num.index)
    zero = den == 0
    neg = (den < 0) if require_positive else pd.Series(False, index=den.index)
    if near_zero is None:
        nz = pd.Series(False, index=den.index)
    elif isinstance(near_zero, (int, float)):
        nz = (den.abs() < float(near_zero)) & ~zero
    else:
        nz = pd.Series(near_zero, index=den.index).eq(True) & ~zero
    d = den.abs() if abs_denominator else den
    with np.errstate(divide="ignore", invalid="ignore"):
        val = num / d
    bad = zero | neg | num.isna() | den.isna()
    val = val.mask(bad)
    nonfinite = val.notna() & ~np.isfinite(val)
    val = val.mask(nonfinite)
    flags = add_flag(flags, zero & num.notna(), "zero_denominator")
    flags = add_flag(flags, neg & num.notna(), "negative_denominator")
    flags = add_flag(flags, nz & num.notna() & ~neg, "near_zero_denominator")
    flags = add_flag(flags, nonfinite, "non_finite_result")
    return val, flags


def growth(cur: pd.Series, base: pd.Series, *, near_zero=None) -> tuple[pd.Series, pd.Series]:
    """g = X_t / X_{t-k} - 1 (base must be strictly positive)."""
    ratio, flags = safe_div(cur, base, near_zero=near_zero)
    return ratio - 1.0, flags


def relative_change(cur: pd.Series, prev: pd.Series, *, near_zero=None) -> tuple[pd.Series, pd.Series]:
    """(E_m - E_{m-1}) / |E_{m-1}| (sign-safe)."""
    return safe_div(cur - prev, prev, abs_denominator=True, require_positive=False, near_zero=near_zero)


# --------------------------------------------------------------------------- #
# Availability
# --------------------------------------------------------------------------- #
def combine_availability(*items: tuple[pd.Series, pd.Series]) -> pd.Series:
    """Latest availability date across inputs.

    Each item is (availability_dates, input_exists). Inputs that do not exist
    (lag period absent) are ignored: the signal value is then missing, and the
    fact that it is missing is known from the remaining inputs' dates. An
    existing input with an UNKNOWN (NaT) availability makes the result NaT,
    so the signal never enters a point-in-time panel."""
    idx = items[0][0].index
    best = pd.Series(pd.NaT, index=idx, dtype="datetime64[ns]")
    unknown = pd.Series(False, index=idx)
    for av, exists in items:
        av = pd.to_datetime(pd.Series(av, index=idx))
        ex = pd.Series(exists, index=idx).eq(True)
        unknown |= ex & av.isna()
        use = ex & av.notna()
        best = best.where(~(use & (best.isna() | (av > best))), av)
    return best.mask(unknown)


# --------------------------------------------------------------------------- #
# Native quarterly frame with fiscal-identifier lags
# --------------------------------------------------------------------------- #
class QFrame:
    """Company x fiscal-quarter frame. Lags are looked up by (ric, quarter index),
    where quarter index = fiscal_year * 4 + fiscal_quarter - 1."""

    def __init__(self, df: pd.DataFrame):
        d = df.copy()
        if d.duplicated(["ric", "fiscal_year", "fiscal_quarter"]).any():
            raise SignalError("duplicate (ric, fiscal_year, fiscal_quarter) in quarterly input")
        d["qi"] = d["fiscal_year"].astype(int) * 4 + d["fiscal_quarter"].astype(int) - 1
        self.df = d.sort_values(["ric", "qi"], kind="mergesort").reset_index(drop=True)
        key = pd.MultiIndex.from_arrays([self.df["ric"], self.df["qi"]])
        self._pos = pd.Series(np.arange(len(self.df)), index=key)
        self._cache: dict[int, np.ndarray] = {}
        self.signals: dict[str, dict] = {}
        self.extra: dict[str, pd.Series] = {}   # computed columns (kept apart to avoid frame fragmentation)

    def col(self, name: str) -> pd.Series:
        return self.extra[name] if name in self.extra else self.df[name]

    def set(self, name: str, values) -> None:
        self.extra[name] = pd.Series(np.asarray(values), index=self.df.index) if not isinstance(values, pd.Series) \
            else values.reindex(self.df.index)

    @property
    def index(self):
        return self.df.index

    def lag_pos(self, k: int) -> np.ndarray:
        if k not in self._cache:
            key = pd.MultiIndex.from_arrays([self.df["ric"], self.df["qi"] - k])
            self._cache[k] = self._pos.reindex(key).fillna(-1).astype(int).to_numpy()
        return self._cache[k]

    def exists(self, k: int) -> pd.Series:
        return pd.Series(self.lag_pos(k) >= 0, index=self.df.index)

    def lag(self, col: str, k: int) -> pd.Series:
        src = self.col(col)
        if k == 0:
            return src
        pos = self.lag_pos(k)
        vals = src.to_numpy()
        out = pd.Series(vals[np.where(pos >= 0, pos, 0)], index=self.df.index, dtype=src.dtype)
        return out.where(pos >= 0)

    def label(self, k: int) -> pd.Series:
        fy = self.lag("fiscal_year", k)
        fq = self.lag("fiscal_quarter", k)
        out = pd.Series("", index=self.df.index, dtype="object")
        ok = fy.notna()
        out[ok] = fy[ok].astype(int).astype(str) + "Q" + fq[ok].astype(int).astype(str)
        if k:
            qi = self.df["qi"] - k
            miss = ~ok
            out[miss] = ((qi[miss] // 4).astype(str) + "Q" + (qi[miss] % 4 + 1).astype(str) + "(absent)")
        return out

    def add_signal(self, name: str, value: pd.Series, available: pd.Series, flags: pd.Series,
                   lags: list[int], section: str) -> None:
        if name in self.signals:
            raise SignalError(f"signal defined twice: {name}")
        value = pd.Series(value, index=self.df.index).astype(float)
        if np.isinf(value).any():
            raise SignalError(f"{name}: infinite values")
        self.set(name, value)
        self.set(name + "__av", pd.to_datetime(pd.Series(available, index=self.df.index)))
        self.set(name + "__flags", pd.Series(flags, index=self.df.index).fillna(""))
        self.signals[name] = {"lags": lags, "section": section}

    def lagged_input(self, name: str, k: int) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Value, availability and flags of a previously added signal at t-k."""
        return self.lag(name, k), self.lag(name + "__av", k), self.lag(name + "__flags", k).fillna("")

    def long(self) -> pd.DataFrame:
        """Long output: one row per company x fiscal period x signal."""
        base_cols = ["ric", "company", "subsector", "fiscal_period_end", "nominal_period_end",
                     "fiscal_year", "fiscal_quarter"]
        frames = []
        for name, meta in self.signals.items():
            lags = meta["lags"]
            f = self.df[base_cols].copy()
            f["section"] = meta["section"]
            f["signal"] = name
            f["value"] = self.col(name)
            f["available_date"] = self.col(name + "__av")
            f["input_fiscal_periods"] = (pd.concat([self.label(k) for k in lags], axis=1)
                                         .agg(",".join, axis=1) if lags else "")
            f["signal_flags"] = self.col(name + "__flags")
            for extra in ("target_period_end", "estimate_as_of_date", "report_date"):
                c = f"{name}__{extra}"
                f[extra] = self.extra[c] if c in self.extra else pd.NaT
            frames.append(f)
        out = pd.concat(frames, ignore_index=True)
        out["research_period"] = assign_period(out["available_date"])
        out["period_by_fiscal_end"] = assign_period(out["fiscal_period_end"])
        return out
