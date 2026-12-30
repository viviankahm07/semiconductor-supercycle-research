"""Forecasting features from the authoritative registry (config/forecasting_features.json).

* Standalone and temporal features: ``multiplier * panel[column]`` read from the
  *source* subsector's row of the equal-weighted research panel at the forecast
  month-end (temporal features therefore join e.g. the memory row to equipment). The
  same calendar month-end is used: the economic lag is never applied as a shift.
* Cross-subsector features: the panel stores them only on the receiving subsector's row
  (latest calendar quarter-end state on or before the month-end; missing quarters are
  never filled), so they are read from the target row.
* Traditional controls: equal-weighted means of company ``total_return_usd_3m`` and
  ``earnings_yield`` over companies eligible at the month-end, with the registry's
  minimum-coverage rule; saved unscaled. Pooled scaling is done only by
  :class:`TrainingScaler`, fitted on training rows.

Every (subsector, month, feature) cell is classified as ``observed``,
``inapplicable`` (structural; the subsector is not in the feature's mapping) or
``missing`` (applicable but unavailable, with a reason). Nothing is filled.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from forecasting import config as cfg

OBSERVED, INAPPLICABLE, MISSING = "observed", "inapplicable", "missing"
PANEL_DATASET = "data/signals/final/monthly_research_panel_equal_weighted.csv"
COMPANY_DATASET = "data/signals/company_level/monthly_signals.csv"


def _flag_list(s) -> list[str]:
    return [x for x in str(s).split("|") if x] if isinstance(s, str) else []


def mapping_rows(registry: dict = cfg.REGISTRY, subsectors: list[str] = cfg.SUBSECTORS) -> pd.DataFrame:
    """One row per feature x prediction subsector (applicable or not)."""
    rows = []
    for f in registry["features"]:
        for s in subsectors:
            m = f["mappings"].get(s)
            rows.append({"feature": f["feature_id"], "feature_set": f["feature_set"], "family": f["feature_family"],
                         "first_model": f["first_model"], "subsector": s, "applicable": m is not None,
                         "source_subsector": m["source_subsector"] if m else None,
                         "source_signal": m["signal"] if m else None, "source_column": m["column"] if m else None,
                         "dataset": m["dataset"] if m else None, "multiplier": m["multiplier"] if m else None,
                         "lag_months": m["lag_months"] if m else None,
                         "native_frequency": m["native_frequency"] if m else None,
                         "relationship_id": m.get("relationship_id") if m else None,
                         "panel_row_subsector": (None if not m else
                                                 (s if m["column"].startswith("xs__") else m["source_subsector"])),
                         "availability_rule": m["availability_rule"] if m else None})
    return pd.DataFrame(rows)


def validate_registry(registry: dict, panel: pd.DataFrame, company_monthly: pd.DataFrame, issues) -> None:
    """Registry structure and column existence (critical issues stop the run)."""
    ids = [f["feature_id"] for f in registry["features"]]
    if len(ids) != len(set(ids)):
        issues.add("critical", "registry_duplicate_feature", "duplicate feature ids")
    for name, feats in registry["models"].items():
        exp = cfg.CFG["models"]["expected_slopes"].get(name)
        if exp is not None and len(feats) != exp:
            issues.add("critical", "registry_model_size", f"{name}: {len(feats)} features, expected {exp}")
        miss = [x for x in feats if x not in ids]
        if miss:
            issues.add("critical", "registry_unknown_feature", f"{name}: {miss}")
    order = cfg.PRIMARY_MODELS + cfg.EXTENSION_MODELS
    for a, b in zip(order, order[1:]):
        if not set(registry["models"][a]) <= set(registry["models"][b]):
            issues.add("critical", "registry_not_nested", f"{a} is not contained in {b}")
    pcols, ccols = set(panel.columns), set(company_monthly.columns)
    for f in registry["features"]:
        for s, m in f["mappings"].items():
            if s not in cfg.SUBSECTORS:
                issues.add("critical", "registry_target_outside_universe", f"{f['feature_id']} -> {s}")
            cols = pcols if m["dataset"] == PANEL_DATASET else ccols
            if m["column"] not in cols:
                issues.add("critical", "registry_column_missing", f"{f['feature_id']}/{s}: {m['column']}")
            if m.get("lag_months", 0) != 0:
                issues.add("warning", "registry_nonzero_lag", f"{f['feature_id']}/{s}: lag {m['lag_months']}")


# --------------------------------------------------------------------------- #
# Panel features (standalone, cross-subsector, temporal)
# --------------------------------------------------------------------------- #
def panel_features(panel: pd.DataFrame, maps: pd.DataFrame, origins: pd.DatetimeIndex,
                   agg: pd.DataFrame, cross: pd.DataFrame) -> pd.DataFrame:
    """Long table: subsector, month_end, feature, value, status, reason, source metadata."""
    p = panel.set_index(["subsector", "month_end"])
    a = agg.set_index(["subsector", "signal", "month_end"])
    xs = cross.set_index(["signal", "obs_date"])
    rows = []
    for m in maps[maps["dataset"].eq(PANEL_DATASET) | ~maps["applicable"]].itertuples(index=False):
        if m.feature in cfg.CONTROL_FEATURES:
            continue
        for t in origins:
            rec = {"subsector": m.subsector, "month_end": t, "feature": m.feature, "value": np.nan,
                   "status": INAPPLICABLE, "reason": "structurally_inapplicable", "source_row_month_end": pd.NaT}
            if not m.applicable:
                rows.append(rec)
                continue
            key = (m.panel_row_subsector, t)
            v = p.loc[key, m.source_column] if key in p.index else np.nan
            rec["source_row_month_end"] = t
            if pd.notna(v):
                rec.update(value=float(m.multiplier) * float(v), status=OBSERVED, reason="")
            else:
                rec.update(status=MISSING, reason=_missing_reason(m, t, key in p.index, a, xs))
            rows.append(rec)
    return pd.DataFrame(rows)


def _missing_reason(m, t, row_exists, a, xs) -> str:
    if not row_exists:
        return "panel_row_absent"
    if m.source_column.startswith("ws__"):
        k = (m.source_subsector, m.source_signal, t)
        if k not in a.index:
            return "no_subsector_aggregate"
        r = a.loc[k]
        fl = [x for x in _flag_list(r["flags"]) if x.startswith("insufficient")]
        if fl:
            return f"insufficient_subsector_coverage({int(r['n_contrib_equal'])}/{int(r['n_eligible'])} eligible)"
        return "subsector_aggregate_missing"
    q = t if t.is_quarter_end else t - pd.offsets.QuarterEnd(1)
    k = (m.source_signal, q)
    if k not in xs.index:
        return f"no_cross_subsector_observation:{q.date()}"
    r = xs.loc[k]
    if pd.isna(r["value"]):
        first = _flag_list(r["signal_flags"])
        return f"raw_spread_missing:{q.date()}:{first[0] if first else 'unspecified'}"
    return f"series_z_insufficient_history:{q.date()}"


# --------------------------------------------------------------------------- #
# Traditional controls
# --------------------------------------------------------------------------- #
def _excluded_momentum(flags) -> str | None:
    for x in _flag_list(flags):
        sig, _, why = x.partition(":")
        if sig == "total_return_usd_3m" and why in cfg.MOMENTUM_EXCLUDED_FLAGS:
            return why
    return None


def traditional_controls(company_monthly: pd.DataFrame, companies: pd.DataFrame,
                         origins: pd.DatetimeIndex, subsectors: list[str] = cfg.SUBSECTORS):
    """Returns (long feature rows, company-level contribution audit)."""
    cm = company_monthly[company_monthly["subsector"].isin(subsectors) & company_monthly["month_end"].isin(origins)].copy()
    cm["eligible"] = cm["is_listed"].eq(True) & cm["eligible_for_market_analysis"].eq(True)
    cm["momentum_excluded"] = cm["signal_flags"].map(_excluded_momentum)
    cm["momentum_valid"] = cm["eligible"] & cm["total_return_usd_3m"].notna() & cm["momentum_excluded"].isna()
    cm["momentum_exclusion"] = np.select(
        [~cm["eligible"], cm["momentum_excluded"].notna(), cm["total_return_usd_3m"].isna()],
        ["not_eligible", "flag:" + cm["momentum_excluded"].fillna(""), "value_missing"], "")
    cm["ey_valid"] = cm["eligible"] & cm["earnings_yield"].notna()
    cm["ey_exclusion"] = np.select([~cm["eligible"], cm["earnings_yield"].isna()],
                                   ["not_eligible", "pe_missing_or_not_meaningful"], "")
    spec = {"momentum_3m": ("total_return_usd_3m", "momentum_valid", "momentum_exclusion", "market_date"),
            "earnings_yield": ("earnings_yield", "ey_valid", "ey_exclusion", "pe_available_date")}
    rows = []
    for (s, t), g in cm.groupby(["subsector", "month_end"], sort=True):
        e = g[g["eligible"]]
        for feat, (col, vcol, xcol, avcol) in spec.items():
            v = e[e[vcol]]
            need = cfg.min_valid_companies(len(e))
            ok = len(v) >= need and len(e) > 0
            excl = [f"{r.ric}:{getattr(r, xcol)}" for r in g.itertuples() if not getattr(r, vcol)]
            rows.append({"subsector": s, "month_end": t, "feature": feat,
                         "value": float(v[col].mean()) if ok else np.nan,
                         "status": OBSERVED if ok else MISSING,
                         "reason": "" if ok else f"insufficient_valid_companies({len(v)}/{len(e)} eligible, need {need})",
                         "source_row_month_end": t, "n_eligible": len(e), "n_valid": len(v), "min_required": need,
                         "coverage_ratio": len(v) / len(e) if len(e) else np.nan,
                         "contributors": ";".join(sorted(v["ric"])), "exclusions": ";".join(excl),
                         "max_source_available_date": v[avcol].max() if len(v) else pd.NaT,
                         "momentum_window_end_max": (v["total_return_usd_3m__window_end"].max()
                                                     if feat == "momentum_3m" and len(v) else pd.NaT)})
    # subsector-months without any company row (no listed company) are missing
    out = pd.DataFrame(rows)
    full = pd.MultiIndex.from_product([subsectors, origins, list(spec)], names=["subsector", "month_end", "feature"])
    out = out.set_index(["subsector", "month_end", "feature"]).reindex(full).reset_index()
    out["status"] = out["status"].fillna(MISSING)
    out["reason"] = out["reason"].fillna("no_listed_company")
    audit = cm[["subsector", "month_end", "ric", "company", "eligible", "market_date", "total_return_usd_3m",
                "total_return_usd_3m__window_start", "total_return_usd_3m__window_end", "momentum_valid",
                "momentum_exclusion", "pe_available_date", "earnings_yield", "ey_valid", "ey_exclusion"]]
    return out, audit.sort_values(["subsector", "month_end", "ric"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Provenance (upstream availability and contributor metadata)
# --------------------------------------------------------------------------- #
def provenance(long: pd.DataFrame, maps: pd.DataFrame, agg: pd.DataFrame, std: pd.DataFrame,
               cross: pd.DataFrame) -> pd.DataFrame:
    """Trace each applicable panel-feature cell to its contributors and their availability dates."""
    mp = maps[maps["applicable"]].set_index(["feature", "subsector"])
    a = agg.set_index(["subsector", "signal", "month_end"])
    st = std.set_index(["ric", "signal", "month_end"]).sort_index()
    xs = cross.set_index(["signal", "obs_date"])
    out = []
    for r in long[long["status"] != INAPPLICABLE].itertuples(index=False):
        m = mp.loc[(r.feature, r.subsector)]
        rec = {"subsector": r.subsector, "month_end": r.month_end, "feature": r.feature, "status": r.status,
               "source_subsector": m["source_subsector"], "panel_row_subsector": m["panel_row_subsector"],
               "source_column": m["source_column"], "relationship_id": m["relationship_id"],
               "native_frequency": m["native_frequency"]}
        if r.feature in cfg.CONTROL_FEATURES:
            rec.update(source_row_month_end=r.month_end, n_contributors=r.n_valid, n_eligible=r.n_eligible,
                       contributors=r.contributors, max_source_available_date=r.max_source_available_date,
                       native_state=f"{r.month_end.date()}", n_stale_excluded=0, observation_date=r.month_end)
        elif str(m["source_column"]).startswith("ws__"):
            k = (m["source_subsector"], m["source_signal"], r.month_end)
            g = a.loc[k] if k in a.index else None
            contrib = [] if g is None or not isinstance(g["contributors_equal"], str) else g["contributors_equal"].split(";")
            avs, states = [], []
            for ric in contrib:
                kk = (ric, m["source_signal"], r.month_end)
                if kk in st.index:
                    z = st.loc[kk]
                    avs.append(z["z_available_date"])
                    sp = z["source_period_end"]
                    states.append(f"{ric}@{(sp if pd.notna(sp) else z['available_date']).date()}")
            rec.update(source_row_month_end=r.month_end, n_contributors=len(contrib) if r.status == OBSERVED else 0,
                       n_eligible=int(g["n_eligible"]) if g is not None else 0, contributors=";".join(contrib),
                       max_source_available_date=max(avs) if avs else pd.NaT,
                       native_state="|".join(sorted(states)) if r.status == OBSERVED else "",
                       n_stale_excluded=int(g["n_stale_excluded"]) if g is not None else 0,
                       observation_date=r.month_end)
        else:
            q = r.month_end if r.month_end.is_quarter_end else r.month_end - pd.offsets.QuarterEnd(1)
            k = (m["source_signal"], q)
            av = xs.loc[k, "available_date"] if k in xs.index else pd.NaT
            rec.update(source_row_month_end=r.month_end, n_contributors=np.nan, n_eligible=np.nan, contributors="",
                       max_source_available_date=av if r.status == OBSERVED else pd.NaT,
                       native_state=str(q.date()) if r.status == OBSERVED else "", n_stale_excluded=0,
                       observation_date=q)
        out.append(rec)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Wide master features
# --------------------------------------------------------------------------- #
def wide(long: pd.DataFrame, features: list[str] = cfg.FEATURE_ORDER) -> pd.DataFrame:
    v = long.pivot(index=["subsector", "month_end"], columns="feature", values="value")
    s = long.pivot(index=["subsector", "month_end"], columns="feature", values="status")
    out = v[features].copy()
    for f in features:
        out[f"{f}__status"] = s[f]
        out[f"{f}__applicable"] = s[f].ne(INAPPLICABLE)
    return out.reset_index()


def design_values(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Model design values: observed -> value, inapplicable -> 0 (convention), missing -> NaN."""
    out = pd.DataFrame(index=df.index)
    for f in features:
        st = df[f"{f}__status"]
        out[f] = np.where(st.eq(INAPPLICABLE), 0.0, np.where(st.eq(OBSERVED), df[f], np.nan))
    return out


# --------------------------------------------------------------------------- #
# Training-only scaler
# --------------------------------------------------------------------------- #
class TrainingScaler:
    """Pooled mean / sample SD fitted on training rows only, frozen afterwards.

    ``information_end`` is the latest date any fitting row needed (its label availability
    date when present, otherwise its month-end). :meth:`check_usable_for` refuses to scale
    a forecast origin that precedes it, so a scaler fitted on later data can never be
    reused for an earlier chronological fold.
    """

    def __init__(self, columns: list[str], ddof: int = 1):
        self.columns, self.ddof = list(columns), ddof
        self.mean: dict[str, float] = {}
        self.std: dict[str, float] = {}
        self.n: dict[str, int] = {}
        self.information_end: pd.Timestamp | None = None
        self.fit_rows = 0

    def fit(self, df: pd.DataFrame, mask: pd.Series | None = None) -> "TrainingScaler":
        d = df if mask is None else df.loc[mask.fillna(False).astype(bool)]
        if d.empty:
            raise ValueError("cannot fit a scaler on zero training rows")
        for c in self.columns:
            x = d[c].dropna().astype(float)
            if len(x) < 2:
                raise ValueError(f"{c}: fewer than 2 training values")
            sd = float(x.std(ddof=self.ddof))
            if not np.isfinite(sd) or sd <= 0:
                raise ValueError(f"{c}: zero training standard deviation")
            self.mean[c], self.std[c], self.n[c] = float(x.mean()), sd, int(len(x))
        dates = d["label_available_date"] if "label_available_date" in d else d["month_end"]
        dates = dates.fillna(d["month_end"]) if "month_end" in d else dates
        self.information_end = pd.Timestamp(pd.to_datetime(dates).max())
        self.fit_rows = int(len(d))
        return self

    def check_usable_for(self, origin) -> None:
        if self.information_end is None:
            raise ValueError("scaler has not been fitted")
        if pd.Timestamp(origin) < self.information_end:
            raise ValueError(f"scaler uses information through {self.information_end.date()}, after origin "
                             f"{pd.Timestamp(origin).date()}: refit on that fold's training rows")

    def transform(self, df: pd.DataFrame, origin=None) -> pd.DataFrame:
        if origin is not None:
            self.check_usable_for(origin)
        out = df.copy()
        for c in self.columns:
            out[c] = (out[c].astype(float) - self.mean[c]) / self.std[c]
        return out

    def to_dict(self) -> dict:
        return {"columns": self.columns, "ddof": self.ddof, "mean": self.mean, "std": self.std, "n": self.n,
                "fit_rows": self.fit_rows,
                "information_end": None if self.information_end is None else str(self.information_end.date())}

    @classmethod
    def from_dict(cls, d: dict) -> "TrainingScaler":
        s = cls(d["columns"], d.get("ddof", 1))
        s.mean, s.std, s.n, s.fit_rows = d["mean"], d["std"], d["n"], d.get("fit_rows", 0)
        s.information_end = pd.Timestamp(d["information_end"]) if d.get("information_end") else None
        return s

    def dumps(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


def feature_schema(maps: pd.DataFrame, registry: dict = cfg.REGISTRY) -> pd.DataFrame:
    rows = []
    feats = {f["feature_id"]: f for f in registry["features"]}
    for fid in cfg.FEATURE_ORDER:
        f = feats[fid]
        mm = maps[(maps["feature"] == fid) & maps["applicable"]]
        models = [k for k, v in registry["models"].items() if fid in v]
        rows.append({"feature": fid, "feature_set": f["feature_set"], "family": f["feature_family"],
                     "first_model": f["first_model"], "models": ";".join(models),
                     "applicable_subsectors": ";".join(mm["subsector"]),
                     "source_columns": ";".join(f"{r.subsector}<-{r.panel_row_subsector}.{r.source_column}"
                                                f"{'' if r.multiplier == 1 else f' x {r.multiplier:g}'}"
                                                for r in mm.itertuples()),
                     "relationship_id": ";".join(sorted({x for x in mm["relationship_id"].dropna()})),
                     "predetermined_economic_lag": f.get("predetermined_economic_lag", ""),
                     "native_frequency": ";".join(sorted(set(mm["native_frequency"].dropna()))),
                     "scaling": ("training-only pooled z (TrainingScaler); stored unscaled"
                                 if fid in cfg.CONTROL_FEATURES else "existing point-in-time z; not rescaled"),
                     "structural_missing": f["structural_missing"], "applicable_missing": f["applicable_missing"],
                     "economic_rationale": f["economic_rationale"]})
    return pd.DataFrame(rows)
