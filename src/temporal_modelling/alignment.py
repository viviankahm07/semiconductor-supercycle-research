"""Point-in-time observation series and lagged source -> target pairs.

An observation series ("obs frame") has one row per reference date with:

    date          reference date (calendar month-end; quarter-end for quarterly states)
    value         signal value
    info_date     latest information availability date of any contributor (<= date)
    is_new        False if no contributor's fiscal period / release changed since the previous
                  reference date of the same frequency (a repeat; excluded from pairs)
    new_info      number of contributors with new information
    n_contrib     number of contributors
    contributors  provenance string "RIC@period" (quarterly) or "RIC@available" (monthly)
    contrib_info  tuple of contributor information dates (for precedence diagnostics)
    comp_a/comp_b components of a cross-subsector spread (first / second leg), where defined

Lags are calendar offsets (k quarters = 3k months, month-end to month-end), never row
shifts, so a missing observation can never compress the calendar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from temporal_modelling import config as cfg

OBS_COLS = ["date", "value", "info_date", "is_new", "new_info", "n_contrib", "contributors", "contrib_info"]


# --------------------------------------------------------------------------- #
# Calendar helpers
# --------------------------------------------------------------------------- #
def shift_months(dates, months: int) -> pd.Series:
    """Month-end ``months`` calendar months after each date (negative = before)."""
    d = pd.to_datetime(pd.Series(dates))
    if months == 0:
        return d.dt.normalize()
    p = d.dt.to_period("M") + months
    return p.dt.to_timestamp(how="end").dt.normalize()


def is_quarter_end(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates)
    return d.dt.month.isin([3, 6, 9, 12]) & d.dt.is_month_end


def in_analysis(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates)
    return d.ge(cfg.ANALYSIS_START) & d.le(cfg.ANALYSIS_END)


def empty_obs() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in OBS_COLS})


def _mark_new(df: pd.DataFrame, keys: pd.Series, step_months: int) -> pd.DataFrame:
    """is_new / new_info by comparing contributor key sets with the previous CALENDAR reference date."""
    keysets = dict(zip(df["date"], keys))
    prev_dates = shift_months(df["date"], -step_months)
    new_info, is_new = [], []
    for d, pd_ in zip(df["date"], prev_dates):
        cur, prev = keysets[d], keysets.get(pd_)
        if prev is None:
            new_info.append(len(cur))
            is_new.append(True)
        else:
            n = len(cur - prev)
            new_info.append(n)
            is_new.append(n > 0)
    df = df.copy()
    df["new_info"] = new_info
    df["is_new"] = is_new
    return df


# --------------------------------------------------------------------------- #
# Within-subsector standardized aggregates
# --------------------------------------------------------------------------- #
def _contributors(data: dict, sub: str, sig: str, method: str, exclude_ric: str | None = None) -> pd.DataFrame:
    w = cfg.METHODS[method]["weight"]
    c = data["contrib"]
    c = c[(c["subsector"] == sub) & (c["signal"] == sig) & c[w].notna()]
    if exclude_ric is not None:
        c = c[c["ric"] != exclude_ric]
    return c


def _panel_values(data: dict, sub: str, sig: str, method: str) -> pd.Series:
    m = cfg.METHODS[method]
    if m["suffix"] is not None:
        panel = data["panel_equal"] if method == "equal_weighted" else data["panel_mcap"]
        col = f"ws__{sig}__{m['suffix']}"
        if col not in panel.columns:
            return pd.Series(dtype=float)
        p = panel[panel["subsector"] == sub]
        return p.set_index("month_end")[col].dropna()
    ms = data["master"]
    ms = ms[(ms["subsector"] == sub) & (ms["signal"] == sig) & (ms["method"] == m["master"])]
    return ms.set_index("month_end")["value"].dropna()


def recompute_values(c: pd.DataFrame, method: str) -> pd.Series:
    """Approved aggregation rule (aggregation-methodology.md) on a contributor subset."""
    g = c.dropna(subset=["z"]).groupby("month_end")
    if method == "market_cap_weighted":
        cc = c.dropna(subset=["z", "market_cap_usd"])
        cc = cc[cc["market_cap_usd"] > 0]
        g = cc.groupby("month_end")
        val = g.apply(lambda x: float(np.sum(x["market_cap_usd"] * x["z"]) / np.sum(x["market_cap_usd"])),
                      include_groups=False)
        n = g.size()
    else:
        val = g["z"].mean()
        n = g.size()
    return val[n >= cfg.MIN_CONTRIBUTORS]


_CACHE: dict = {}


def clear_cache() -> None:
    _CACHE.clear()


def ws_monthly(data: dict, sub: str, sig: str, method: str, exclude_ric: str | None = None) -> pd.DataFrame:
    """Monthly standardized aggregate with contributor provenance (all month-ends <= cutoff)."""
    key = (id(data), sub, sig, method, exclude_ric)
    if key not in _CACHE:
        _CACHE[key] = _ws_monthly(data, sub, sig, method, exclude_ric)
    f = _CACHE[key].copy()
    f.attrs.update(_CACHE[key].attrs)
    return f


def _ws_monthly(data: dict, sub: str, sig: str, method: str, exclude_ric: str | None) -> pd.DataFrame:
    c = _contributors(data, sub, sig, method, exclude_ric)
    if c.empty:
        return empty_obs()
    vals = recompute_values(c, method) if exclude_ric else _panel_values(data, sub, sig, method)
    if vals.empty:
        return empty_obs()
    native = data["native_frequency"].get(sig, "quarterly")
    period = c["source_period_end"] if native == "quarterly" else c["available_date"]
    c = c.assign(_key=c["ric"] + "@" + period.dt.strftime("%Y-%m-%d").fillna("NA"))
    g = c.groupby("month_end")
    prov = pd.DataFrame({
        "info_date": g["z_available_date"].max(),
        "n_contrib": g.size(),
        "contributors": g["_key"].apply(lambda s: ";".join(sorted(s))),
        "contrib_info": g["z_available_date"].apply(lambda s: tuple(sorted(s))),
        "_keys": g["_key"].apply(frozenset),
    })
    df = prov.join(vals.rename("value"), how="inner").reset_index().rename(columns={"month_end": "date"})
    df = df.dropna(subset=["value"]).sort_values("date").reset_index(drop=True)
    df = _mark_new(df, df["_keys"], 1)
    df.attrs["native_frequency"] = native
    return df.drop(columns="_keys")


def quarter_states(monthly: pd.DataFrame) -> pd.DataFrame:
    """Calendar quarter-end information states of a monthly-sampled quarterly signal.

    Repeats are judged against the previous quarter-end (contributor fiscal periods)."""
    if monthly.empty:
        return empty_obs()
    q = monthly[is_quarter_end(monthly["date"])].copy()
    keys = q["contributors"].map(lambda s: frozenset(s.split(";")) if isinstance(s, str) else frozenset())
    q = _mark_new(q.reset_index(drop=True), keys.reset_index(drop=True), 3)
    q.attrs.update(monthly.attrs)
    return q


def quarter_mean(monthly: pd.DataFrame, min_months: int = cfg.MQ_MIN_MONTHS) -> pd.DataFrame:
    """MQ rule: mean of the valid month-end values in (T - 3 months, T]; at least ``min_months``.

    The quarterly value is dated T; its information date is the latest information date of
    the included months, so it is only available after its last included observation."""
    if monthly.empty:
        return empty_obs()
    m = monthly.copy()
    m["qend"] = m["date"].dt.to_period("Q").dt.to_timestamp(how="end").dt.normalize()
    rows = []
    for qend, g in m.groupby("qend"):
        g = g.dropna(subset=["value"])
        if len(g) < min_months:
            continue
        rows.append({"date": qend, "value": float(g["value"].mean()), "info_date": g["info_date"].max(),
                     "is_new": bool(g["is_new"].any()), "new_info": int(g["new_info"].sum()),
                     "n_contrib": int(g["n_contrib"].max()), "n_months": len(g),
                     "contributors": ";".join(sorted(set(";".join(g["contributors"]).split(";")))),
                     "contrib_info": tuple(sorted(set(sum(map(list, g["contrib_info"]), []))))})
    out = pd.DataFrame(rows) if rows else empty_obs()
    out.attrs.update(monthly.attrs)
    return out


def quarter_end_month(monthly: pd.DataFrame) -> pd.DataFrame:
    """MQ robustness: the quarter-end month value only."""
    if monthly.empty:
        return empty_obs()
    q = monthly[is_quarter_end(monthly["date"])].copy().reset_index(drop=True)
    q.attrs.update(monthly.attrs)
    return q


# --------------------------------------------------------------------------- #
# Cross-subsector spreads (native calendar quarter-end observations)
# --------------------------------------------------------------------------- #
def xs_quarterly(data: dict, signal: str, variant: str, target_subsector: str) -> pd.DataFrame:
    """Section 3 spread with leg provenance. ``variant`` raw / standardized come from the native
    file; raw__series_z takes the panel value at the quarter-end month and the raw provenance."""
    x = data["cross"]
    base_sig = signal if variant != "raw__series_z" else signal
    r = x[x["signal"] == base_sig].dropna(subset=["value"]).copy()
    if r.empty:
        return empty_obs()
    r["date"] = r["obs_date"]
    r["info_date"] = r["available_date"]
    fa = r["first_available_date"].dt.strftime("%Y-%m-%d").fillna("NA")
    sa = r["second_available_date"].dt.strftime("%Y-%m-%d").fillna("NA")
    r["contributors"] = r["first_term"] + "@" + fa + ";" + r["second_term"] + "@" + sa
    r["contrib_info"] = list(zip(r["first_available_date"], r["second_available_date"]))
    r["n_contrib"] = 2
    r["comp_a"], r["comp_b"] = r["first_value"], r["second_value"]
    r["first_term_name"], r["second_term_name"] = r["first_term"], r["second_term"]
    if variant == "raw__series_z":
        p = data["panel_equal"]
        col = f"xs__{signal}__series_z"
        vals = p[(p["subsector"] == target_subsector)].set_index("month_end")[col]
        r["value"] = r["date"].map(vals)
        r[["comp_a", "comp_b"]] = np.nan
        r = r.dropna(subset=["value"])
    r = r.sort_values("date").reset_index(drop=True)
    keys = r["contributors"].map(lambda s: frozenset(s.split(";")))
    r = _mark_new(r, keys, 3)
    cols = OBS_COLS + ["comp_a", "comp_b", "first_term_name", "second_term_name"]
    out = r[cols].copy()
    out.attrs["native_frequency"] = "quarterly"
    return out


# --------------------------------------------------------------------------- #
# Section 2 raw aggregates (coverage robustness only)
# --------------------------------------------------------------------------- #
def raw_quarterly(data: dict, sub: str, sig: str) -> pd.DataFrame:
    q = data["raw_quarterly"]
    q = q[(q["subsector"] == sub) & (q["signal"] == sig)].dropna(subset=["value"])
    if q.empty:
        return empty_obs()
    out = pd.DataFrame({"date": q["obs_date"], "value": q["value"], "info_date": q["available_date"],
                        "is_new": ~q["is_repeat_observation"].astype(str).str.lower().eq("true"),
                        "new_info": q["new_information_count"], "n_contrib": q["n_valid"],
                        "contributors": q["constituents"].fillna(""),
                        "contrib_info": [(d,) for d in q["available_date"]]}).sort_values("date")
    return out.reset_index(drop=True)


def raw_monthly(data: dict, sub: str, sig: str) -> pd.DataFrame:
    m = data["raw_monthly"]
    m = m[(m["subsector"] == sub) & (m["signal"] == sig) & (m["method"] == "equal_weight")].dropna(subset=["value"])
    if m.empty:
        return empty_obs()
    out = pd.DataFrame({"date": m["month_end"], "value": m["value"], "info_date": m["available_date"],
                        "is_new": True, "new_info": m["new_reporting_count"], "n_contrib": m["n_valid"],
                        "contributors": m["constituents"].fillna(""),
                        "contrib_info": [(d,) for d in m["available_date"]]}).sort_values("date")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Fiscal-period alignment robustness (registry frequency_alignment.robustness)
# --------------------------------------------------------------------------- #
def fiscal_aligned(data: dict, sub: str, sig: str) -> pd.DataFrame:
    """Equal-weighted mean of company z-scores by the calendar quarter containing each fiscal
    period end. Information date = latest contributor z availability; company-periods released
    more than the staleness limit after their period end (batch history) and pre-listing
    periods are excluded."""
    q = data["std_quarterly"]
    q = q[(q["subsector"] == sub) & (q["signal"] == sig)].dropna(subset=["z", "z_available_date"]).copy()
    if q.empty:
        return empty_obs()
    lag = (q["z_available_date"] - q["fiscal_period_end"]).dt.days
    first = q["ric"].map(data["first_listed"])
    q = q[lag.le(cfg.STALE_DAYS) & first.notna() & (q["z_available_date"] >= first)]
    q["date"] = q["fiscal_period_end"].dt.to_period("Q").dt.to_timestamp(how="end").dt.normalize()
    q = q.sort_values("fiscal_period_end").drop_duplicates(["ric", "date"], keep="last")
    g = q.groupby("date")
    out = pd.DataFrame({"value": g["z"].mean(), "info_date": g["z_available_date"].max(), "n_contrib": g.size(),
                        "contributors": g.apply(lambda x: ";".join(sorted(x["ric"] + "@" +
                                                x["fiscal_period_end"].dt.strftime("%Y-%m-%d"))),
                                                include_groups=False),
                        "contrib_info": g["z_available_date"].apply(lambda s: tuple(sorted(s)))}).reset_index()
    out = out[out["n_contrib"] >= cfg.MIN_CONTRIBUTORS]
    out["is_new"], out["new_info"] = True, out["n_contrib"]
    return out[OBS_COLS].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Pairs
# --------------------------------------------------------------------------- #
PAIR_COLS = ["source_ref_date", "source_info_date", "target_ref_date", "target_info_date", "source_value",
             "target_value", "lag", "precedence_share", "source_contributors", "target_contributors"]


def precedence_share(source_info: pd.Series, target_infos: pd.Series) -> np.ndarray:
    """Share of target contributors whose information date is after the source's information date."""
    out = []
    for s, t in zip(source_info, target_infos):
        t = [d for d in (t or ()) if pd.notna(d)]
        out.append(np.mean([d > s for d in t]) if t else np.nan)
    return np.array(out, dtype=float)


def make_pairs(source: pd.DataFrame, target: pd.DataFrame, k: int, unit_months: int,
               extra: dict[str, pd.DataFrame] | None = None) -> tuple[pd.DataFrame, dict]:
    """Pairs (X(t), Y(t + k units)) on distinct observations inside the analysis window.

    ``extra``: name -> obs frame of additional regressors dated at the ORIGIN t (or at an
    explicit offset if the frame has a ``_offset_months`` attr); their values join as columns.
    Returns (pairs, missing-count diagnostics)."""
    diag = {"source_valid": 0, "source_repeats_excluded": 0, "target_repeats_excluded": 0,
            "target_missing": 0, "outside_window": 0}
    if source.empty or target.empty:
        return pd.DataFrame(columns=PAIR_COLS), diag
    s = source.dropna(subset=["value"])
    t = target.dropna(subset=["value"])
    diag["source_repeats_excluded"] = int((~s["is_new"].astype(bool) & in_analysis(s["date"])).sum())
    s = s[s["is_new"].astype(bool)]
    t_rep = set(t.loc[~t["is_new"].astype(bool), "date"])
    t = t[t["is_new"].astype(bool)]
    s = s.assign(_tdate=shift_months(s["date"], k * unit_months).to_numpy())
    win = in_analysis(s["date"]) & in_analysis(s["_tdate"]) & in_analysis(s["info_date"])
    diag["outside_window"] = int((in_analysis(s["date"]) & ~win).sum())
    s = s[win]
    diag["source_valid"] = len(s)
    tcols = ["date", "value", "info_date", "contributors", "contrib_info"]
    m = s.merge(t[tcols], left_on="_tdate", right_on="date", how="left", suffixes=("_s", "_t"))
    diag["target_repeats_excluded"] = int(m["_tdate"].isin(t_rep).sum())
    diag["target_missing"] = int(m["value_t"].isna().sum()) - diag["target_repeats_excluded"]
    m = m.dropna(subset=["value_t"])
    m = m[in_analysis(m["info_date_t"])]
    out = pd.DataFrame({
        "source_ref_date": m["date_s"].to_numpy(), "source_info_date": m["info_date_s"].to_numpy(),
        "target_ref_date": m["date_t"].to_numpy(), "target_info_date": m["info_date_t"].to_numpy(),
        "source_value": m["value_s"].astype(float).to_numpy(), "target_value": m["value_t"].astype(float).to_numpy(),
        "lag": k,
        "precedence_share": (precedence_share(m["info_date_s"], m["contrib_info_t"]) if k * unit_months > 0
                             else np.full(len(m), np.nan)),
        "source_contributors": m["contributors_s"].to_numpy(), "target_contributors": m["contributors_t"].to_numpy(),
    })
    for c in ("comp_a", "comp_b"):
        if c in m.columns:
            out[c] = m[c].astype(float).to_numpy()
    out = out.sort_values("source_ref_date").reset_index(drop=True)
    for name, fr in (extra or {}).items():
        off = fr.attrs.get("_offset_months", 0)
        f = fr.dropna(subset=["value"])
        # regressors must themselves be analysis-period observations (no initialization lags)
        f = f[in_analysis(f["date"]) & in_analysis(f["info_date"])].set_index("date")
        key = shift_months(out["source_ref_date"], off)
        out[name] = key.map(f["value"]).astype(float).to_numpy()
        out[f"{name}_info_date"] = pd.to_datetime(key.map(f["info_date"])).to_numpy()
        out[f"{name}_ref_date"] = key.to_numpy()
    return out, diag


def own_lag_frame(target: pd.DataFrame, offset_months: int = 0) -> pd.DataFrame:
    """Target observations used as the autoregressive input at the origin (+ offset).

    All valid observations count here (a repeated state is still the information known at t)."""
    f = target.dropna(subset=["value"]).copy()
    f.attrs["_offset_months"] = offset_months
    return f


def with_offset(frame: pd.DataFrame, offset_months: int) -> pd.DataFrame:
    f = frame.copy()
    f.attrs["_offset_months"] = offset_months
    return f


# --------------------------------------------------------------------------- #
# Relationship sides
# --------------------------------------------------------------------------- #
MODES = ("primary", "mq_quarter_end_month", "section2_raw_aggregate", "fiscal_period_alignment")


def _native(data: dict, side: dict) -> str:
    if side["level"] == "cross_subsector":
        return "quarterly"
    return data["native_frequency"].get(side["signal"], side.get("native_frequency", "quarterly"))


def _ws_side(data: dict, sub: str, sig: str, method: str, mode: str, exclude_ric: str | None) -> pd.DataFrame:
    """Monthly frame (monthly-native or monthly-sampled quarterly) or, for raw / fiscal modes of
    quarterly signals, an already-quarterly frame (attrs['already_quarterly'])."""
    native = data["native_frequency"].get(sig, "quarterly")
    if mode == "section2_raw_aggregate":
        f = raw_quarterly(data, sub, sig) if native == "quarterly" else raw_monthly(data, sub, sig)
        f.attrs["already_quarterly"] = native == "quarterly"
        return f
    if mode == "fiscal_period_alignment" and native == "quarterly":
        f = fiscal_aligned(data, sub, sig)
        f.attrs["already_quarterly"] = True
        return f
    f = ws_monthly(data, sub, sig, method, exclude_ric)
    f.attrs["already_quarterly"] = False
    return f


def to_frequency(frame: pd.DataFrame, freq: str, native: str, role: str, mode: str) -> pd.DataFrame:
    """Bring a side to the pairing frequency ('Q' or 'M')."""
    if frame.attrs.get("already_quarterly"):
        return frame if freq == "Q" else empty_obs()
    if freq == "M":
        return frame
    if native == "monthly":
        if role == "source" and mode == "mq_quarter_end_month":
            return quarter_end_month(frame)
        return quarter_mean(frame)
    return quarter_states(frame)


def side_frame(data: dict, rel: dict, role: str, method: str, mode: str = "primary",
               variant: dict | None = None, exclude_ric: str | None = None) -> pd.DataFrame:
    """Observation frame of the relationship's source or target at its pairing frequency."""
    side = rel[role]
    s_freq, t_freq, _ = cfg.ALIGNMENT[rel["frequency_alignment"]]
    freq = s_freq if role == "source" else t_freq
    if side["level"] == "cross_subsector":
        # Section 3 spreads are already built from Section 2 raw aggregates on native quarter-end
        # dates (SA-09); the alignment / raw modes change only within-subsector sides.
        v = variant or {"signal": side["signal"], "variant": side["variant"]}
        return xs_quarterly(data, v["signal"], v["variant"], rel["target_subsector"])
    f = _ws_side(data, side["subsector"], side["signal"], method, mode, exclude_ric)
    return to_frequency(f, freq, _native(data, side), role, mode)


def parse_control(text: str) -> tuple[str, str] | None:
    """'memory.revenue_growth_yoy (quarter mean)' -> ('memory', 'revenue_growth_yoy')."""
    if text == "target_own_lag":
        return None
    core = text.split(" (")[0]
    sub, sig = core.split(".", 1)
    return sub, sig


def control_frame(data: dict, rel: dict, text: str, method: str) -> pd.DataFrame:
    """Control observed at the origin t, at the source's pairing frequency."""
    sub, sig = parse_control(text)
    freq = cfg.ALIGNMENT[rel["frequency_alignment"]][0]
    f = ws_monthly(data, sub, sig, method)
    return to_frequency(f, freq, data["native_frequency"].get(sig, "quarterly"), "control", "primary")
