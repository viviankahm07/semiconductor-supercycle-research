"""Section 1.6 Analyst Uncertainty (monthly, per horizon FQ1 / FQ2 / FY1).

    D^X_{m,T}  = sigma^X_{m,T} / |mu^X_{m,T}|           (X in revenue, EPS)
    dD^X_{m,T} = D^X_{m,T} - D^X_{m-1,T}                (same target period T)
    N^X_{m,T}  = number of contributing analysts

Rules:
* dispersion requires at least DISPERSION_MIN_ANALYSTS (= 2, per the spec)
  contributing analysts; preprocessing's stricter ``stddev_unreliable_flag``
  (fewer than 3) is carried as a flag, not used to delete values;
* sigma and mu must refer to the same target and the same currency. Standard
  deviations with no currency metadata (E14: FQ1 revenue values in
  2025-2026) are excluded, per the expectations audit decision;
* zero mu is invalid; near-zero mu is flagged.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering import config
from signal_engineering.common import Issues, add_flag, merge_flags, safe_div
from signal_engineering.expectations import KEY, EstimateScale, match_previous_month

SECTION = "1.6"
JOIN = ["ric", "base", "horizon", "as_of_date"]


def dispersion(est: dict[str, pd.DataFrame], scale: EstimateScale, issues: Issues) -> pd.DataFrame:
    cols = ["ric", "base", "horizon", "horizon_type", "as_of_date", "target_period_end", "value", "currency"]
    mu = est["consensus"][est["consensus"]["base"].isin(config.DISPERSION_METRICS)][cols]
    sd = est["stddev"][cols + ["stddev_unreliable_flag"]].rename(
        columns={"value": "sd", "currency": "sd_currency", "target_period_end": "sd_target",
                 "horizon_type": "sd_horizon_type"})
    n = est["analyst_count"][["ric", "base", "horizon", "as_of_date", "target_period_end", "value"]].rename(
        columns={"value": "n_analysts", "target_period_end": "n_target"})
    j = mu.merge(sd, on=JOIN, how="outer", validate="one_to_one")
    j = j.merge(n, on=JOIN, how="outer", validate="one_to_one")
    for c in ("target_period_end", "horizon_type"):
        other = "sd_target" if c == "target_period_end" else "sd_horizon_type"
        j[c] = j[c].fillna(j[other])
    target_mismatch = (j["sd_target"].notna() & (j["sd_target"] != j["target_period_end"])) | \
                      (j["n_target"].notna() & (j["n_target"] != j["target_period_end"]))
    if target_mismatch.any():
        raise ValueError(f"{int(target_mismatch.sum())} stddev/count rows refer to a different target than the mean")

    nz_amt, _ = scale.near_zero(j["ric"], j["as_of_date"], j["currency"], j["value"], per_share=False)
    nz_eps, _ = scale.near_zero(j["ric"], j["as_of_date"], j["currency"], j["value"], per_share=True)
    nz = nz_amt.where(j["base"] != "eps", nz_eps)
    d, flags = safe_div(j["sd"], j["value"], abs_denominator=True, require_positive=False, near_zero=nz)
    few = j["n_analysts"].notna() & (j["n_analysts"] < config.DISPERSION_MIN_ANALYSTS)
    sd_cur_missing = j["sd"].notna() & j["sd_currency"].isna()
    cur_mis = j["sd_currency"].notna() & j["currency"].notna() & (j["sd_currency"] != j["currency"])
    d = d.mask(few | sd_cur_missing | cur_mis | j["n_analysts"].isna())
    flags = add_flag(flags, few, "fewer_than_min_analysts")
    flags = add_flag(flags, sd_cur_missing, "stddev_currency_missing")
    flags = add_flag(flags, cur_mis, "currency_mismatch")
    flags = add_flag(flags, j["stddev_unreliable_flag"].eq(True) & ~few,
                     "stddev_unreliable_flag_n_lt_3")
    j["dispersion"] = d
    j["flags"] = flags

    issues.add("warning", "stddev_currency_missing", f"{int(sd_cur_missing.sum())} standard deviations have no "
               "currency metadata (E14); relative dispersion set missing", signal="revenue_dispersion_fq1",
               n=int(sd_cur_missing.sum()))
    kept = j["stddev_unreliable_flag"].eq(True) & ~few & d.notna()
    issues.add("warning", "dispersion_min_analysts_conflict",
               f"Specification requires >= {config.DISPERSION_MIN_ANALYSTS} analysts; preprocessing flags "
               f"stddev_unreliable_flag for < 3. {int(kept.sum())} dispersions with exactly 2 analysts are KEPT "
               f"and flagged; {int(few.sum())} with < 2 analysts set missing.", signal="*_dispersion_*",
               n=int(kept.sum()))
    return j


def dispersion_change(disp: pd.DataFrame, issues: Issues) -> pd.DataFrame:
    d = disp[KEY + ["horizon", "as_of_date", "dispersion", "flags"]].copy()
    d = d[d["target_period_end"].notna()]
    j = match_previous_month(d, ["dispersion", "flags"])
    j["dispersion_change"] = j["dispersion"] - j["dispersion_prev"]
    f = merge_flags(j["flags"], j["flags_prev"].fillna(""))
    f = add_flag(f, ~j["prev_snapshot_exists"], "no_previous_month_snapshot")
    f = add_flag(f, j["prev_snapshot_exists"] & j["dispersion_prev"].isna(), "previous_same_target_dispersion_missing")
    j["change_flags"] = f
    return j
