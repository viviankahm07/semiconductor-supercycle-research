"""Section 1.5 Market Expectations.

Consensus revisions (monthly, per horizon FQ1 / FQ2 / FY1):
    Revision^X_{m,T} = (E^X_{m,T} - E^X_{m-1,T}) / |E^X_{m-1,T}|
Both estimates refer to the SAME target period T. The match key is
(company, metric, horizon type, target_period_end) and the previous snapshot is
the immediately preceding calendar month-end. The horizon label is NOT part of
the key, so this month's FQ1 is matched to last month's FQ2 when the rolling
horizon advances; fiscal-year and fiscal-quarter targets that share an end date
(FY1 vs a fiscal Q4) are never matched to each other.

Expected growth (monthly):
    g^ExpectedRevenue_{m,T} = E^Revenue_{m,T} / Revenue^Actual_{T-4} - 1     (FQ1, FQ2 targets)
    g^ExpectedAnnual_{m,T}  = E^Revenue_{m,T} / Revenue^AnnualActual_{T-1} - 1  (FY1 target)
    S^Expectations_m        = g^ExpectedRevenue_m - g^RealizedRevenue_m
Actuals are I/B/E/S actuals (same analyst-comparable basis and native currency
as the estimates) whose availability date is on or before m.

Surprises (per reported fiscal quarter):
    Surprise^X_T = (Actual^X_T - E^X_{last,T}) / |E^X_{last,T}|
E_last is the latest monthly snapshot for target T dated strictly before the
I/B/E/S report date (post-announcement snapshots excluded).
"""
from __future__ import annotations

import pandas as pd

from preprocessing.fx import spot_asof
from signal_engineering import config
from signal_engineering.common import (Issues, add_flag, combine_availability, empty_flags, growth, merge_flags,
                                       month_shift, relative_change)

SECTION = "1.5"
KEY = ["ric", "base", "horizon_type", "target_period_end"]


# --------------------------------------------------------------------------- #
# Near-zero denominator scale (native currency -> USD, or fraction of share price)
# --------------------------------------------------------------------------- #
class EstimateScale:
    """Flags near-zero native-currency denominators. Amounts are converted to USD
    at the spot rate on the observation date; per-share values are compared
    with the USD share price at that month-end. Used ONLY for flags."""

    def __init__(self, monthly: pd.DataFrame, fx: pd.DataFrame):
        self.price = monthly[["ric", "month_end", "close_price_usd"]].rename(columns={"month_end": "date"})
        self.fx = fx

    def near_zero(self, ric: pd.Series, date: pd.Series, currency: pd.Series, value: pd.Series,
                  per_share: bool) -> tuple[pd.Series, pd.Series]:
        k = pd.DataFrame({"ric": ric.values, "date": pd.to_datetime(date).values,
                          "currency": currency.values, "value": value.values})
        fxj = spot_asof(self.fx, k, "date", "currency", config.MAX_AGE_DAYS["fx"])
        usd = k["value"].abs() / fxj["fx_local_per_usd"].values
        if per_share:
            p = k.merge(self.price, on=["ric", "date"], how="left", validate="many_to_one")["close_price_usd"]
            frac = usd / p.values
            nz = frac < config.NEAR_ZERO_EPS_PRICE_FRACTION
            unavailable = frac.isna() & k["value"].notna()
        else:
            nz = usd < config.NEAR_ZERO_USD_AMOUNT
            unavailable = usd.isna() & k["value"].notna()
        return (pd.Series(nz.eq(True).values, index=value.index),
                pd.Series(unavailable.values, index=value.index))


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def split_estimates(exp: pd.DataFrame) -> dict[str, pd.DataFrame]:
    e = exp.copy()
    e["base"] = e["metric"].str.replace(r"_(consensus|stddev|analyst_count)$", "", regex=True)
    e["field"] = e["metric"].str.extract(r"_(consensus|stddev|analyst_count)$")[0]
    out = {f: g.drop(columns=["field"]).reset_index(drop=True) for f, g in e.groupby("field")}
    for f, g in out.items():
        if g.duplicated(["ric", "base", "horizon", "as_of_date"]).any():
            raise ValueError(f"expectations {f}: more than one target per company/metric/horizon/snapshot")
        if g.duplicated(KEY + ["as_of_date"]).any():
            raise ValueError(f"expectations {f}: same target twice in one snapshot within a horizon type")
    return out


def actual_table(actuals: pd.DataFrame, metric: str, issues: Issues) -> pd.DataFrame:
    a = actuals.loc[actuals["metric"] == metric, ["ric", "target_period_end", "value", "currency",
                                                  "currency_inferred", "report_date", "available_date"]].copy()
    a["currency_verified"] = a["currency"].notna()
    if config.ALLOW_UNVERIFIED_ACTUAL_CURRENCY:
        a["currency"] = a["currency"].fillna(a["currency_inferred"])
    n = int((~a["currency_verified"]).sum())
    if n:
        issues.add("warning", "actual_currency_unverified",
                   f"{n} I/B/E/S {metric} values have no provider currency metadata "
                   f"({a.loc[~a['currency_verified'], 'target_period_end'].min().date()}.."
                   f"{a.loc[~a['currency_verified'], 'target_period_end'].max().date()}). "
                   + ("Inferred currency USED (ALLOW_UNVERIFIED_ACTUAL_CURRENCY=True) and flagged."
                      if config.ALLOW_UNVERIFIED_ACTUAL_CURRENCY else
                      "Excluded from currency-dependent signals (U06, consistent with the E14 decision)."),
                   signal=f"{metric.split('_')[0]}_surprise", n=n)
    return a.drop(columns="currency_inferred")


# --------------------------------------------------------------------------- #
# Same-target matching
# --------------------------------------------------------------------------- #
def match_previous_month(cur: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """Attach the value of the SAME target from the previous month-end snapshot
    (any horizon label within the same horizon type). Adds `<col>_prev`,
    `prev_as_of_date` and `prev_snapshot_exists`."""
    prev = cur[KEY + ["as_of_date"] + value_cols].copy()
    prev["prev_as_of_date"] = prev["as_of_date"]
    prev["as_of_date"] = month_shift(prev["as_of_date"], -1)
    prev = prev.rename(columns={c: f"{c}_prev" for c in value_cols})
    out = cur.merge(prev, on=KEY + ["as_of_date"], how="left", validate="one_to_one")
    snaps = cur[["ric", "base", "as_of_date"]].drop_duplicates()
    snaps["as_of_date"] = month_shift(snaps["as_of_date"], -1)
    snaps["prev_snapshot_exists"] = True
    out = out.merge(snaps, on=["ric", "base", "as_of_date"], how="left", validate="many_to_one")
    out["prev_snapshot_exists"] = out["prev_snapshot_exists"].eq(True)
    return out


def consensus_revisions(cons: pd.DataFrame, scale: EstimateScale, issues: Issues) -> pd.DataFrame:
    c = cons[cons["base"].isin(config.REVISION_METRICS)].copy()
    c = c[["ric", "base", "horizon", "horizon_type", "as_of_date", "target_period_end", "value", "currency",
           "abrupt_scale_change_flag"]]
    j = match_previous_month(c, ["value", "currency", "abrupt_scale_change_flag"])
    nz, unavail = scale.near_zero(j["ric"], j["prev_as_of_date"], j["currency_prev"], j["value_prev"],
                                  per_share=False)
    nz_eps, unavail_eps = scale.near_zero(j["ric"], j["prev_as_of_date"], j["currency_prev"], j["value_prev"],
                                          per_share=True)
    is_eps = j["base"].eq("eps")
    nz = nz.where(~is_eps, nz_eps)
    val, flags = relative_change(j["value"], j["value_prev"], near_zero=nz)
    cur_mismatch = j["value_prev"].notna() & (j["currency"] != j["currency_prev"])
    abrupt = j["abrupt_scale_change_flag"].eq(True) | \
        j["abrupt_scale_change_flag_prev"].eq(True)
    val = val.mask(cur_mismatch | abrupt)
    flags = add_flag(flags, cur_mismatch, "currency_mismatch")
    flags = add_flag(flags, abrupt & j["value_prev"].notna(), "abrupt_scale_change_flag")
    flags = add_flag(flags, ~j["prev_snapshot_exists"], "no_previous_month_snapshot")
    flags = add_flag(flags, j["prev_snapshot_exists"] & j["value_prev"].isna(), "target_absent_in_previous_snapshot")
    j["revision"] = val
    j["flags"] = flags
    n_ab = int((abrupt & j["value_prev"].notna()).sum())
    if n_ab:
        issues.add("warning", "abrupt_scale_change_excluded", f"{n_ab} revisions involve an estimate flagged "
                   "abrupt_scale_change_flag (>5x same-target change, JCET CAPEX FY2015 / TEL CAPEX 2017-09); "
                   "set missing", signal="capex_revision_*", n=n_ab)
    roll = j["prev_snapshot_exists"] & j["value_prev"].isna()
    issues.add("info", "revision_target_matching",
               f"{int(j['value_prev'].notna().sum())} revisions matched on identical target periods; "
               f"{int(roll.sum())} have no same-target estimate in the previous snapshot (new target entered the "
               "horizon, e.g. a new FY1 after fiscal year end) and are missing",
               signal="*_revision_*", n=int(roll.sum()))
    return j


# --------------------------------------------------------------------------- #
# Expected growth
# --------------------------------------------------------------------------- #
def _attach_actual(df: pd.DataFrame, act: pd.DataFrame, target_col: str, suffix: str) -> pd.DataFrame:
    a = act[["ric", "target_period_end", "value", "currency", "currency_verified", "available_date"]].rename(
        columns={"target_period_end": target_col, "value": f"a_value{suffix}", "currency": f"a_currency{suffix}",
                 "currency_verified": f"a_cur_verified{suffix}", "available_date": f"a_available{suffix}"})
    return df.merge(a, on=["ric", target_col], how="left", validate="many_to_one")


def _base_checks(j: pd.DataFrame, suffix: str, flags: pd.Series) -> tuple[pd.Series, pd.Series]:
    present = j[f"a_value{suffix}"].notna()
    available = present & (j[f"a_available{suffix}"] <= j["as_of_date"])
    same_cur = available & (j[f"a_currency{suffix}"] == j["currency"])
    ok = same_cur
    flags = add_flag(flags, ~present, "base_actual_absent")
    flags = add_flag(flags, present & ~available, "base_actual_not_yet_available")
    flags = add_flag(flags, available & j[f"a_currency{suffix}"].isna(), "base_actual_currency_unverified")
    flags = add_flag(flags, available & j[f"a_currency{suffix}"].notna() & ~same_cur, "currency_mismatch")
    return ok, flags


def expected_growth(cons: pd.DataFrame, act_rev: pd.DataFrame, scale: EstimateScale,
                    issues: Issues) -> tuple[pd.DataFrame, pd.DataFrame]:
    rev = cons[cons["base"] == "revenue"][["ric", "horizon", "horizon_type", "as_of_date", "target_period_end",
                                           "value", "currency"]]
    # Quarterly: E_{m,T} / A_{T-4} - 1 (T-4 = same fiscal quarter one year earlier = T - 12 months).
    q = rev[rev["horizon"].isin(["FQ1", "FQ2"])].copy().reset_index(drop=True)
    q["base_target"] = month_shift(q["target_period_end"], 12)
    q = _attach_actual(q, act_rev, "base_target", "")
    ok, flags = _base_checks(q, "", empty_flags(q.index))
    nz, _ = scale.near_zero(q["ric"], q["as_of_date"], q["currency"], q["a_value"], per_share=False)
    g, gf = growth(q["value"], q["a_value"].where(ok), near_zero=nz)
    q["expected_growth"] = g
    q["flags"] = merge_flags(flags, gf)
    q["base_target_periods"] = q["base_target"].dt.strftime("%Y-%m-%d")

    # Annual: E_{m,FY1} / sum of the four I/B/E/S quarterly actuals of fiscal year T-1.
    y = rev[rev["horizon"] == "FY1"].copy().reset_index(drop=True)
    flags = empty_flags(y.index)
    oks, parts = [], []
    for i, back in enumerate((12, 15, 18, 21)):
        y[f"bt{i}"] = month_shift(y["target_period_end"], back)
        y = _attach_actual(y, act_rev, f"bt{i}", str(i))
        ok_i, flags = _base_checks(y, str(i), flags)
        oks.append(ok_i)
        parts.append(y[f"a_value{i}"])
    all_ok = pd.concat(oks, axis=1).all(axis=1)
    annual = sum(parts).where(all_ok)
    nz, _ = scale.near_zero(y["ric"], y["as_of_date"], y["currency"], annual, per_share=False)
    g, gf = growth(y["value"], annual, near_zero=nz)
    y["expected_growth"] = g
    y["flags"] = merge_flags(flags, gf)
    y["base_target_periods"] = y[["bt0", "bt1", "bt2", "bt3"]].apply(
        lambda r: ",".join(d.strftime("%Y-%m-%d") for d in r), axis=1)
    issues.add("warning", "annual_actual_construction",
               "Revenue^AnnualActual_{T-1} is not collected directly; it is constructed as the sum of the four "
               "I/B/E/S quarterly revenue actuals of fiscal year T-1 (all required, all available at m, same "
               "currency as the estimate). I/B/E/S annual actuals can differ from the sum of quarters.",
               signal="expected_revenue_growth_annual_fy1")
    return q, y


def realized_growth(act_rev: pd.DataFrame) -> pd.DataFrame:
    """I/B/E/S realized YoY revenue growth per reported quarter, with availability."""
    a = act_rev.copy()
    b = a[["ric", "target_period_end", "value", "currency", "available_date"]].rename(
        columns={"target_period_end": "base_target", "value": "b_value", "currency": "b_currency",
                 "available_date": "b_available"})
    a["base_target"] = month_shift(a["target_period_end"], 12)
    a = a.merge(b, on=["ric", "base_target"], how="left", validate="many_to_one")
    same = a["currency"].notna() & (a["currency"] == a["b_currency"])
    g, f = growth(a["value"].where(same), a["b_value"].where(same))
    a["realized_growth"] = g
    a["flags"] = add_flag(f, a["b_value"].notna() & ~same, "currency_mismatch_or_unverified")
    a["realized_available"] = combine_availability((a["available_date"], pd.Series(True, index=a.index)),
                                                   (a["b_available"], a["b_value"].notna()))
    return a


def realized_growth_asof(real: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """Latest-known realized growth at each snapshot date (newest reported quarter
    whose growth is available on or before m; max age = fundamentals limit)."""
    r = real.loc[real["realized_available"].notna(), ["ric", "target_period_end", "realized_growth",
                                                       "realized_available", "flags"]]
    r = r.sort_values(["ric", "realized_available", "target_period_end"], kind="mergesort")
    r["_cm"] = r.groupby("ric")["target_period_end"].cummax()
    r = r[r["target_period_end"] == r["_cm"]].drop_duplicates(["ric", "realized_available"], keep="last")
    s = snapshots.sort_values("as_of_date", kind="mergesort")
    out = pd.merge_asof(s, r.drop(columns="_cm").sort_values("realized_available"), left_on="as_of_date",
                        right_on="realized_available", by="ric", direction="backward",
                        tolerance=pd.Timedelta(days=config.MAX_AGE_DAYS["fundamentals"]))
    if (out["realized_available"] > out["as_of_date"]).any():
        raise ValueError("realized growth joined from the future")
    return out.rename(columns={"target_period_end": "realized_target_period_end", "flags": "realized_flags"})


# --------------------------------------------------------------------------- #
# Surprises
# --------------------------------------------------------------------------- #
def surprises(cons: pd.DataFrame, act: pd.DataFrame, base: str, scale: EstimateScale,
              issues: Issues) -> pd.DataFrame:
    c = cons[(cons["base"] == base) & (cons["horizon_type"] == "fiscal_quarter")][
        ["ric", "target_period_end", "as_of_date", "horizon", "value", "currency", "post_announcement_flag",
         "abrupt_scale_change_flag"]].rename(columns={"value": "e_value", "currency": "e_currency"})
    j = act.merge(c, on=["ric", "target_period_end"], how="left", validate="one_to_many")
    pre = j["as_of_date"] < j["report_date"]          # strictly before the announcement date
    pre &= ~j["post_announcement_flag"].eq(True)
    cand = j[pre].sort_values(["ric", "target_period_end", "as_of_date"], kind="mergesort")
    last = cand.drop_duplicates(["ric", "target_period_end"], keep="last")
    s = act.merge(last[["ric", "target_period_end", "as_of_date", "horizon", "e_value", "e_currency",
                        "abrupt_scale_change_flag"]], on=["ric", "target_period_end"], how="left",
                  validate="one_to_one")
    n_post = int((j["as_of_date"].notna() & ~pre).sum())
    flags = empty_flags(s.index)
    has_e = s["e_value"].notna()
    age = (s["report_date"] - s["as_of_date"]).dt.days
    stale = has_e & (age > config.SURPRISE_MAX_SNAPSHOT_AGE_DAYS)
    cur_unver = has_e & s["currency"].isna()
    cur_mis = has_e & s["currency"].notna() & (s["currency"] != s["e_currency"])
    abrupt = has_e & s["abrupt_scale_change_flag"].eq(True)
    nz, _ = scale.near_zero(s["ric"], s["as_of_date"], s["e_currency"], s["e_value"], per_share=(base == "eps"))
    val, f = relative_change(s["value"], s["e_value"], near_zero=nz)
    val = val.mask(stale | cur_unver | cur_mis | abrupt)
    flags = merge_flags(flags, f)
    flags = add_flag(flags, ~has_e, "no_pre_announcement_consensus")
    flags = add_flag(flags, stale, "pre_announcement_consensus_stale")
    flags = add_flag(flags, cur_unver, "actual_currency_unverified")
    flags = add_flag(flags, cur_mis, "currency_mismatch")
    flags = add_flag(flags, abrupt, "abrupt_scale_change_flag")
    flags = add_flag(flags, ~s["currency_verified"] & s["currency"].notna(), "actual_currency_inferred")
    s["surprise"] = val
    s["flags"] = flags
    s["snapshot_age_days"] = age
    issues.add("info", "surprise_pre_announcement_filter",
               f"{base}: {n_post} same-target snapshots dated on/after the report date excluded; "
               f"{int(has_e.sum())}/{len(s)} actuals have a pre-announcement consensus, "
               f"{int(stale.sum())} older than {config.SURPRISE_MAX_SNAPSHOT_AGE_DAYS} days excluded",
               signal=f"{base}_surprise", n=n_post)
    if (s["as_of_date"] >= s["report_date"]).any():
        raise ValueError("surprise uses a consensus dated on/after the announcement")
    return s


def attach_surprises(qf, s: pd.DataFrame, base: str, issues: Issues) -> None:
    """Attach surprises to fiscal periods via the I/B/E/S crosswalk
    (nominal_period_end == target_period_end, one-to-one)."""
    name = f"{base}_surprise"
    k = qf.df[["ric", "nominal_period_end"]].rename(columns={"nominal_period_end": "target_period_end"})
    j = k.merge(s[["ric", "target_period_end", "surprise", "available_date", "flags", "as_of_date", "report_date"]],
                on=["ric", "target_period_end"], how="left", validate="one_to_one")
    flags = add_flag(j["flags"].fillna(""), j["available_date"].isna(), "no_ibes_actual")
    qf.set(f"{name}__target_period_end", j["target_period_end"].where(j["available_date"].notna()).values)
    qf.set(f"{name}__estimate_as_of_date", j["as_of_date"].values)
    qf.set(f"{name}__report_date", j["report_date"].values)
    qf.add_signal(name, pd.Series(j["surprise"].values, index=qf.index),
                  pd.Series(j["available_date"].values, index=qf.index),
                  pd.Series(flags.values, index=qf.index), [0], SECTION)
    matched = set(zip(k["ric"], k["target_period_end"]))
    un = s[[(r, t) not in matched for r, t in zip(s["ric"], s["target_period_end"])]]
    issues.add("info", "surprise_crosswalk", f"{base}: {len(s) - len(un)} I/B/E/S actuals matched to fiscal periods; "
               f"{len(un)} unmatched (targets {un['target_period_end'].min().date() if len(un) else '-'}.."
               f"{un['target_period_end'].max().date() if len(un) else '-'}, before the fundamentals history; "
               f"{int(un['surprise'].notna().sum())} of them have a surprise)", signal=name, n=len(un))
