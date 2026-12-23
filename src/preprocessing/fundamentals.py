"""Clean quarterly fundamentals.

Key findings encoded here (see data-quality log P-series):
  * All monetary values were requested with Curn=USD, Scale=0, so they are
    already full-unit USD translated by LSEG. They are not reconverted.
  * TR.CapitalExpenditures with Frq=FQ returns FISCAL-YEAR-TO-DATE cumulative
    cash-flow values for every company (resets in fiscal Q1). Tokyo Electron
    reports CAPEX only semiannually (fiscal Q2 = H1 YTD, fiscal Q4 = FY YTD).
    The raw signed value is preserved; a sign-normalized YTD column and a
    derived standalone-period column are added, never forward-filled.
  * The income-statement announcement date is used for income-statement
    items only. Balance-sheet and cash-flow items use a conservative
    availability date (see config).
  * *_calc_date fields sometimes equal the fiscal period end itself (e.g. GFS
    2020, ASE 2017) and therefore are not used as availability dates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing import config
from preprocessing.common import (RunContext, assert_unique, assign_period, log, nearest_month_end,
                                  next_session, read_raw_csv)

DATASET = "fundamentals"
IS_METRICS = ["revenue_usd", "cogs_usd", "gross_profit_usd", "gross_margin_pct"]
BS_METRICS = ["inventory_usd", "ppe_net_usd"]
CF_METRICS = ["capex_usd"]
RAW_METRICS = ["revenue_usd", "cogs_usd", "inventory_usd", "gross_profit_usd", "capex_usd",
               "ppe_net_usd", "gross_margin_pct"]


def fiscal_calendar(fpe: pd.Series, fye_month: pd.Series) -> pd.DataFrame:
    """Fiscal quarter (1-4) and fiscal year from period end and FYE month.

    The nominal month is the nearest calendar month end, which handles
    52/53-week fiscal calendars."""
    nominal = nearest_month_end(fpe)
    m = nominal.dt.month
    k = (m - fye_month) % 12
    quarter = np.where(k == 0, 4, k // 3)
    aligned = (k % 3 == 0)
    fy = np.where(m <= fye_month, nominal.dt.year, nominal.dt.year + 1)
    return pd.DataFrame({"nominal_period_end": nominal,
                         "fiscal_quarter": pd.Series(quarter, index=fpe.index).where(aligned).astype("Int64"),
                         "fiscal_year": pd.Series(fy, index=fpe.index).astype("Int64"),
                         "quarter_alignment_ok": aligned})


def capex_periodicity(df: pd.DataFrame) -> pd.DataFrame:
    """Diagnose whether reported CAPEX behaves as fiscal-YTD cumulative.

    For a YTD series, |CAPEX| should rise between consecutive periods of the
    same fiscal year and fall at the fiscal-year boundary."""
    rows = []
    for ric, g in df.sort_values("fiscal_period_end").groupby("ric"):
        g = g.dropna(subset=["capex_usd"])
        a = g["capex_usd"].abs().values
        fy = g["fiscal_year"].values
        within = [a[i] >= a[i - 1] for i in range(1, len(a)) if fy[i] == fy[i - 1]]
        boundary = [a[i] < a[i - 1] for i in range(1, len(a)) if fy[i] != fy[i - 1]]
        quarters = sorted(g["fiscal_quarter"].dropna().astype(int).unique())
        within_share = float(np.mean(within)) if within else np.nan
        boundary_share = float(np.mean(boundary)) if boundary else np.nan
        cadence = "semiannual" if quarters == [2, 4] else ("quarterly" if quarters == [1, 2, 3, 4] else f"irregular:{quarters}")
        ytd = (within_share >= 0.9) and (boundary_share >= 0.8)
        rows.append({"ric": ric, "capex_obs": len(a), "reported_fiscal_quarters": ",".join(map(str, quarters)),
                     "capex_cadence": cadence, "within_fy_increase_share": within_share,
                     "fy_boundary_decrease_share": boundary_share,
                     "capex_basis": "fiscal_ytd_cumulative" if ytd else "unverified"})
    return pd.DataFrame(rows)


def derive_capex(df: pd.DataFrame, periodicity: pd.DataFrame) -> pd.DataFrame:
    """Add sign-normalized YTD CAPEX and the derived standalone period value."""
    df = df.copy()
    basis = df["ric"].map(periodicity.set_index("ric")["capex_basis"])
    cadence = df["ric"].map(periodicity.set_index("ric")["capex_cadence"])
    df["capex_reported_basis"] = basis
    df["capex_reporting_cadence"] = cadence
    # Cash outflows are reported negative. Investment = -reported. A positive
    # reported value (net disposal inflow) would become negative and is flagged.
    df["capex_ytd_outflow_usd"] = -df["capex_usd"]
    df["capex_positive_reported_flag"] = df["capex_usd"] > 0

    df["capex_period_usd"] = np.nan
    df["capex_period_months"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["capex_derivation"] = pd.Series(pd.NA, index=df.index, dtype="object")
    step = cadence.map({"quarterly": 1, "semiannual": 2})
    df = df.sort_values(["ric", "fiscal_period_end"], kind="mergesort")
    for ric, g in df.groupby("ric", sort=False):
        if g["capex_reported_basis"].iloc[0] != "fiscal_ytd_cumulative":
            df.loc[g.index, "capex_derivation"] = "not_derived_basis_unverified"
            continue
        s = int(step.loc[g.index[0]])
        lookup = {(int(fy), int(q)): (i, v) for i, fy, q, v in
                  zip(g.index, g["fiscal_year"], g["fiscal_quarter"], g["capex_ytd_outflow_usd"])
                  if pd.notna(fy) and pd.notna(q)}
        for i, fy, q, v in zip(g.index, g["fiscal_year"], g["fiscal_quarter"], g["capex_ytd_outflow_usd"]):
            if pd.isna(v):
                df.at[i, "capex_derivation"] = "missing_reported_value"
                continue
            if pd.isna(q):
                df.at[i, "capex_derivation"] = "fiscal_quarter_unknown"
                continue
            q, fy = int(q), int(fy)
            if q == s:  # first reported period of the fiscal year: YTD == period
                df.at[i, "capex_period_usd"] = v
                df.at[i, "capex_period_months"] = 3 * s
                df.at[i, "capex_derivation"] = "first_period_of_fiscal_year"
                continue
            prev = lookup.get((fy, q - s))
            if prev is None or pd.isna(prev[1]):
                df.at[i, "capex_derivation"] = "prior_ytd_missing"
                continue
            df.at[i, "capex_period_usd"] = v - prev[1]
            df.at[i, "capex_period_months"] = 3 * s
            df.at[i, "capex_derivation"] = "ytd_difference"
    df["capex_period_negative_flag"] = df["capex_period_usd"] < 0
    return df


def clean_fundamentals(ctx: RunContext, calendars: dict, fye: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    log.info("Cleaning fundamentals")
    raw = read_raw_csv(config.RAW_FILES["fundamentals"], dtype={"ric": str})
    ctx.count("load", DATASET, None, len(raw), "fundamentals_master.csv")
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    date_cols = ["fiscal_period_end", "income_statement_announcement_date"] + [c for c in df if c.endswith("_calc_date")]
    for c in date_cols:
        before = df[c].notna().sum()
        df[c] = pd.to_datetime(df[c], format="%Y-%m-%d", errors="coerce")
        if df[c].notna().sum() != before:
            ctx.issue("critical", DATASET, "invalid_date", f"{c}: unparseable values")
    for c in RAW_METRICS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    unknown = sorted(set(df["ric"]) - set(config.UNIVERSE))
    if unknown:
        ctx.issue("critical", DATASET, "unexpected_company", f"{unknown}")
    wrong = df.loc[df["subsector"] != df["ric"].map(config.RIC_TO_SUBSECTOR), "ric"].unique()
    if len(wrong):
        ctx.issue("critical", DATASET, "unexpected_subsector", f"{sorted(wrong)}")
    df = df.sort_values(["ric", "fiscal_period_end"], kind="mergesort").reset_index(drop=True)
    assert_unique(ctx, df, config.PRIMARY_KEYS["fundamentals"], DATASET)

    # Currency / scale verification.
    if set(df["currency"].dropna()) != {"USD"}:
        ctx.issue("critical", DATASET, "currency_inconsistency", f"currencies: {set(df['currency'])}")
    df = df.rename(columns={"currency": "value_currency"})
    df["value_scale"] = "units"
    df["currency_conversion"] = "LSEG Curn=USD at request time (provider translation; method unverified, F11)"
    small = df["revenue_usd"].abs() < config.FUNDAMENTAL_SCALE_MIN_USD
    for ric, n in df.loc[small].groupby("ric").size().items():
        ctx.issue("warning", DATASET, "possible_scale_issue", f"{n} periods with revenue < $100k", n, ric)
    gm = 100 * df["gross_profit_usd"] / df["revenue_usd"].where(df["revenue_usd"] > 0)
    gm_bad = ~np.isclose(gm, df["gross_margin_pct"], equal_nan=True, atol=1e-6)
    if gm_bad.any():
        ctx.issue("critical", DATASET, "gross_margin_mismatch", f"{int(gm_bad.sum())} rows")
    gp_check = (df["revenue_usd"] - df["cogs_usd"] - df["gross_profit_usd"]).abs() > 0.01 * df["revenue_usd"].abs()
    df["gross_profit_identity_flag"] = gp_check.fillna(False)
    if gp_check.any():
        ctx.issue("info", DATASET, "gross_profit_identity",
                  f"{int(gp_check.sum())} periods where revenue - COGS differs from gross profit by >1% "
                  "(provider standardization; values kept)", int(gp_check.sum()))

    # Fiscal calendar.
    fye_map = fye.set_index("ric")["fiscal_year_end_month"]
    missing_fye = sorted(set(df["ric"]) - set(fye_map.index))
    if missing_fye:
        ctx.issue("critical", DATASET, "missing_fiscal_year_end", f"{missing_fye}")
    df["fiscal_year_end_month"] = df["ric"].map(fye_map).astype("Int64")
    cal = fiscal_calendar(df["fiscal_period_end"], df["fiscal_year_end_month"])
    df = pd.concat([df, cal], axis=1)
    if (~df["quarter_alignment_ok"]).any():
        bad = df.loc[~df["quarter_alignment_ok"], ["ric", "fiscal_period_end"]]
        ctx.issue("warning", DATASET, "fiscal_quarter_misaligned",
                  f"{len(bad)} periods do not fall on a fiscal quarter end: {bad.values.tolist()[:5]}", len(bad))
    dup_fq = df.dropna(subset=["fiscal_quarter"]).duplicated(["ric", "fiscal_year", "fiscal_quarter"], keep=False)
    if dup_fq.any():
        ctx.issue("critical", DATASET, "duplicate_fiscal_quarter", f"{int(dup_fq.sum())} rows share ric/FY/FQ")
    df = df.drop(columns="quarter_alignment_ok")

    # Gaps in the quarterly sequence (not filled).
    gap = df.groupby("ric")["fiscal_period_end"].diff().dt.days
    df["days_since_prev_period"] = gap
    df["sequence_gap_flag"] = gap > 120
    for ric, n in df.loc[df["sequence_gap_flag"]].groupby("ric").size().items():
        ctx.issue("warning", DATASET, "fiscal_sequence_gap", f"{n} gaps > 120 days between reported periods", n, ric)

    # CAPEX.
    periodicity = capex_periodicity(df)
    df = derive_capex(df, periodicity)
    for _, r in periodicity.iterrows():
        sev = "info" if r["capex_basis"] == "fiscal_ytd_cumulative" else "warning"
        ctx.issue(sev, DATASET, "capex_periodicity",
                  f"{r['capex_basis']} ({r['capex_cadence']}; within-FY increase {r['within_fy_increase_share']:.0%}, "
                  f"FY-boundary decrease {r['fy_boundary_decrease_share']:.0%})", ric=r["ric"])
    n_neg = int(df["capex_period_negative_flag"].sum())
    if n_neg:
        ctx.issue("warning", DATASET, "capex_negative_period",
                  f"{n_neg} derived standalone CAPEX values are negative (YTD fell within a fiscal year: "
                  "restatement or reclassification)", n_neg)
    if df["capex_positive_reported_flag"].any():
        ctx.issue("warning", DATASET, "capex_positive_reported", f"{int(df['capex_positive_reported_flag'].sum())} rows")

    # Missing values: preserved, cause documented.
    df["missing_cause"] = ""
    sa = (df["capex_reporting_cadence"] == "semiannual") & df["capex_usd"].isna() & df["fiscal_quarter"].isin([1, 3])
    df.loc[sa, "missing_cause"] += "capex:not_reported_semiannual_filer;"
    meta_inv = df["ric"].isin(["META.O"]) & df["inventory_usd"].isna()
    df.loc[meta_inv, "missing_cause"] += "inventory:not_applicable_no_inventory_reported;"
    no_ann = df["income_statement_announcement_date"].isna()
    df.loc[no_ann, "missing_cause"] += "announcement_date:not_returned_by_provider;"
    other = df[RAW_METRICS].isna().any(axis=1) & (df["missing_cause"] == "")
    df.loc[other, "missing_cause"] = "provider_returned_no_value(unverified)"
    df["missing_cause"] = df["missing_cause"].replace("", pd.NA)

    # Announcement timing.
    ann = df["income_statement_announcement_date"]
    df["announcement_lag_days"] = (ann - df["fiscal_period_end"]).dt.days
    df["missing_announcement_flag"] = ann.isna()
    df["late_announcement_flag"] = df["announcement_lag_days"] > config.LATE_ANNOUNCEMENT_DAYS
    df["severely_delayed_announcement_flag"] = df["announcement_lag_days"] > config.SEVERE_ANNOUNCEMENT_DAYS
    df["announcement_before_period_end_flag"] = df["announcement_lag_days"] < 0
    first_trade = {r: c[0] for r, c in calendars.items() if len(c)}
    ft = pd.to_datetime(df["ric"].map(first_trade))
    df["announced_before_listing_flag"] = ann.notna() & (ann < ft)
    df["period_before_listing_flag"] = df["fiscal_period_end"] < ft
    for flag, sev in [("missing_announcement_flag", "warning"), ("severely_delayed_announcement_flag", "warning"),
                      ("late_announcement_flag", "info"), ("announcement_before_period_end_flag", "critical"),
                      ("announced_before_listing_flag", "info"), ("period_before_listing_flag", "info")]:
        for ric, n in df.loc[df[flag]].groupby("ric").size().items():
            ctx.issue(sev, DATASET, flag, f"{n} periods", n, ric)
    calc_eq_fpe = (df["revenue_usd_calc_date"] == df["fiscal_period_end"])
    df["calc_date_equals_period_end_flag"] = calc_eq_fpe
    if calc_eq_fpe.any():
        ctx.issue("info", DATASET, "calc_date_not_availability",
                  f"{int(calc_eq_fpe.sum())} rows where revenue calc_date equals the fiscal period end; "
                  "calc_date is not used as an availability date", int(calc_eq_fpe.sum()))

    # Point-in-time availability.
    df["is_available_date"], df["is_availability_basis"] = next_session(ann, df["ric"], calendars)
    deadline = np.where(df["fiscal_quarter"].fillna(0).astype(int) == 4, config.BS_CF_DEADLINE_DAYS_FISCAL_Q4,
                        config.BS_CF_DEADLINE_DAYS_INTERIM)
    deadline_date = df["fiscal_period_end"] + pd.to_timedelta(deadline, unit="D")
    dl_session, _ = next_session(deadline_date, df["ric"], calendars, strictly_after=False)
    df["bs_cf_deadline_session"] = dl_session
    df["bs_cf_available_date"] = df[["is_available_date", "bs_cf_deadline_session"]].max(axis=1).where(ann.notna())
    df["bs_cf_availability_basis"] = np.where(
        ann.isna(), None,
        np.where(df["bs_cf_deadline_session"] > df["is_available_date"],
                 "conservative_filing_deadline", "income_statement_release"))
    df["pit_eligible"] = df["is_available_date"].notna()
    n_inel = int((~df["pit_eligible"]).sum())
    if n_inel:
        ctx.issue("warning", DATASET, "no_reliable_availability_date",
                  f"{n_inel} periods kept in cleaned data but excluded from point-in-time panels", n_inel)

    df["period_by_fiscal_end"] = assign_period(df["fiscal_period_end"])
    df["period_by_availability"] = assign_period(df["is_available_date"])
    df["reporting_state"] = df.pop("reporting_state_requested").map({"Orig": "original_as_reported_requested"})
    df["restatement_status"] = "unverified (ReportingState=Orig requested; vintage integrity not demonstrated, F12)"
    df["source_file"] = config.RAW_FILES["fundamentals"].name
    calc_cols = [c for c in df.columns if c.endswith("_calc_date")]
    cols = (["ric", "company", "subsector", "fiscal_period_end", "nominal_period_end", "fiscal_year",
             "fiscal_quarter", "fiscal_year_end_month", "income_statement_announcement_date",
             "announcement_lag_days", "is_available_date", "is_availability_basis", "bs_cf_available_date",
             "bs_cf_availability_basis", "pit_eligible", "period_by_fiscal_end", "period_by_availability",
             "value_currency", "value_scale", "currency_conversion"]
            + RAW_METRICS
            + ["capex_reported_basis", "capex_reporting_cadence", "capex_ytd_outflow_usd", "capex_period_usd",
               "capex_period_months", "capex_derivation", "capex_period_negative_flag", "capex_positive_reported_flag",
               "missing_cause", "missing_announcement_flag", "late_announcement_flag",
               "severely_delayed_announcement_flag", "announcement_before_period_end_flag",
               "announced_before_listing_flag", "period_before_listing_flag", "calc_date_equals_period_end_flag",
               "gross_profit_identity_flag", "days_since_prev_period", "sequence_gap_flag",
               "reporting_state", "restatement_status"] + calc_cols + ["source_file"])
    df = df[cols].sort_values(["ric", "fiscal_period_end"], kind="mergesort").reset_index(drop=True)
    ctx.count("clean", DATASET, len(raw), len(df))
    if len(df) != len(raw):
        raise RuntimeError("fundamentals row count changed")
    # Raw values must be untouched.
    chk = raw.sort_values(["ric", "fiscal_period_end"]).reset_index(drop=True)
    for c in RAW_METRICS:
        if not np.allclose(pd.to_numeric(chk[c]), df[c], equal_nan=True, rtol=0, atol=0):
            raise RuntimeError(f"raw metric {c} altered during cleaning")
    return df, periodicity
