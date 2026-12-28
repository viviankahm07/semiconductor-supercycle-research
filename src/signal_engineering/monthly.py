"""Assemble the monthly company-level signal panel.

Grid = preprocessing monthly_company_panel (one row per company x month-end,
listed months only). Blocks:

* market momentum (Section 1.1) from daily USD total returns and month-end prices;
* expectation and uncertainty signals (Sections 1.5-1.6) computed per monthly
  snapshot and joined on the panel's ``expectations_as_of_date`` (the
  preprocessing as-of join with its 45-day limit);
* valuation (Section 1.7) from the panel's P/E and market cap;
* every quarterly signal, aligned by alignment.align_quarterly.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering import alignment, config, schema
from signal_engineering.common import FLAG_SEP, Issues, QFrame, merge_flags, tag_flags
from signal_engineering.expectations import realized_growth_asof

ID_COLS = ["ric", "company", "subsector", "month_end", "period", "is_listed", "eligible_for_market_analysis",
           "eligible_for_fundamental_analysis", "market_date", "expectations_as_of_date", "pe_date",
           "pe_available_date", "is_available_date", "bscf_available_date", "is_stale_flag", "bscf_stale_flag"]


def _pivot(df: pd.DataFrame, value: str, colname: pd.Series, flags: str | None = None):
    d = df.assign(_col=colname.values)
    if d.duplicated(["ric", "as_of_date", "_col"]).any():
        raise ValueError(f"{value}: duplicate snapshot rows for one signal")
    wide = d.pivot(index=["ric", "as_of_date"], columns="_col", values=value)
    if flags is None:
        return wide, None
    tagged = tag_flags(d[flags], d["_col"])
    fl = tagged[tagged != ""].groupby([d["ric"], d["as_of_date"]]).agg(FLAG_SEP.join)
    return wide, fl


def expectation_snapshots(est: dict, revisions: pd.DataFrame, exp_q: pd.DataFrame, exp_y: pd.DataFrame,
                          disp: pd.DataFrame, disp_chg: pd.DataFrame, realized: pd.DataFrame,
                          issues: Issues) -> pd.DataFrame:
    parts, flag_parts = [], []
    c = est["consensus"]
    tgt, _ = _pivot(c, "target_period_end", c["base"] + "_" + c["horizon"].str.lower() + "_target_period_end")
    parts.append(tgt)
    w, f = _pivot(revisions, "revision", revisions["base"] + "_revision_" + revisions["horizon"].str.lower(), "flags")
    parts.append(w), flag_parts.append(f)
    w, f = _pivot(exp_q, "expected_growth", "expected_revenue_growth_yoy_" + exp_q["horizon"].str.lower(), "flags")
    parts.append(w), flag_parts.append(f)
    w, f = _pivot(exp_y, "expected_growth", pd.Series("expected_revenue_growth_annual_fy1", index=exp_y.index), "flags")
    parts.append(w), flag_parts.append(f)
    d = disp[disp["target_period_end"].notna()]
    w, f = _pivot(d, "dispersion", d["base"] + "_dispersion_" + d["horizon"].str.lower(), "flags")
    parts.append(w), flag_parts.append(f)
    w, f = _pivot(disp_chg, "dispersion_change",
                  disp_chg["base"] + "_dispersion_change_" + disp_chg["horizon"].str.lower(), "change_flags")
    parts.append(w), flag_parts.append(f)
    n = est["analyst_count"]
    n = n[n["base"].isin(config.DISPERSION_METRICS)]
    w, _ = _pivot(n, "value", n["base"] + "_analyst_count_" + n["horizon"].str.lower())
    parts.append(w)
    snap = pd.concat(parts, axis=1)
    snap["expectation_flags"] = pd.concat(flag_parts, axis=1).apply(
        lambda r: FLAG_SEP.join(x for x in r if isinstance(x, str) and x), axis=1).reindex(snap.index).fillna("")
    snap = snap.reset_index()

    # Revenue growth expectation gap: g^Expected (configured horizon) - latest realized I/B/E/S YoY growth.
    rg = realized_growth_asof(realized, snap[["ric", "as_of_date"]])
    snap = snap.merge(rg[["ric", "as_of_date", "realized_growth", "realized_target_period_end",
                          "realized_available", "realized_flags"]], on=["ric", "as_of_date"], how="left",
                      validate="one_to_one")
    snap = snap.rename(columns={
        "realized_growth": "realized_revenue_growth_yoy_ibes",
        "realized_target_period_end": "realized_revenue_growth_yoy_ibes__target_period_end",
        "realized_available": "realized_revenue_growth_yoy_ibes__available_date"})
    gcol = f"expected_revenue_growth_yoy_{config.EXPECTATION_GAP_HORIZON.lower()}"
    snap["revenue_growth_expectation_gap"] = snap[gcol] - snap["realized_revenue_growth_yoy_ibes"]
    snap["expectation_flags"] = merge_flags(snap["expectation_flags"],
                                            tag_flags(snap["realized_flags"].fillna(""), "realized_revenue_growth_yoy_ibes"))
    return snap.drop(columns="realized_flags")


def assemble(monthly: pd.DataFrame, momentum: pd.DataFrame, snaps: pd.DataFrame, qf: QFrame,
             valuation_fn, issues: Issues) -> pd.DataFrame:
    base = monthly[ID_COLS].rename(columns={"period": "research_period"}).reset_index(drop=True)
    out = base.merge(momentum, on=["ric", "month_end"], how="left", validate="one_to_one")
    s = snaps.rename(columns={"as_of_date": "expectations_as_of_date"})
    out = out.merge(s, on=["ric", "expectations_as_of_date"], how="left", validate="many_to_one")
    if len(out) != len(monthly):
        raise ValueError("monthly row count changed")
    qnames = schema.names("quarterly")
    aligned = alignment.align_quarterly(qf, qnames, out[["ric", "month_end"]])
    val = valuation_fn(aligned["revenue_ttm_usd"])
    if not (val["ric"].values == out["ric"].values).all() or not (val["month_end"].values == out["month_end"].values).all():
        raise ValueError("valuation rows misaligned")
    out = pd.concat([out, val.drop(columns=["ric", "month_end"]), aligned], axis=1)
    out["signal_flags"] = merge_flags(out["momentum_flags"].fillna(""), out["expectation_flags"].fillna(""),
                                      out["valuation_flags"].fillna(""))
    out = out.drop(columns=["momentum_flags", "expectation_flags", "valuation_flags"])
    n_rep = int((out["expectations_as_of_date"] < out["month_end"]).sum())
    issues.add("info", "expectation_snapshot_reuse", f"{n_rep} month-ends use an earlier expectations snapshot "
               "(preprocessing as-of join, <= 45 days); signals are those of that snapshot, not new observations",
               signal="1.5/1.6 monthly signals", n=n_rep)
    return out
