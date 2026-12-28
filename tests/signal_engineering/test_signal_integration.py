"""Integration tests on the real processed datasets (computed in memory)."""
import numpy as np
import pandas as pd
import pytest

from signal_engineering import config, schema


def test_inputs_unchanged(real_run):
    before, after = real_run["hashes"]
    assert before == after and len(before) > 0


def test_no_critical_issues(real_run):
    assert real_run["issues"].criticals() == []


def test_no_duplicate_observations(real_run):
    q, m = real_run["res"]["quarterly"], real_run["res"]["monthly"]
    assert not q.duplicated(["ric", "fiscal_period_end", "signal"]).any()
    assert not m.duplicated(["ric", "month_end"]).any()
    assert len(q) == real_run["res"]["n_fiscal_rows"] * len(schema.names("quarterly"))
    assert len(m) == len(real_run["data"]["monthly"])


def test_schema_covers_every_signal(real_run):
    q, m = real_run["res"]["quarterly"], real_run["res"]["monthly"]
    assert set(q["signal"]) == set(schema.names("quarterly"))
    for n in schema.names("monthly") + schema.names("quarterly"):
        assert n in m.columns
    assert len(schema.registry()) == len(set(r["signal_name"] for r in schema.registry()))


def test_point_in_time_monthly(real_run):
    m = real_run["res"]["monthly"]
    for n in schema.names("quarterly"):
        av = m[n + "__available_date"]
        assert (av.dropna() <= m.loc[av.notna(), "month_end"]).all(), n
        assert ((m["month_end"] - av).dt.days.dropna() <= config.MAX_AGE_DAYS["fundamentals"]).all(), n
        assert not (m[n].notna() & av.isna()).any(), n
    assert (m["expectations_as_of_date"].dropna() <= m.loc[m["expectations_as_of_date"].notna(), "month_end"]).all()
    assert (m["pe_available_date"].dropna() <= m.loc[m["pe_available_date"].notna(), "month_end"]).all()
    for k in config.MOMENTUM_WINDOWS_MONTHS:
        w = m[f"total_return_usd_{k}m__window_end"]
        assert (w.dropna() <= m.loc[w.notna(), "month_end"]).all()


def test_point_in_time_quarterly(real_run):
    q = real_run["res"]["quarterly"]
    data = real_run["data"]["quarterly"]
    assert (q["available_date"].dropna() >= q.loc[q["available_date"].notna(), "fiscal_period_end"]).all()
    # every fundamental signal is available no earlier than its own period's block availability
    j = q.merge(data[["ric", "fiscal_period_end", "is_available_date", "bs_cf_available_date"]],
                on=["ric", "fiscal_period_end"], how="left", validate="many_to_one")
    fund = j[~j["signal"].str.endswith("_surprise") & j["available_date"].notna()]
    assert (fund["available_date"] >= fund["is_available_date"]).all()
    bs_sigs = [s for s in schema.names("quarterly") if s.startswith(("inventory", "ppe", "capex", "dio", "cogs_inv"))]
    b = fund[fund["signal"].isin(bs_sigs)]
    assert (b["available_date"] >= b["bs_cf_available_date"]).all()
    s = q[q["signal"].str.endswith("_surprise") & q["value"].notna()]
    assert (s["estimate_as_of_date"] < s["report_date"]).all()
    assert (s["available_date"] > s["report_date"]).all()


def test_monthly_values_are_repeats_of_quarterly_observations(real_run):
    """Monthly rows carry the value of the identified source fiscal period; repeated
    months are the same observation, never a new one."""
    q, m = real_run["res"]["quarterly"], real_run["res"]["monthly"]
    for n in ["revenue_growth_yoy", "inventory_turnover", "capex_intensity", "eps_surprise"]:
        src = m[["ric", n, n + "__source_period_end"]].dropna(subset=[n + "__source_period_end"])
        ref = q[q["signal"] == n][["ric", "fiscal_period_end", "value"]]
        j = src.merge(ref, left_on=["ric", n + "__source_period_end"], right_on=["ric", "fiscal_period_end"],
                      how="left", validate="many_to_one")
        assert np.allclose(j[n].fillna(-9e99), j["value"].fillna(-9e99)), n
        distinct = src.groupby("ric")[n + "__source_period_end"].nunique().sum()
        assert distinct <= len(ref)


def test_research_period_labels(real_run):
    from signal_engineering.common import assign_period
    q, m = real_run["res"]["quarterly"], real_run["res"]["monthly"]
    assert (assign_period(q["available_date"]) == q["research_period"]).all()
    assert (assign_period(m["month_end"]) == m["research_period"]).all()
    # a December 2021 fiscal quarter whose signal became available in 2022 is labelled testing
    x = q[(q["fiscal_period_end"].dt.year == 2021) & (q["available_date"] >= "2022-01-01")]
    assert len(x) and (x["research_period"] == "testing").all()


def test_no_reset_at_period_boundaries(real_run):
    q = real_run["res"]["quarterly"]
    x = q[(q["signal"] == "revenue_growth_yoy") & (q["research_period"] == "testing") &
          q["input_fiscal_periods"].str.contains("2021Q") & q["value"].notna()]
    assert x["ric"].nunique() >= 20
    m = real_run["res"]["monthly"]
    jan22 = m[m["month_end"] == "2022-01-31"]
    assert jan22["relative_pe"].notna().sum() >= 15          # windows reach back into 2019-2021


def test_cross_company_leakage(real_run):
    """Perturbing one company's inputs leaves every other company's signals unchanged."""
    from signal_engineering.common import Issues
    from signal_engineering.run_company_signals import compute
    data = {k: v.copy() for k, v in real_run["data"].items()}
    target = "NVDA.O"
    q = data["quarterly"]
    for c in ("revenue_usd", "cogs_usd", "inventory_usd", "capex_period_usd", "ppe_net_usd"):
        q.loc[q["ric"] == target, c] *= 3.0
    e = data["expectations"]
    e.loc[e["ric"] == target, "value"] *= 1.7
    a = data["ibes_actuals"]
    a.loc[a["ric"] == target, "value"] *= 0.5
    d = data["daily"]
    d.loc[d["ric"] == target, "total_return_usd_decimal"] *= 2.0
    mp = data["monthly"]
    mp.loc[mp["ric"] == target, ["historical_pe", "market_cap_usd", "close_price_usd"]] *= 1.3
    res = compute(data, Issues())
    base = real_run["res"]
    keep_q = base["quarterly"]["ric"] != target
    pd.testing.assert_frame_equal(base["quarterly"][keep_q].reset_index(drop=True),
                                  res["quarterly"][res["quarterly"]["ric"] != target].reset_index(drop=True))
    keep_m = base["monthly"]["ric"] != target
    pd.testing.assert_frame_equal(base["monthly"][keep_m].reset_index(drop=True),
                                  res["monthly"][res["monthly"]["ric"] != target].reset_index(drop=True))
    changed = res["quarterly"].loc[res["quarterly"]["ric"] == target, "value"]
    orig = base["quarterly"].loc[base["quarterly"]["ric"] == target, "value"]
    assert not np.allclose(changed.fillna(0).to_numpy(), orig.fillna(0).to_numpy())


@pytest.mark.parametrize("sig_name", ["capex_growth_qoq", "capex_accel_yoy"])
def test_tokyo_electron_sequential_capex_undefined(real_run, sig_name):
    q = real_run["res"]["quarterly"]
    t = q[(q["ric"] == "8035.T") & (q["signal"] == sig_name)]
    assert t["value"].isna().all()
    y = q[(q["ric"] == "8035.T") & (q["signal"] == "capex_growth_yoy")]
    assert y["value"].notna().sum() >= 20


def test_meta_has_no_inventory_signals(real_run):
    q = real_run["res"]["quarterly"]
    assert q[(q["ric"] == "META.O") & q["signal"].isin(["inventory_turnover", "dio_days"])]["value"].isna().all()
