"""Centralized company metadata, built only from verifiable sources.

Every attribute records where it came from. Attributes that cannot be
verified from collected data are left blank rather than hardcoded.
"""
from __future__ import annotations

import importlib.util

import pandas as pd

from preprocessing import config
from preprocessing.common import RunContext, log


def collector_universe() -> dict:
    """COMPANIES mapping from the market-data collector (no LSEG import needed)."""
    path = config.ROOT / "src" / "scripts" / "collect_market_data.py"
    spec = importlib.util.spec_from_file_location("_collect_market_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.COMPANIES


def build_companies(ctx: RunContext, market: pd.DataFrame, fundamentals: pd.DataFrame,
                    expectations: pd.DataFrame, ibes: pd.DataFrame, fye: pd.DataFrame,
                    capex_periodicity: pd.DataFrame,
                    historical_pe: pd.DataFrame) -> pd.DataFrame:
    log.info("Building company metadata")
    coll = collector_universe()
    rows = []
    for ric in config.UNIVERSE:
        sub = config.RIC_TO_SUBSECTOR[ric]
        name, coll_sub, coll_cur = coll.get(ric, (None, None, None))
        if coll_sub != sub:
            ctx.issue("critical", "companies", "subsector_mismatch",
                      f"configured {sub} vs collector {coll_sub}", ric=ric)
        suffix = ric.split(".")[-1]
        exch, exch_country = config.RIC_SUFFIX_EXCHANGE.get(suffix, (None, None))
        mk = market.loc[market["ric"] == ric]
        priced = mk.loc[mk["has_price"], "date"]
        trading_cur = mk["trading_currency"].dropna().unique()
        if len(trading_cur) != 1:
            ctx.issue("critical", "companies", "trading_currency", f"{trading_cur}", ric=ric)
        e_cur = expectations.loc[(expectations["ric"] == ric) & expectations["currency"].notna(), "currency"].unique()
        a_cur = ibes.loc[(ibes["ric"] == ric) & ibes["currency"].notna(), "currency"].unique()
        cur_set = set(e_cur) | set(a_cur)
        if len(cur_set) == 1:
            rep_cur, rep_src = cur_set.pop(), "I/B/E/S estimate & actual currency metadata"
        else:
            rep_cur, rep_src = None, f"unverified (conflicting or missing: {sorted(cur_set)})"
            ctx.issue("warning", "companies", "reporting_currency_unverified", rep_src, ric=ric)
        trading = trading_cur[0] if len(trading_cur) else None
        if rep_cur and trading and rep_cur != trading:
            ctx.issue("info", "companies", "trading_vs_reporting_currency",
                      f"trading {trading} vs reporting/estimate {rep_cur}", ric=ric)
        f = fundamentals.loc[fundamentals["ric"] == ric]
        fy = fye.set_index("ric")
        cp = capex_periodicity.set_index("ric")
        pe = historical_pe.loc[historical_pe["ric"] == ric, "date"]
        rows.append({
            "ric": ric, "company": f["company"].iloc[0] if len(f) else name,
            "subsector": sub, "exchange": exch, "exchange_country": exch_country,
            "exchange_source": "Refinitiv RIC suffix convention",
            "headquarters_country": None,
            "headquarters_source": "not verified (no collected source)",
            "trading_currency": trading,
            "trading_currency_source": "market_data_master.csv currency (collector config; prices in local units)",
            "reporting_currency": rep_cur, "reporting_currency_source": rep_src,
            "fundamentals_currency": "USD",
            "fundamentals_currency_source": "collect_fundamentals.py requests Curn=USD (provider-translated)",
            "fiscal_year_end_month": int(fy.loc[ric, "fiscal_year_end_month"]) if ric in fy.index else None,
            "fiscal_year_end_source": "modal month of I/B/E/S FY1 target_period_end",
            "fye_month_consistency": float(fy.loc[ric, "fye_month_consistency"]) if ric in fy.index else None,
            "capex_basis": cp.loc[ric, "capex_basis"] if ric in cp.index else None,
            "capex_cadence": cp.loc[ric, "capex_cadence"] if ric in cp.index else None,
            "first_market_date": mk["date"].min(), "last_market_date": mk["date"].max(),
            "first_price_date": priced.min(), "last_price_date": priced.max(),
            "listing_date_basis": "first observed TR.PriceClose (verified IPO/formation dates in data-quality log M01-M03)",
            "n_trading_days": int(len(priced)),
            "first_fiscal_period": f["fiscal_period_end"].min(), "last_fiscal_period": f["fiscal_period_end"].max(),
            "n_fiscal_periods": int(len(f)),
            "first_pe_date": pe.min(), "last_pe_date": pe.max(),
            "collector_company_name": name,
        })
    df = pd.DataFrame(rows)
    ctx.count("build", "companies", None, len(df))
    return df
