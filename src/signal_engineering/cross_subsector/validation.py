"""Integrity checks for cross-subsector outputs (critical failures block writing)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from signal_engineering.common import Issues, assign_period
from signal_engineering.cross_subsector import config
from signal_engineering.cross_subsector.interface import ContractError, validate_series

TOL = 1e-12


def run_checks(series: pd.DataFrame, signals: pd.DataFrame, relationships, registry: pd.DataFrame,
               mfg_detail: pd.DataFrame, companies: pd.DataFrame, spec_text: str, issues: Issues) -> None:
    # 1. Interface contract and point-in-time of subsector inputs.
    try:
        validate_series(series)
        issues.add("info", "series_contract", f"{len(series)} subsector input rows satisfy the interface contract")
    except ContractError as e:
        issues.add("critical", "series_contract", str(e))
    z = series["z"].notna()
    if (series.loc[z, "z_available_date"] > series.loc[z, "obs_date"]).any():
        issues.add("critical", "z_point_in_time", "z-score available after its observation date")
    if (series.loc[z, "z_history_start"] >= series.loc[z, "obs_date"]).any():
        issues.add("critical", "z_window", "z-score window includes the current or a later observation")
    if (series.loc[z, "z_n_history"] < config.MIN_HISTORY).any():
        issues.add("critical", "z_min_history", "z-score computed with fewer than MIN_HISTORY observations")
    # Repeated snapshots never inflate the history count.
    for key, g in series[series["form"] == "g"].groupby(["subsector", "metric"]):
        g = g.sort_values("obs_date")
        distinct = (g["value"].notna() & ~g["is_repeat_observation"].astype(bool)).cumsum().shift(1).fillna(0)
        if (g["z_n_history"] > np.minimum(distinct, config.LOOKBACK_L) + TOL).any():
            issues.add("critical", "z_repeat_exclusion", "history count exceeds distinct prior observations",
                       signal=".".join(key))
    sub = series[series["subsector"] != config.COMBINED]
    bad = sub["value"].notna() & ~sub["coverage_sufficient"].astype(bool)
    if bad.any():
        issues.add("critical", "coverage_rule", "aggregated value present despite insufficient coverage", n=int(bad.sum()))

    # 2. Signals: point in time, inputs, arithmetic.
    v = signals["value"].notna()
    if signals.loc[v, "available_date"].isna().any() or (signals.loc[v, "available_date"] > signals.loc[v, "obs_date"]).any():
        issues.add("critical", "signal_point_in_time", "signal value without availability or available after obs date")
    exp_av = signals[["first_available_date", "second_available_date"]].max(axis=1)
    raw = v & signals["transformation"].isin(["raw", "acceleration"])
    if (signals.loc[raw, "available_date"] != exp_av[raw]).any():
        issues.add("critical", "signal_availability_rule", "availability is not the latest input availability")
    if (v & (signals["first_value"].isna() | signals["second_value"].isna())).any():
        issues.add("critical", "both_inputs_required", "signal computed with a missing input")
    diff = (signals["first_value"] - signals["second_value"] - signals["value"]).abs()
    if (diff[v] > 1e-9).any():
        issues.add("critical", "spread_arithmetic", "value != first term - second term")
    if (signals["research_period"] != assign_period(signals["obs_date"])).any():
        issues.add("critical", "research_period", "research period label does not match observation date")
    if signals.duplicated(["obs_date", "signal"]).any():
        issues.add("critical", "duplicate_rows", "duplicate (obs_date, signal)")
    # Raw spreads never mix units (DIO change only appears standardized).
    if (signals["second_term"].str.endswith(".dio") & (signals["transformation"] != "standardized")).any():
        issues.add("critical", "unit_mixing", "raw spread subtracts a DIO change (days) from a growth rate")

    # 3. Registry completeness and specification coverage.
    expected = {r.signal_name(t) for r in relationships for t in r.transforms}
    computed = set(signals["signal"].unique())
    registered = set(registry["signal_name"])
    if not (expected == computed == registered):
        issues.add("critical", "registry", f"registry/computed mismatch: {sorted(expected ^ computed ^ registered)[:10]}")
    else:
        issues.add("info", "registry", f"{len(expected)} signals computed and registered")
    norm = re.sub(r"\s+", " ", spec_text)
    for r in relationships:
        if r.family != "demand_inventory_efficiency_gap" and r.title not in norm:
            issues.add("warning", "spec_relationship_title", f"relationship title not found in specification: {r.title}",
                       signal=r.name)

    # 4. Combined manufacturing CAPEX.
    if companies["ric"].duplicated().any():
        issues.add("critical", "combined_capex_double_count", "a company appears in more than one subsector")
    mfg = set(companies.loc[companies["subsector"].isin(config.MANUFACTURING_SUBSECTORS), "ric"])
    nonusd = companies[companies["ric"].isin(mfg) & (companies["fundamentals_currency"] != "USD")]
    if len(nonusd):
        issues.add("critical", "combined_capex_currency", f"non-USD fundamentals basis: {nonusd['ric'].tolist()}")
    for _, r in mfg_detail.iterrows():
        rics = [c.split("@")[0] for c in r["constituents"].split(";") if c]
        if len(rics) != len(set(rics)) or not set(rics) <= mfg:
            issues.add("critical", "combined_capex_constituents", "duplicate or non-manufacturing constituent",
                       first_date=r["obs_date"])
    gm = mfg_detail[(mfg_detail["form"] == "g") & mfg_detail["value"].notna()]
    recon = gm["sum_capex_t0_usd"] / gm["sum_capex_t4_usd"] - 1 - gm["value"]
    if (recon.abs() > 1e-9).any():
        issues.add("critical", "combined_capex_arithmetic", "combined growth != sum_t / sum_(t-4) - 1")
    issues.add("info", "combined_capex", f"{len(gm)} observation dates with combined manufacturing CAPEX growth")


def stale_impact(series: pd.DataFrame, issues: Issues) -> None:
    """Report observations made missing only because stale constituents were excluded (CS-U08)."""
    hit = series[series["flags"].str.contains("insufficient_coverage_due_to_stale", regex=False)]
    if len(hit):
        by = hit.groupby(["subsector", "metric", "form"])["obs_date"].apply(
            lambda d: ",".join(d.dt.strftime("%Y-%m")))
        issues.add("warning", "stale_exclusion_impact",
                   f"{len(hit)} subsector observations missing only because stale (>{config.STALE_DAYS}d) "
                   f"constituents were excluded (CS-U08): " + "; ".join(f"{'.'.join(k)}: {v}" for k, v in by.items()),
                   n=len(hit))
