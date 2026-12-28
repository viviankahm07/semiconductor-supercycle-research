"""Signal schema registry (one entry per output signal).

The registry is the single source of truth for signal names; the pipeline
fails if a computed signal is missing from it or a registered signal is not
computed.
"""
from __future__ import annotations

import pandas as pd

from signal_engineering import config

Q = "quarterly_signals.csv (native); monthly_signals.csv (aligned)"
M = "monthly_signals.csv"
QP = "quarterly_fundamentals_panel"
NZ = (f"zero or negative denominator -> missing (flag zero_denominator / negative_denominator); |denominator| < "
      f"{config.NEAR_ZERO_USD_AMOUNT:g} USD kept and flagged near_zero_denominator")
LAGS = "lags resolved by (fiscal_year, fiscal_quarter); an absent fiscal period gives a missing value (lag_period_absent), rows are never shifted across gaps"
NEVER = "never imputed, interpolated or forward-filled at native frequency"
ALIGN = (f"monthly: backward as-of on the signal availability date, newest known fiscal period, max age "
         f"{config.MAX_AGE_DAYS['fundamentals']} days (stale > {config.FUNDAMENTALS_STALE_DAYS} days: see "
         "is_stale_flag / bscf_stale_flag)")
AV = {
    "is": "latest income-statement availability date (first trading session strictly after the announcement) of every fiscal period used",
    "bs": "latest balance-sheet/cash-flow availability date (later of IS availability and period end + 45 days, +90 for fiscal Q4) of every fiscal period used",
    "capex": "latest BS/CF availability date of every fiscal period used, including the prior-YTD period differenced to derive standalone CAPEX",
    "mixed": "latest of all income-statement and balance-sheet/cash-flow availability dates of every input",
}
VAR = {
    "revenue": ("revenue_usd", "is", "Revenue", "Realized demand and business expansion.", "all 23"),
    "cogs": ("cogs_usd", "is", "COGS", "Cost of producing and selling goods.", "all 23"),
    "inventory": ("inventory_usd", "bs", "Inventory", "Accumulation of inventory throughout the production cycle.",
                  "22 (META.O reports no inventory, F03)"),
    "capex": ("capex_period_usd", "capex", "CAPEX", "Investment in future production capacity and infrastructure.",
              "all 23 (Tokyo Electron semiannual: 6-month periods compared only with 6-month periods)"),
    "ppe": ("ppe_net_usd", "bs", "PP&E", "Existing net productive asset base.", "all 23"),
}
ALSO = {"inventory_growth_yoy": "1.2", "capex_growth_qoq": "1.4", "capex_growth_yoy": "1.4",
        "capex_accel_yoy": "1.4", "ppe_growth_yoy": "1.4"}


def _row(**kw) -> dict:
    kw.setdefault("also_in_sections", "")
    kw.setdefault("notes", "")
    return kw


def registry() -> list[dict]:
    rows: list[dict] = []
    # ---------------- 1.1 fundamental growth and acceleration ----------------
    for p, (col, av, label, interp, appl) in VAR.items():
        capex_note = ("Standalone-period CAPEX (capex_period_usd, YTD difference), never YTD; periods of different "
                      "length are not compared. " if p == "capex" else "")
        for kind, k in (("qoq", 1), ("yoy", 4)):
            semi = (p == "capex" and kind == "qoq")
            rows.append(_row(
                signal_name=f"{p}_growth_{kind}", section="1.1", also_in_sections=ALSO.get(f"{p}_growth_{kind}", ""),
                signal_category="growth",
                mathematical_formula=f"g = X_t / X_(t-{k}) - 1, X = {col}",
                economic_interpretation=f"{label} {'short-term' if k == 1 else 'annual (seasonality-controlled)'} growth. {interp}",
                input_variables=f"{col}(t), {col}(t-{k})", source_dataset=QP, native_calculation_frequency="quarterly",
                output_files=Q, units="decimal fraction (0.10 = +10%)",
                availability_methodology=AV[av] + "; " + ALIGN,
                applicable_companies=("22 (Tokyo Electron: undefined, t-1 is never a reported CAPEX period)" if semi else appl),
                missing_data_rules=f"missing if either input is missing; {LAGS}; {NZ}; {NEVER}",
                notes=capex_note))
        for kind, lags in (("qoq", "t, t-1, t-2"), ("yoy", "t, t-1, t-4, t-5")):
            semi = p == "capex"
            rows.append(_row(
                signal_name=f"{p}_accel_{kind}", section="1.1",
                also_in_sections=ALSO.get(f"{p}_accel_{kind}", ""), signal_category="acceleration",
                mathematical_formula=f"A = g^{kind.upper()}_t - g^{kind.upper()}_(t-1), X = {col}",
                economic_interpretation=f"Whether {label} {'short-term' if kind == 'qoq' else 'annual'} growth is strengthening or weakening.",
                input_variables=f"{col} at {lags}", source_dataset=QP, native_calculation_frequency="quarterly",
                output_files=Q, units="difference of decimal growth rates",
                availability_methodology=AV[av] + "; " + ALIGN,
                applicable_companies=("22 (Tokyo Electron: undefined, g_(t-1) never exists for a semiannual filer)" if semi else appl),
                missing_data_rules=f"missing if either growth rate is missing; {LAGS}; {NEVER}",
                notes=capex_note + ("Section 1.4 'CAPEX Acceleration' = capex_accel_yoy." if f"{p}_accel_{kind}" == "capex_accel_yoy" else "")))
    # ---------------- 1.1 market momentum ----------------
    for k in config.MOMENTUM_WINDOWS_MONTHS:
        rows.append(_row(
            signal_name=f"total_return_usd_{k}m", section="1.1", signal_category="market_momentum",
            mathematical_formula=f"R = prod_(d in (d_(m-{k}), d_m]) (1 + r_d) - 1, r_d = daily USD total return",
            economic_interpretation=f"{k}-month cumulative USD investment performance incl. dividends (primary momentum signal; control/benchmark, not a supply-demand signal).",
            input_variables="daily_market_panel.total_return_usd_decimal; monthly_company_panel.market_date",
            source_dataset="daily_market_panel, monthly_company_panel", native_calculation_frequency="monthly (from daily returns)",
            output_files=M, units="decimal fraction",
            availability_methodology="observation date: end-of-day returns through d_m = last priced day on/before month end (<= 10 days)",
            applicable_companies="all 23 (from listing + window length)",
            missing_data_rules="missing if either anchor day has no price within 10 days or any priced day in the window lacks a USD total return; never interpolated across suspensions; windows spanning a trading gap flagged window_contains_trading_gap",
            notes="Window endpoints in <signal>__window_start / __window_end."))
        rows.append(_row(
            signal_name=f"price_return_usd_{k}m", section="1.1", signal_category="market_momentum",
            mathematical_formula=f"R = P_m / P_(m-{k}) - 1, P = month-end USD close price",
            economic_interpretation=f"{k}-month USD price momentum (excludes dividends; secondary to total return).",
            input_variables="monthly_company_panel.close_price_usd", source_dataset="monthly_company_panel",
            native_calculation_frequency="monthly", output_files=M, units="decimal fraction",
            availability_methodology="observation date (month-end close, priced within 10 days)",
            applicable_companies="all 23 (from listing + window length)",
            missing_data_rules="missing if either price is missing; non-positive price invalid",
            notes="USD prices chosen for comparability with USD total returns; the specification does not state the price currency."))
    # ---------------- 1.2 inventory ----------------
    inv_appl = VAR["inventory"][4]
    rows += [
        _row(signal_name="inventory_absorption_gap", section="1.2", signal_category="inventory_dynamics",
             mathematical_formula="S = g^Revenue_t - g^Inv_t (YoY growth rates)",
             economic_interpretation="Positive: revenue growth outpaces inventory growth (improving demand relative to inventory accumulation).",
             input_variables="revenue_growth_yoy, inventory_growth_yoy", source_dataset=QP,
             native_calculation_frequency="quarterly", output_files=Q, units="difference of decimal growth rates",
             availability_methodology=AV["mixed"] + "; " + ALIGN, applicable_companies=inv_appl,
             missing_data_rules=f"missing if either growth rate is missing; {NEVER}",
             notes="g^Revenue taken as YoY to match g^Inv (YoY); the specification writes g_t without a horizon."),
        _row(signal_name="cogs_inventory_growth_gap", section="1.2", signal_category="inventory_dynamics",
             mathematical_formula="S = g^COGS_t - g^Inv_t (YoY growth rates)",
             economic_interpretation="Inventory consumption vs accumulation on a cost basis.",
             input_variables="cogs_growth_yoy, inventory_growth_yoy", source_dataset=QP,
             native_calculation_frequency="quarterly", output_files=Q, units="difference of decimal growth rates",
             availability_methodology=AV["mixed"] + "; " + ALIGN, applicable_companies=inv_appl,
             missing_data_rules=f"missing if either growth rate is missing; {NEVER}", notes="YoY horizon as above."),
        _row(signal_name="inventory_turnover", section="1.2", signal_category="inventory_dynamics",
             mathematical_formula="IT = COGS_t / ((Inv_t + Inv_(t-1)) / 2)",
             economic_interpretation="Times average inventory is consumed through COGS during the fiscal quarter; rising = faster absorption.",
             input_variables="cogs_usd(t), inventory_usd(t), inventory_usd(t-1)", source_dataset=QP,
             native_calculation_frequency="quarterly", output_files=Q, units="turns per fiscal quarter",
             availability_methodology=AV["mixed"] + "; " + ALIGN, applicable_companies=inv_appl,
             missing_data_rules=f"both inventory values required; {LAGS}; {NZ}; {NEVER}"),
        _row(signal_name="dio_days", section="1.2", signal_category="inventory_dynamics",
             mathematical_formula="DIO = ((Inv_t + Inv_(t-1)) / 2) / COGS_t * D_t",
             economic_interpretation="Days of inventory held relative to cost of sales; rising = slower absorption.",
             input_variables="inventory_usd(t, t-1), cogs_usd(t), fiscal_period_end(t, t-1)", source_dataset=QP,
             native_calculation_frequency="quarterly", output_files=Q, units="days",
             availability_methodology=AV["mixed"] + "; " + ALIGN, applicable_companies=inv_appl,
             missing_data_rules=f"D_t = actual calendar days between consecutive fiscal period ends (52/53-week calendars vary 84-98 days); {LAGS}; {NZ}; {NEVER}"),
        _row(signal_name="dio_change_qoq", section="1.2", signal_category="inventory_dynamics",
             mathematical_formula="dDIO = DIO_t - DIO_(t-1)",
             economic_interpretation="Short-term change in inventory absorption efficiency.",
             input_variables="dio_days(t), dio_days(t-1)", source_dataset=QP, native_calculation_frequency="quarterly",
             output_files=Q, units="days", availability_methodology=AV["mixed"] + "; " + ALIGN,
             applicable_companies=inv_appl, missing_data_rules=f"{LAGS}; {NEVER}"),
        _row(signal_name="dio_change_yoy", section="1.2", signal_category="inventory_dynamics",
             mathematical_formula="dDIO = DIO_t - DIO_(t-4)",
             economic_interpretation="Annual change in inventory absorption efficiency.",
             input_variables="dio_days(t), dio_days(t-4)", source_dataset=QP, native_calculation_frequency="quarterly",
             output_files=Q, units="days", availability_methodology=AV["mixed"] + "; " + ALIGN,
             applicable_companies=inv_appl, missing_data_rules=f"{LAGS}; {NEVER}"),
    ]
    # ---------------- 1.3 profitability ----------------
    gm_note = "Gross margin is a decimal fraction; differences are in fraction units (0.01 = 1 percentage point)."
    rows += [
        _row(signal_name="gross_profit_usd", section="1.3", signal_category="profitability",
             mathematical_formula="GP = Revenue_t - COGS_t", economic_interpretation="Profit remaining after direct costs of goods sold.",
             input_variables="revenue_usd(t), cogs_usd(t)", source_dataset=QP, native_calculation_frequency="quarterly",
             output_files=Q, units="USD", availability_methodology=AV["is"] + "; " + ALIGN, applicable_companies="all 23",
             missing_data_rules=f"missing if revenue or COGS missing; {NEVER}",
             notes="Computed from revenue and COGS as specified; cross-checked against provider gross_profit_usd (validation_issues)."),
        _row(signal_name="gross_margin", section="1.3", signal_category="profitability",
             mathematical_formula="GM = GP_t / Revenue_t", economic_interpretation="Share of revenue retained after COGS.",
             input_variables="gross_profit_usd(t), revenue_usd(t)", source_dataset=QP, native_calculation_frequency="quarterly",
             output_files=Q, units="decimal fraction", availability_methodology=AV["is"] + "; " + ALIGN,
             applicable_companies="all 23", missing_data_rules=f"{NZ}; {NEVER}", notes=gm_note),
        _row(signal_name="gross_margin_change_qoq", section="1.3", signal_category="profitability",
             mathematical_formula="dGM = GM_t - GM_(t-1)", economic_interpretation="Near-term improvement or deterioration in profitability.",
             input_variables="gross_margin(t, t-1)", source_dataset=QP, native_calculation_frequency="quarterly",
             output_files=Q, units="decimal fraction difference (0.01 = 1 pp)", availability_methodology=AV["is"] + "; " + ALIGN,
             applicable_companies="all 23", missing_data_rules=f"{LAGS}; {NEVER}", notes=gm_note),
        _row(signal_name="gross_margin_change_yoy", section="1.3", signal_category="profitability",
             mathematical_formula="dGM = GM_t - GM_(t-4)", economic_interpretation="Annual change in profitability (seasonality-controlled).",
             input_variables="gross_margin(t, t-4)", source_dataset=QP, native_calculation_frequency="quarterly",
             output_files=Q, units="decimal fraction difference (0.01 = 1 pp)", availability_methodology=AV["is"] + "; " + ALIGN,
             applicable_companies="all 23", missing_data_rules=f"{LAGS}; {NEVER}", notes=gm_note),
        _row(signal_name="gross_margin_accel", section="1.3", signal_category="profitability",
             mathematical_formula="A^GM = dGM^YoY_t - dGM^YoY_(t-1)", economic_interpretation="Whether margin improvement is accelerating or decelerating.",
             input_variables="gross_margin(t, t-1, t-4, t-5)", source_dataset=QP, native_calculation_frequency="quarterly",
             output_files=Q, units="decimal fraction difference (0.01 = 1 pp)", availability_methodology=AV["is"] + "; " + ALIGN,
             applicable_companies="all 23", missing_data_rules=f"{LAGS}; {NEVER}", notes=gm_note),
    ]
    # ---------------- 1.4 capacity ----------------
    rows += [
        _row(signal_name="capex_intensity", section="1.4", signal_category="capacity_investment",
             mathematical_formula="CI = CAPEX_t / Revenue_t (revenue over the same months as the CAPEX period)",
             economic_interpretation="Investment expenditure relative to the scale of business activity.",
             input_variables="capex_period_usd(t), revenue_usd(t) [Tokyo Electron: revenue_usd(t) + revenue_usd(t-1)]",
             source_dataset=QP, native_calculation_frequency="quarterly", output_files=Q, units="ratio (USD/USD)",
             availability_methodology=AV["mixed"] + " (incl. prior-YTD CAPEX period); " + ALIGN,
             applicable_companies="all 23", missing_data_rules=f"{NZ}; {NEVER}",
             notes="Compatible periods: Tokyo Electron's 6-month CAPEX is divided by the revenue of the same 6 months (flag semiannual_capex_matched_to_two_quarter_revenue)."),
        _row(signal_name="capex_intensity_change_yoy", section="1.4", signal_category="capacity_investment",
             mathematical_formula="dCI = CI_t - CI_(t-4)", economic_interpretation="Change in capital investment intensity.",
             input_variables="capex_intensity(t, t-4)", source_dataset=QP, native_calculation_frequency="quarterly",
             output_files=Q, units="ratio difference", availability_methodology=AV["mixed"] + "; " + ALIGN,
             applicable_companies="all 23", missing_data_rules=f"{LAGS}; {NEVER}"),
        _row(signal_name="capex_to_lagged_ppe", section="1.4", signal_category="capacity_investment",
             mathematical_formula="S^Investment = CAPEX_t / PPE_(t-1)",
             economic_interpretation="New investment relative to the existing asset base.",
             input_variables="capex_period_usd(t), ppe_net_usd(t-1)", source_dataset=QP,
             native_calculation_frequency="quarterly", output_files=Q, units="ratio (USD/USD)",
             availability_methodology=AV["capex"] + "; " + ALIGN, applicable_companies="all 23",
             missing_data_rules=f"{LAGS}; {NZ}; {NEVER}",
             notes="Formula implemented exactly; Tokyo Electron's numerator covers 6 months (flag semiannual_capex_numerator_6m), so its level is not comparable with quarterly filers."),
        _row(signal_name="revenue_ppe_growth_gap", section="1.4", signal_category="capacity_investment",
             mathematical_formula="S^Capacity = g^Revenue_t - g^PPE_t (YoY growth rates)",
             economic_interpretation="Revenue growth outpacing growth in the productive asset base (asset productivity / capacity pressure).",
             input_variables="revenue_growth_yoy, ppe_growth_yoy", source_dataset=QP, native_calculation_frequency="quarterly",
             output_files=Q, units="difference of decimal growth rates", availability_methodology=AV["mixed"] + "; " + ALIGN,
             applicable_companies="all 23", missing_data_rules=f"missing if either growth rate is missing; {NEVER}",
             notes="g^Revenue taken as YoY to match g^PPE (YoY)."),
    ]
    # ---------------- 1.5 expectations ----------------
    for x, label in (("revenue", "Revenue"), ("eps", "EPS"), ("capex", "CAPEX")):
        for h in config.HORIZONS:
            rows.append(_row(
                signal_name=f"{x}_revision_{h.lower()}", section="1.5", signal_category="consensus_revision",
                mathematical_formula="Revision = (E_(m,T) - E_(m-1,T)) / |E_(m-1,T)|, same target period T",
                economic_interpretation=f"Change in the {h} {label} consensus; positive = improving expectations.",
                input_variables=f"expectations {x}_consensus at month-ends m and m-1 for target T",
                source_dataset="expectations", native_calculation_frequency="monthly", output_files=M,
                units="decimal fraction",
                availability_methodology="snapshot as_of_date (month-end calc date); monthly row uses expectations_as_of_date (<= 45 days)",
                applicable_companies=("all 23; FQ CAPEX sparse (E02: ACMR, Amkor, JCET, TEL, ASML)" if x == "capex" else "all 23"),
                missing_data_rules=("matched on (company, metric, horizon type, target_period_end); previous snapshot must be the "
                                    "previous calendar month-end; missing when the target was not in the previous snapshot "
                                    "(horizon roll), currencies differ, or either estimate has abrupt_scale_change_flag; "
                                    "zero |E_(m-1)| invalid; near-zero flagged (amounts < 1e6 USD, EPS < 0.1% of price); " + NEVER),
                notes=f"Target period in {x}_{h.lower()}_target_period_end."))
    rows += [
        _row(signal_name=f"expected_revenue_growth_yoy_{h.lower()}", section="1.5", signal_category="expected_growth",
             mathematical_formula="g = E^Revenue_(m,T) / Revenue^Actual_(T-4) - 1",
             economic_interpretation=f"Anticipated annual revenue growth for the {h} fiscal quarter.",
             input_variables=f"expectations revenue_consensus {h}; ibes_actuals revenue_actual for T-4 (= T - 12 months)",
             source_dataset="expectations, ibes_actuals", native_calculation_frequency="monthly", output_files=M,
             units="decimal fraction",
             availability_methodology="snapshot as_of_date; the base actual's availability date must be <= m",
             applicable_companies="all 23",
             missing_data_rules="missing if the base actual is absent, not yet available at m, or in another/unverified currency; zero base invalid; " + NEVER,
             notes="I/B/E/S actual used (same analyst-comparable basis and native currency as the estimate), not fundamentals revenue_usd.")
        for h in ("FQ1", "FQ2")]
    rows += [
        _row(signal_name="expected_revenue_growth_annual_fy1", section="1.5", signal_category="expected_growth",
             mathematical_formula="g = E^Revenue_(m,FY1) / Revenue^AnnualActual_(T-1) - 1",
             economic_interpretation="Anticipated annual revenue growth for the next fiscal year.",
             input_variables="expectations revenue_consensus FY1; ibes_actuals revenue_actual for the 4 fiscal quarters of FY T-1",
             source_dataset="expectations, ibes_actuals", native_calculation_frequency="monthly", output_files=M,
             units="decimal fraction", availability_methodology="snapshot as_of_date; all four base actuals available <= m",
             applicable_companies="all 23",
             missing_data_rules="all four quarterly actuals required (same currency, available at m); " + NEVER,
             notes="UNRESOLVED: no annual actual is collected; Revenue^AnnualActual is the SUM of four I/B/E/S quarterly actuals."),
        _row(signal_name="realized_revenue_growth_yoy_ibes", section="1.5", signal_category="expected_growth_component",
             mathematical_formula="g^Realized = Actual_(T_r) / Actual_(T_r - 4) - 1, T_r = latest reported quarter at m",
             economic_interpretation="Most recently realized YoY revenue growth (component of the expectation gap).",
             input_variables="ibes_actuals revenue_actual", source_dataset="ibes_actuals", native_calculation_frequency="monthly",
             output_files=M, units="decimal fraction",
             availability_methodology="latest of both actuals' availability dates; newest reported quarter known at m; max age 200 days",
             applicable_companies="all 23", missing_data_rules="same currency required; " + NEVER,
             notes="Component, defined for S^Expectations (U05). Source target in realized_revenue_growth_yoy_ibes__target_period_end."),
        _row(signal_name="revenue_growth_expectation_gap", section="1.5", signal_category="expected_growth",
             mathematical_formula="S = g^ExpectedRevenue_m - g^RealizedRevenue_m",
             economic_interpretation="Whether analysts expect revenue growth to strengthen or weaken relative to recently realized growth.",
             input_variables=f"expected_revenue_growth_yoy_{config.EXPECTATION_GAP_HORIZON.lower()}, realized_revenue_growth_yoy_ibes",
             source_dataset="expectations, ibes_actuals", native_calculation_frequency="monthly", output_files=M,
             units="difference of decimal growth rates", availability_methodology="snapshot as_of_date; realized component available <= m",
             applicable_companies="all 23", missing_data_rules="missing if either component is missing; " + NEVER,
             notes=f"UNRESOLVED (U05): horizon of g^Expected = {config.EXPECTATION_GAP_HORIZON}; g^Realized = latest I/B/E/S YoY revenue growth."),
    ]
    for x, label in (("revenue", "sales"), ("eps", "profitability")):
        rows.append(_row(
            signal_name=f"{x}_surprise", section="1.5", signal_category="surprise",
            mathematical_formula="Surprise = (Actual_T - E_(last,T)) / |E_(last,T)|",
            economic_interpretation=f"Whether realized {label} exceeded (positive) or fell below consensus.",
            input_variables=f"ibes_actuals {x}_actual; expectations {x}_consensus for target T (fiscal-quarter horizons)",
            source_dataset="ibes_actuals, expectations", native_calculation_frequency="quarterly (per reported fiscal quarter)",
            output_files=Q, units="decimal fraction",
            availability_methodology="I/B/E/S actual availability (next session after report date); " + ALIGN,
            applicable_companies="all 23",
            missing_data_rules=(f"E_last = latest monthly snapshot for T dated strictly before the report date (post-announcement "
                                f"snapshots excluded), no older than {config.SURPRISE_MAX_SNAPSHOT_AGE_DAYS} days (U04); same "
                                "currency required; actuals without provider currency excluded (U06); zero |E| invalid; " + NEVER),
            notes="Monthly-snapshot surprise (E07), not the final pre-announcement consensus. Snapshot date in estimate_as_of_date."))
    # ---------------- 1.6 uncertainty ----------------
    for x, label in (("revenue", "revenue"), ("eps", "profitability")):
        for h in config.HORIZONS:
            hl = h.lower()
            rows.append(_row(
                signal_name=f"{x}_dispersion_{hl}", section="1.6", signal_category="analyst_uncertainty",
                mathematical_formula="D = sigma_(m,T) / |mu_(m,T)|",
                economic_interpretation=f"Relative analyst disagreement on future {label} ({h}).",
                input_variables=f"expectations {x}_stddev, {x}_consensus, {x}_analyst_count ({h})",
                source_dataset="expectations", native_calculation_frequency="monthly", output_files=M, units="ratio",
                availability_methodology="snapshot as_of_date; monthly row uses expectations_as_of_date (<= 45 days)",
                applicable_companies="all 23",
                missing_data_rules=(f"missing with fewer than {config.DISPERSION_MIN_ANALYSTS} analysts, stddev without "
                                    "currency (E14) or currency mismatch; zero |mu| invalid; 2-analyst values flagged "
                                    "stddev_unreliable_flag_n_lt_3; " + NEVER)))
            rows.append(_row(
                signal_name=f"{x}_dispersion_change_{hl}", section="1.6", signal_category="analyst_uncertainty",
                mathematical_formula="dD = D_(m,T) - D_(m-1,T), same target period T",
                economic_interpretation=f"Increase (decrease) in disagreement on future {label} ({h}).",
                input_variables=f"{x}_dispersion at m and m-1 for target T", source_dataset="expectations",
                native_calculation_frequency="monthly", output_files=M, units="ratio difference",
                availability_methodology="snapshot as_of_date", applicable_companies="all 23",
                missing_data_rules="matched on identical target and horizon type in the previous calendar month-end snapshot; " + NEVER))
            rows.append(_row(
                signal_name=f"{x}_analyst_count_{hl}", section="1.6", signal_category="analyst_coverage",
                mathematical_formula="N_(m,T)", economic_interpretation="Number of analysts contributing to the consensus (consensus reliability indicator).",
                input_variables=f"expectations {x}_analyst_count ({h})", source_dataset="expectations",
                native_calculation_frequency="monthly", output_files=M, units="analysts",
                availability_methodology="snapshot as_of_date", applicable_companies="all 23", missing_data_rules=NEVER))
    # ---------------- 1.7 valuation ----------------
    L, n = config.VALUATION_LOOKBACK_MONTHS, config.VALUATION_MIN_OBS
    pe_av = "P/E availability date (vendor date) <= month end, max age 45 days (monthly panel)"
    rows += [
        _row(signal_name="pe_ratio", section="1.7", signal_category="valuation",
             mathematical_formula="PE_m = Price_m / TrailingEPS_m (provider TR.PE)", economic_interpretation="Price paid per unit of trailing earnings (control variable).",
             input_variables="monthly_company_panel.historical_pe", source_dataset="monthly_company_panel, historical_pe (flags)",
             native_calculation_frequency="monthly", output_files=M, units="multiple (x)", availability_methodology=pe_av,
             applicable_companies="all 23 (missing in loss-making months)",
             missing_data_rules="missing when the provider P/E is not meaningful; repeated_value_flag values excluded; carried-forward values flagged",
             notes="Provider ratio used; trailing EPS is not collected so Price/TrailingEPS is not recomputed (V06)."),
        _row(signal_name="earnings_yield", section="1.7", signal_category="valuation",
             mathematical_formula="EY_m = 1 / PE_m", economic_interpretation="Trailing earnings per unit of price.",
             input_variables="pe_ratio", source_dataset="monthly_company_panel", native_calculation_frequency="monthly",
             output_files=M, units="decimal fraction", availability_methodology=pe_av, applicable_companies="all 23",
             missing_data_rules="missing when P/E is missing (negative earnings not recoverable from TR.PE)"),
        _row(signal_name="relative_pe", section="1.7", signal_category="valuation",
             mathematical_formula=f"RelativePE_m = PE_m / Median(PE_(m-L), ..., PE_(m-1)), L = {L}",
             economic_interpretation="Valuation premium (>1) or discount (<1) relative to the company's own history.",
             input_variables="pe_ratio history", source_dataset="monthly_company_panel", native_calculation_frequency="monthly",
             output_files=M, units="ratio", availability_methodology=pe_av + "; window strictly before m",
             applicable_companies="all 23",
             missing_data_rules=f"requires >= {n} distinct vendor observations in the {L} calendar months before m; carried-forward and repeated values not counted; " + NEVER,
             notes=f"UNRESOLVED (U01/U02): L = {L} months, minimum {n} observations; configurable, not tuned. Window count in pe_window_obs."),
        _row(signal_name="pe_zscore", section="1.7", signal_category="valuation",
             mathematical_formula=f"z = (PE_m - mu_(m-1)) / sigma_(m-1), mu/sigma over PE_(m-L..m-1), L = {L}",
             economic_interpretation="How unusual current valuation is relative to the company's historical distribution.",
             input_variables="pe_ratio history", source_dataset="monthly_company_panel", native_calculation_frequency="monthly",
             output_files=M, units="standard deviations (sample, ddof=1)", availability_methodology=pe_av + "; window strictly before m",
             applicable_companies="all 23", missing_data_rules=f"as relative_pe; sigma = 0 invalid; " + NEVER,
             notes="Signal-specific historical standardization defined in Section 1.7; no general standardization is applied."),
        _row(signal_name="sales_yield", section="1.7", signal_category="valuation",
             mathematical_formula="SY_m = Revenue^TTM_m / MarketCap_m", economic_interpretation="Trailing twelve-month revenue per unit of market value (optional signal).",
             input_variables="revenue_ttm_usd (aligned), monthly_company_panel.market_cap_usd", source_dataset=f"{QP}, monthly_company_panel",
             native_calculation_frequency="monthly", output_files=M, units="ratio (USD/USD)",
             availability_methodology="TTM revenue: latest IS availability of the four quarters, aligned as quarterly signals; market cap: month-end (<= 10 days)",
             applicable_companies="all 23", missing_data_rules="four consecutive fiscal quarters required; market cap <= 0 invalid; " + NEVER),
        _row(signal_name="revenue_ttm_usd", section="1.7", signal_category="valuation_component",
             mathematical_formula="Revenue^TTM = sum_(k=0..3) Revenue_(t-k)", economic_interpretation="Trailing twelve-month revenue (component of sales yield).",
             input_variables="revenue_usd(t..t-3)", source_dataset=QP, native_calculation_frequency="quarterly",
             output_files=Q, units="USD", availability_methodology=AV["is"] + "; " + ALIGN, applicable_companies="all 23",
             missing_data_rules=f"four consecutive fiscal quarters required; {LAGS}; {NEVER}"),
    ]
    return rows


def schema_frame(coverage_by_signal: pd.DataFrame | None = None) -> pd.DataFrame:
    df = pd.DataFrame(registry())
    if df["signal_name"].duplicated().any():
        raise ValueError("duplicate signal names in registry")
    if coverage_by_signal is not None:
        df = df.merge(coverage_by_signal, on="signal_name", how="left", validate="one_to_one")
    cols = ["signal_name", "section", "also_in_sections", "signal_category", "mathematical_formula",
            "economic_interpretation", "input_variables", "source_dataset", "native_calculation_frequency",
            "output_files", "units", "availability_methodology", "applicable_companies", "missing_data_rules", "notes"]
    extra = [c for c in df.columns if c not in cols]
    return df[cols + extra]


def names(frequency: str) -> list[str]:
    q = {"quarterly", "quarterly (per reported fiscal quarter)"}
    return [r["signal_name"] for r in registry()
            if (r["native_calculation_frequency"] in q) == (frequency == "quarterly")]
