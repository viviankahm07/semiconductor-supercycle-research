"""Within-subsector signal catalogue (Section 2.2) and per-subsector selection.

Quarterly aggregates are defined by SPECS: the company-level monetary
COMPONENTS they need (value of a variable at native fiscal lag k, e.g.
``revenue_t4`` = revenue four fiscal quarters before the period a company
contributes) and a function of the component SUMS over the matched
constituent set (companies with every component valid). Growth, acceleration,
ratio changes and growth gaps are therefore always formed on one common
constituent set (2.1), and a change in membership cannot create artificial
growth.

Selection per subsector (2.2 "Application Across Subsectors"):

* company-level signals the researcher RETAINED in that subsector's exploratory
  document (parsed read-only from its final summary table);
* within-subsector inputs REQUIRED by Section 3 (derived from the cross-
  subsector relationship definitions), kept even if deprioritized;
* monetary aggregates (2.1 "Aggregate Monetary Values") used by those signals;
* valuation and momentum CONTROLS (2.2) and analyst-coverage diagnostics for
  retained dispersion signals.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from signal_engineering.within_subsector import config

# --------------------------------------------------------------------------- #
# Component library
# --------------------------------------------------------------------------- #
VARIABLES = {"revenue": "revenue_usd", "cogs": "cogs_usd", "inventory": "inventory_usd",
             "capex": "capex_input", "ppe": "ppe_net_usd"}
# derived per company: gp_tk = revenue_tk - cogs_tk ; avginv_tk = (inv_tk + inv_t(k+1)) / 2 ;
# cogsday_tk = cogs_tk / D_tk (D within QUARTER_DAYS_RANGE)


def c(var: str, k: int) -> str:
    return f"{var}_t{k}"


def _ratio(num: float, den: float) -> tuple[float, str | None]:
    if not np.isfinite(num) or not np.isfinite(den):
        return np.nan, None
    if den <= 0:
        return np.nan, "non_positive_denominator_sum"
    return num / den, None


def _growth(S: dict, var: str, k0: int, k1: int) -> tuple[float, str | None]:
    r, f = _ratio(S[c(var, k0)], S[c(var, k1)])
    return r - 1.0, f


def _first_flag(*fs):
    return next((f for f in fs if f), None)


@dataclass
class Spec:
    name: str                      # = company-level counterpart name where one exists
    family: str
    kind: str                      # level | growth | acceleration | ratio | ratio_change | growth_gap
    components: list[str]
    fn: Callable[[dict], tuple[float, str | None]]
    formula: str
    units: str
    company_fn: Callable[[dict], float] | None = None   # per-company counterpart (breadth / dispersion / median)
    dominance_component: str | None = None              # nonnegative monetary component for dominance
    signed: bool = True
    rule: str = ""


def _co_growth(var, k0, k1):
    def f(r):
        b = r[c(var, k1)]
        return r[c(var, k0)] / b - 1.0 if b > 0 else np.nan
    return f


def _co_ratio(num, den):
    def f(r):
        d = den(r)
        return num(r) / d if d > 0 else np.nan
    return f


SPECS: dict[str, Spec] = {}


def _add(spec: Spec) -> None:
    assert spec.name not in SPECS, spec.name
    SPECS[spec.name] = spec


# Growth and acceleration (2.1, 2.2 Growth and Acceleration) ----------------------
_FAMILY_OF = {"revenue": "growth", "cogs": "growth", "inventory": "inventory_dynamics",
              "capex": "capacity_investment", "ppe": "capacity_investment"}
_LEVEL_NAME = {"revenue": "revenue_usd", "cogs": "cogs_usd", "inventory": "inventory_usd",
               "capex": "capex_period_usd", "ppe": "ppe_net_usd"}
for var in VARIABLES:
    fam = _FAMILY_OF[var]
    _add(Spec(_LEVEL_NAME[var], fam, "level", [c(var, 0)], lambda S, v=var: (S[c(v, 0)], None),
              f"X_(A,t) = sum_(i in V) {var}_(i,t)", "USD", dominance_component=c(var, 0), signed=False,
              rule="sum of valid constituent USD values (2.1)"))
    for kind, k in (("qoq", 1), ("yoy", 4)):
        _add(Spec(f"{var}_growth_{kind}", fam, "growth", [c(var, 0), c(var, k)],
                  lambda S, v=var, k=k: _growth(S, v, 0, k),
                  f"g = sum_(i in M) {var}_(i,t) / sum_(i in M) {var}_(i,t-{k}) - 1, M = matched set",
                  "decimal fraction", company_fn=_co_growth(var, 0, k), dominance_component=c(var, 0),
                  rule="growth of matched aggregate monetary values (2.1)"))
    _add(Spec(f"{var}_accel_yoy", fam, "acceleration", [c(var, 0), c(var, 4), c(var, 1), c(var, 5)],
              lambda S, v=var: (lambda a, b: (a[0] - b[0], _first_flag(a[1], b[1])))(_growth(S, v, 0, 4),
                                                                                    _growth(S, v, 1, 5)),
              f"a = g_t - g_(t-1); g_t = sum {var}_(t)/sum {var}_(t-4) - 1, g_(t-1) = sum {var}_(t-1)/sum {var}_(t-5) - 1 "
              "over one common constituent set (WS-A01)", "decimal fraction (pp when x100)",
              company_fn=lambda r, v=var: _co_growth(v, 0, 4)(r) - _co_growth(v, 1, 5)(r),
              dominance_component=c(var, 0), rule="change in matched aggregate YoY growth, common set (2.1)"))

# Inventory dynamics (2.2) ---------------------------------------------------------


def _gap(a, b):
    def f(S):
        ga, fa = _growth(S, a, 0, 4)
        gb, fb = _growth(S, b, 0, 4)
        return ga - gb, _first_flag(fa, fb)
    return f


_add(Spec("inventory_absorption_gap", "inventory_dynamics", "growth_gap",
          [c("revenue", 0), c("revenue", 4), c("inventory", 0), c("inventory", 4)], _gap("revenue", "inventory"),
          "S = g^Revenue_A - g^Inventory_A (matched aggregate YoY growth, common constituent set)",
          "decimal fraction (pp when x100)",
          company_fn=lambda r: _co_growth("revenue", 0, 4)(r) - _co_growth("inventory", 0, 4)(r),
          dominance_component=c("inventory", 0), rule="aggregate revenue growth minus aggregate inventory growth"))
_add(Spec("cogs_inventory_growth_gap", "inventory_dynamics", "growth_gap",
          [c("cogs", 0), c("cogs", 4), c("inventory", 0), c("inventory", 4)], _gap("cogs", "inventory"),
          "S = g^COGS_A - g^Inventory_A (matched aggregate YoY growth, common constituent set)",
          "decimal fraction (pp when x100)",
          company_fn=lambda r: _co_growth("cogs", 0, 4)(r) - _co_growth("inventory", 0, 4)(r),
          dominance_component=c("inventory", 0), rule="aggregate COGS growth minus aggregate inventory growth"))
_add(Spec("inventory_turnover", "inventory_dynamics", "ratio", [c("cogs", 0), "avginv_t0", "cogsday_t0"],
          lambda S: _ratio(S[c("cogs", 0)], S["avginv_t0"]),
          "IT_A = sum COGS_(i,t) / sum Inv_bar_(i,t), comparable quarterly durations only", "times per quarter",
          company_fn=_co_ratio(lambda r: r[c("cogs", 0)], lambda r: r["avginv_t0"]), signed=False,
          dominance_component="avginv_t0", rule="aggregate COGS / aggregate average inventory (2.2)"))


def _dio(S, k):
    return _ratio(S[f"avginv_t{k}"], S[f"cogsday_t{k}"])


def _co_dio(r, k):
    d = r[f"cogsday_t{k}"]
    return r[f"avginv_t{k}"] / d if d > 0 else np.nan


_add(Spec("dio_days", "inventory_dynamics", "ratio", ["avginv_t0", "cogsday_t0"], lambda S: _dio(S, 0),
          "DIO_A = sum Inv_bar_(i,t) / sum (COGS_(i,t) / D_(i,t))", "days",
          company_fn=lambda r: _co_dio(r, 0), signed=False, dominance_component="avginv_t0",
          rule="aggregate average inventory / aggregate daily COGS (2.2)"))
for kind, k in (("qoq", 1), ("yoy", 4)):
    _add(Spec(f"dio_change_{kind}", "inventory_dynamics", "ratio_change",
              ["avginv_t0", "cogsday_t0", f"avginv_t{k}", f"cogsday_t{k}"],
              lambda S, k=k: (lambda a, b: (a[0] - b[0], _first_flag(a[1], b[1])))(_dio(S, 0), _dio(S, k)),
              f"dDIO = DIO_A,t - DIO_A,t-{k}, both on the same matched constituents", "days",
              company_fn=lambda r, k=k: _co_dio(r, 0) - _co_dio(r, k), dominance_component="avginv_t0",
              rule="change in aggregated DIO, comparable constituent coverage (2.2)"))

# Profitability (2.2) --------------------------------------------------------------


def _gm(S, k):
    return _ratio(S[f"gp_t{k}"], S[c("revenue", k)])


def _co_gm(r, k):
    rv = r[c("revenue", k)]
    return r[f"gp_t{k}"] / rv if rv > 0 else np.nan


_add(Spec("gross_profit_usd", "profitability", "level", ["gp_t0"], lambda S: (S["gp_t0"], None),
          "GP_A = sum (Revenue_(i,t) - COGS_(i,t))", "USD", signed=True, rule="sum of company gross profit (2.2)"))
_add(Spec("gross_margin", "profitability", "ratio", ["gp_t0", c("revenue", 0)], lambda S: _gm(S, 0),
          "GM_A = sum GP_(i,t) / sum Revenue_(i,t)", "decimal fraction", company_fn=lambda r: _co_gm(r, 0),
          signed=False, dominance_component=c("revenue", 0), rule="aggregate gross profit / aggregate revenue (2.2)"))
for kind, k in (("qoq", 1), ("yoy", 4)):
    _add(Spec(f"gross_margin_change_{kind}", "profitability", "ratio_change",
              ["gp_t0", c("revenue", 0), f"gp_t{k}", c("revenue", k)],
              lambda S, k=k: (lambda a, b: (a[0] - b[0], _first_flag(a[1], b[1])))(_gm(S, 0), _gm(S, k)),
              f"dGM = GM_A,t - GM_A,t-{k}, same matched constituents", "decimal fraction (pp when x100)",
              company_fn=lambda r, k=k: _co_gm(r, 0) - _co_gm(r, k), dominance_component=c("revenue", 0),
              rule="change in aggregate gross margin, comparable coverage (2.2)"))
_add(Spec("gross_margin_accel", "profitability", "acceleration",
          ["gp_t0", c("revenue", 0), "gp_t4", c("revenue", 4), "gp_t1", c("revenue", 1), "gp_t5", c("revenue", 5)],
          lambda S: (lambda a, b, d, e: ((a[0] - b[0]) - (d[0] - e[0]), _first_flag(a[1], b[1], d[1], e[1])))(
              _gm(S, 0), _gm(S, 4), _gm(S, 1), _gm(S, 5)),
          "A^GM = dGM^YoY_t - dGM^YoY_(t-1), one common constituent set", "decimal fraction (pp when x100)",
          company_fn=lambda r: (_co_gm(r, 0) - _co_gm(r, 4)) - (_co_gm(r, 1) - _co_gm(r, 5)),
          dominance_component=c("revenue", 0), rule="change in aggregate YoY margin expansion (2.2)"))

# Capacity investment (2.2) --------------------------------------------------------
_add(Spec("capex_intensity", "capacity_investment", "ratio", [c("capex", 0), c("revenue", 0)],
          lambda S: _ratio(S[c("capex", 0)], S[c("revenue", 0)]), "CI_A = sum CAPEX_(i,t) / sum Revenue_(i,t)",
          "decimal fraction", company_fn=_co_ratio(lambda r: r[c("capex", 0)], lambda r: r[c("revenue", 0)]),
          signed=False, dominance_component=c("capex", 0), rule="aggregate quarterly CAPEX / aggregate revenue (2.2)"))
_add(Spec("capex_intensity_change_yoy", "capacity_investment", "ratio_change",
          [c("capex", 0), c("revenue", 0), c("capex", 4), c("revenue", 4)],
          lambda S: (lambda a, b: (a[0] - b[0], _first_flag(a[1], b[1])))(
              _ratio(S[c("capex", 0)], S[c("revenue", 0)]), _ratio(S[c("capex", 4)], S[c("revenue", 4)])),
          "dCI_A = CI_A,t - CI_A,t-4, same matched constituents", "decimal fraction (pp when x100)",
          company_fn=lambda r: (_co_ratio(lambda x: x[c("capex", 0)], lambda x: x[c("revenue", 0)])(r)
                                - _co_ratio(lambda x: x[c("capex", 4)], lambda x: x[c("revenue", 4)])(r)),
          dominance_component=c("capex", 0), rule="YoY change in aggregate CAPEX intensity (2.2)"))
_add(Spec("capex_to_lagged_ppe", "capacity_investment", "ratio", [c("capex", 0), c("ppe", 1)],
          lambda S: _ratio(S[c("capex", 0)], S[c("ppe", 1)]), "S^Investment_A = sum CAPEX_(i,t) / sum PPE_(i,t-1)",
          "decimal fraction", company_fn=_co_ratio(lambda r: r[c("capex", 0)], lambda r: r[c("ppe", 1)]),
          signed=False, dominance_component=c("capex", 0), rule="aggregate CAPEX / aggregate prior-quarter PP&E (2.2)"))
_add(Spec("revenue_ppe_growth_gap", "capacity_investment", "growth_gap",
          [c("revenue", 0), c("revenue", 4), c("ppe", 0), c("ppe", 4)], _gap("revenue", "ppe"),
          "S = g^Revenue_A - g^PPE_A (matched aggregate YoY growth, common constituent set)",
          "decimal fraction (pp when x100)",
          company_fn=lambda r: _co_growth("revenue", 0, 4)(r) - _co_growth("ppe", 0, 4)(r),
          dominance_component=c("ppe", 0), rule="aggregate revenue growth minus aggregate PP&E growth (2.2)"))

# Required monetary aggregates for each derived spec (2.1 'Aggregate Monetary Values').
LEVEL_OF_VAR = {"revenue": "revenue_usd", "cogs": "cogs_usd", "inventory": "inventory_usd", "avginv": "inventory_usd",
                "cogsday": "cogs_usd", "capex": "capex_period_usd", "ppe": "ppe_net_usd", "gp": "gross_profit_usd"}


def levels_for(spec: Spec) -> set[str]:
    return {LEVEL_OF_VAR[comp.rsplit("_t", 1)[0]] for comp in spec.components}


# --------------------------------------------------------------------------- #
# Monthly aggregates (2.2 Market Expectations, Analyst Uncertainty, Valuation,
# Momentum). method: equal_weight | median_positive | mean_count | sum_ratio
# --------------------------------------------------------------------------- #
@dataclass
class MonthlySpec:
    name: str
    family: str
    method: str
    column: str                     # company-level column in monthly_signals.csv
    units: str
    rule: str
    freshness: bool = False         # surprises: latest event only within SURPRISE_MAX_AGE_DAYS
    signed: bool = True
    role: str = "signal"


def monthly_spec(name: str) -> MonthlySpec:
    if name.startswith(("revenue_revision", "eps_revision", "capex_revision")):
        return MonthlySpec(name, "market_expectations", "equal_weight", name, "decimal fraction",
                           "equal-weighted valid company revisions within the horizon (2.2)")
    if name.startswith("expected_revenue_growth"):
        return MonthlySpec(name, "market_expectations", "equal_weight", name, "decimal fraction",
                           "equal-weighted company expected growth, same horizon (2.2)")
    if name == "revenue_growth_expectation_gap":
        return MonthlySpec(name, "market_expectations", "equal_weight", name, "decimal fraction",
                           "equal-weighted company expectation gaps (2.2)")
    if name in ("revenue_surprise", "eps_surprise"):
        return MonthlySpec(name, "market_expectations", "equal_weight", name, "decimal fraction",
                           "equal-weighted latest company surprise, retained until the next report or the freshness "
                           "limit (2.2, WS-A07)", freshness=True)
    if "_dispersion_change_" in name:
        return MonthlySpec(name, "analyst_uncertainty", "equal_weight", name, "decimal fraction",
                           "equal-weighted company dispersion changes, matched targets (2.2)")
    if "_dispersion_" in name:
        return MonthlySpec(name, "analyst_uncertainty", "equal_weight", name, "decimal fraction",
                           "equal-weighted company relative dispersion within the horizon (2.2)", signed=False)
    if "_analyst_count_" in name:
        return MonthlySpec(name, "analyst_uncertainty", "mean_count", name, "analysts",
                           "average company analyst count; reliability diagnostic, not a distinct-analyst count (2.2)",
                           signed=False, role="diagnostic")
    if name.startswith("total_return_usd"):
        return MonthlySpec(name, "market_momentum", "equal_weight", name, "decimal fraction",
                           "equal-weighted company cumulative USD total returns, same window; control (2.2)",
                           role="control")
    if name == "pe_ratio":
        return MonthlySpec(name, "valuation", "median_positive", name, "multiple (x)",
                           "median of valid positive company P/E (typical-company valuation; control) (2.2)",
                           signed=False, role="control")
    if name in ("earnings_yield", "relative_pe", "pe_zscore"):
        return MonthlySpec(name, "valuation", "equal_weight", name,
                           {"earnings_yield": "decimal fraction", "relative_pe": "ratio",
                            "pe_zscore": "standard deviations"}[name],
                           "equal-weighted valid company values; control (2.2, WS-A09)",
                           signed=name == "pe_zscore", role="control")
    if name == "sales_yield":
        return MonthlySpec(name, "valuation", "sum_ratio", name, "ratio (USD/USD)",
                           "aggregate point-in-time TTM revenue / aggregate market capitalisation, same companies "
                           "(2.2, optional); control", signed=False, role="control")
    raise KeyError(f"no monthly aggregation rule for {name}")


CONTROLS = ["total_return_usd_3m", "total_return_usd_12m", "pe_ratio", "earnings_yield", "relative_pe", "pe_zscore",
            "sales_yield"]


# --------------------------------------------------------------------------- #
# Researcher decisions (read-only parse of the exploratory documents; when those private
# documents hold no decisions, the committed config/signal_selection.json is used unchanged)
# --------------------------------------------------------------------------- #
DECISION_RE = re.compile(r"^\|\s*`([a-z0-9_]+)`\s*\|\s*(Retain|Deprioritize|Investigate further)\s*\|", re.I)


def researcher_decisions(subsector: str) -> dict[str, str]:
    from signal_engineering import signal_selection as selection   # deferred: imports this package's config
    if not selection.documents_available({s: config.EXPLORATORY_DOCS / f"{s}.md" for s in config.SUBSECTORS}):
        return selection.committed_company_decisions(subsector)
    path = config.EXPLORATORY_DOCS / f"{subsector}.md"
    text = path.read_text(encoding="utf-8")
    part = text.split("## 6.", 1)
    if len(part) < 2:
        raise ValueError(f"{path}: final summary section not found")
    out = {}
    for line in part[1].splitlines():
        m = DECISION_RE.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2).capitalize()
    if not out:
        raise ValueError(f"{path}: no decisions parsed from the final summary table")
    return out


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
@dataclass
class Selection:
    subsector: str
    quarterly: dict[str, list[str]] = field(default_factory=dict)   # signal -> roles
    monthly: dict[str, list[str]] = field(default_factory=dict)
    decisions: dict[str, str] = field(default_factory=dict)
    unmapped: list[str] = field(default_factory=list)


def section3_dependencies(relationships) -> dict[str, set[str]]:
    """subsector -> within-subsector quarterly signal names required by Section 3."""
    from signal_engineering.cross_subsector import config as cs
    need: dict[str, set[str]] = {}
    for r in relationships:
        for leg in (r.first, r.second):
            forms = ["g"] + (["a"] if "acceleration" in r.transforms else [])
            for f in forms:
                name = cs.METRICS[leg.metric][f]
                if name is None:
                    continue
                if leg.subsector == cs.COMBINED:
                    need.setdefault(cs.COMBINED, set()).add(name)
                else:
                    need.setdefault(leg.subsector, set()).add(name)
    return need


NOT_APPLICABLE = {"end_market_demand": {"inventory_dynamics"}}     # WS-A04


def select(subsector: str, relationships, monthly_columns: set[str]) -> Selection:
    sel = Selection(subsector)
    roles_q: dict[str, list[str]] = {}
    roles_m: dict[str, list[str]] = {}

    def add(d, name, role):
        d.setdefault(name, [])
        if role not in d[name]:
            d[name].append(role)

    if subsector != config.COMBINED:
        sel.decisions = researcher_decisions(subsector)
        for name, dec in sel.decisions.items():
            if dec != "Retain":
                continue
            if name in SPECS:
                add(roles_q, name, "retained_company_signal")
            elif name in monthly_columns:
                add(roles_m, name, "retained_company_signal")
                if "_dispersion_" in name and "_change_" not in name:
                    add(roles_m, name.replace("_dispersion_", "_analyst_count_"), "coverage_diagnostic")
            else:
                sel.unmapped.append(name)
        for name in CONTROLS:
            add(roles_m, name, "control")
    for name in sorted(section3_dependencies(relationships).get(subsector, set())):
        add(roles_q, name, "section3_dependency")
    # monetary aggregates used by every selected derived signal
    for name in list(roles_q):
        for lvl in levels_for(SPECS[name]):
            if lvl != name:
                add(roles_q, lvl, "monetary_aggregate")
    blocked = NOT_APPLICABLE.get(subsector, set())
    sel.quarterly = {k: v for k, v in roles_q.items() if SPECS[k].family not in blocked
                     or "section3_dependency" in v}
    sel.monthly = roles_m
    return sel
