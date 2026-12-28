"""Configuration for the exploratory analysis stage (visualization only).

Edit this file to change which company-level signals are explored for each
subsector. Signal names must match data/signals/company_level/signal_schema.csv;
the runner validates every entry before plotting.

Everything here is a PRELIMINARY research choice: rationales and hypotheses are
statements to be examined, not findings. Only the analysis period (information
available 2015-01-01 .. 2021-12-31) is ever read into a plot or a statistic.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]
SIGNALS_DIR = ROOT / "data" / "signals" / "company_level"
INPUTS = {
    "quarterly": SIGNALS_DIR / "quarterly_signals.csv",
    "monthly": SIGNALS_DIR / "monthly_signals.csv",
    "schema": SIGNALS_DIR / "signal_schema.csv",
    "coverage": SIGNALS_DIR / "coverage_summary.csv",
    "validation": SIGNALS_DIR / "validation_issues.csv",
    "companies": ROOT / "data" / "processed" / "metadata" / "companies.csv",
}
# The documents folder created for this stage (it holds overview.md, which is never modified).
DOCS_DIR = ROOT / "project-notes" / "exploratory_analysis.md"
FIGURES_DIR = DOCS_DIR / "figures"
MANIFEST = FIGURES_DIR / "plot_manifest.csv"   # per graph x company counts (derived; git-ignored)

# Directories that must be byte-identical before and after a run.
PROTECTED_DIRS = [ROOT / "data" / "raw", ROOT / "data" / "processed", SIGNALS_DIR,
                  ROOT / "src" / "preprocessing", ROOT / "src" / "signal_engineering", ROOT / "src" / "scripts"]
PROTECTED_FILES = [DOCS_DIR / "overview.md"]

# --------------------------------------------------------------------------- #
# Research period: ONLY the analysis period is explored
# --------------------------------------------------------------------------- #
ANALYSIS_PERIOD = "analysis"
ANALYSIS_START = pd.Timestamp("2015-01-01")
ANALYSIS_END = pd.Timestamp("2021-12-31")

# --------------------------------------------------------------------------- #
# Figure style
# --------------------------------------------------------------------------- #
DPI = 200
FIGSIZE = (11.0, 6.4)          # inches; a zoom panel adds height when needed
# Categorical palette (fixed slot order, validated for adjacent-pair colour-vision
# separation on a white surface). Slot = company position within its subsector,
# so a company keeps the same colour in every graph.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
# A second "central range" panel is added when the full range exceeds this multiple
# of the 5th-95th percentile span. The full-range panel is always shown first.
ZOOM_TRIGGER = 4.0
ZOOM_QUANTILES = (0.025, 0.975)

# --------------------------------------------------------------------------- #
# Display units: scale applied to the stored value, and the axis suffix
# --------------------------------------------------------------------------- #
UNITS = {
    "pct": {"scale": 100.0, "suffix": "%", "label": "percent"},
    "pp": {"scale": 100.0, "suffix": " pp", "label": "percentage points"},
    "days": {"scale": 1.0, "suffix": " d", "label": "days"},
    "pct_revenue": {"scale": 100.0, "suffix": "%", "label": "% of revenue (same months)"},
    "pct_ppe": {"scale": 100.0, "suffix": "%", "label": "% of prior-quarter net PP&E"},
    "pct_mean": {"scale": 100.0, "suffix": "%", "label": "% of |consensus mean|"},
}

FAMILIES = ["Growth", "Inventory dynamics", "Profitability", "Capacity investment",
            "Market expectations", "Analyst uncertainty"]

# Signal catalog: display name, family, display unit, whether a zero line is meaningful.
# Frequency, formula, units and availability are read from signal_schema.csv.
SIGNALS = {
    "revenue_growth_qoq": ("Revenue growth (QoQ)", "Growth", "pct", True),
    "revenue_growth_yoy": ("Revenue growth (YoY)", "Growth", "pct", True),
    "revenue_accel_yoy": ("Revenue growth acceleration (YoY)", "Growth", "pp", True),
    "cogs_growth_yoy": ("COGS growth (YoY)", "Growth", "pct", True),
    "inventory_growth_yoy": ("Inventory growth (YoY)", "Inventory dynamics", "pct", True),
    "inventory_absorption_gap": ("Inventory absorption gap (revenue minus inventory YoY growth)", "Inventory dynamics", "pp", True),
    "cogs_inventory_growth_gap": ("COGS-inventory growth gap (YoY)", "Inventory dynamics", "pp", True),
    "dio_days": ("Days inventory outstanding", "Inventory dynamics", "days", False),
    "dio_change_yoy": ("DIO change (YoY)", "Inventory dynamics", "days", True),
    "gross_margin": ("Gross margin", "Profitability", "pct", False),
    "gross_margin_change_yoy": ("Gross margin change (YoY)", "Profitability", "pp", True),
    "capex_growth_qoq": ("CAPEX growth (QoQ, standalone period)", "Capacity investment", "pct", True),
    "capex_growth_yoy": ("CAPEX growth (YoY, standalone period)", "Capacity investment", "pct", True),
    "capex_accel_yoy": ("CAPEX growth acceleration (YoY)", "Capacity investment", "pp", True),
    "capex_intensity": ("CAPEX intensity (CAPEX / revenue)", "Capacity investment", "pct_revenue", False),
    "capex_intensity_change_yoy": ("CAPEX intensity change (YoY)", "Capacity investment", "pp", True),
    "capex_to_lagged_ppe": ("CAPEX to prior-quarter PP&E", "Capacity investment", "pct_ppe", False),
    "ppe_growth_yoy": ("Net PP&E growth (YoY)", "Capacity investment", "pct", True),
    "revenue_ppe_growth_gap": ("Revenue-PP&E growth gap (YoY)", "Capacity investment", "pp", True),
    "capex_revision_fq1": ("CAPEX consensus revision (FQ1)", "Market expectations", "pct", True),
    "capex_revision_fy1": ("CAPEX consensus revision (FY1)", "Market expectations", "pct", True),
    "revenue_revision_fq1": ("Revenue consensus revision (FQ1)", "Market expectations", "pct", True),
    "revenue_revision_fy1": ("Revenue consensus revision (FY1)", "Market expectations", "pct", True),
    "expected_revenue_growth_yoy_fq1": ("Expected revenue growth (YoY, FQ1 target)", "Market expectations", "pct", True),
    "revenue_growth_expectation_gap": ("Revenue growth expectation gap (expected minus realized)", "Market expectations", "pp", True),
    "revenue_surprise": ("Revenue surprise", "Market expectations", "pct", True),
    "revenue_dispersion_fq1": ("Relative revenue dispersion (FQ1)", "Analyst uncertainty", "pct_mean", False),
    "eps_dispersion_fq1": ("Relative EPS dispersion (FQ1)", "Analyst uncertainty", "pct_mean", False),
}

# --------------------------------------------------------------------------- #
# Subsectors: companies (RICs, in colour-slot order) and selected signals with
# subsector-specific rationale and preliminary hypothesis.
# --------------------------------------------------------------------------- #
SUBSECTORS: dict[str, dict] = {}

SUBSECTORS["end_market_demand"] = {
    "title": "End-Market Demand",
    "companies": ["MSFT.O", "AMZN.O", "GOOGL.O", "META.O"],
    "research_question": "Are hyperscalers accelerating or decelerating infrastructure investment?",
    "secondary_questions": [
        "Does consolidated CAPEX growth move with, ahead of, or behind each company's own revenue growth?",
        "Do analysts' CAPEX revisions anticipate changes in realized CAPEX growth?",
        "Is the productive asset base (net PP&E) expanding faster than revenue, suggesting investment ahead of demand?",
    ],
    "focus": "Infrastructure investment, changes in spending expectations, and the relationship between business growth and asset expansion.",
    "overview": (
        "The four hyperscale platform companies sit at the downstream end of the supply chain. Their data-centre "
        "build-outs generate demand for accelerators, CPUs, memory, networking silicon and, indirectly, for "
        "foundry, packaging and equipment capacity. Their revenue reflects cloud, advertising, software and "
        "retail businesses rather than semiconductor demand itself, so in this subsector revenue is a measure "
        "of the funding capacity and demand environment behind infrastructure budgets, while CAPEX, PP&E and "
        "CAPEX expectations are the closest available proxies for infrastructure investment. Investment is "
        "typically described as alternating between build-out and digestion phases."
    ),
    "limitations": [
        "**Consolidated CAPEX is not semiconductor or AI infrastructure spending.** `TR.CapitalExpenditures` covers all "
        "purchases of property and equipment: land, buildings, offices, devices and, for Amazon, fulfilment and "
        "transportation assets. Data-centre, server or accelerator spending is not separately observed.",
        "CAPEX treatment of finance leases (material for Amazon) and of build-to-suit arrangements has not been verified; "
        "assets acquired under finance leases may be excluded from cash CAPEX but included in PP&E, which affects "
        "`ppe_growth_yoy` and `revenue_ppe_growth_gap`.",
        "Microsoft's fiscal year ends in June; the others in December. Fiscal quarters are compared by fiscal identifier.",
        "Meta reports no inventory (not used here). I/B/E/S revenue for Microsoft 2015-09..2017-06 differs from "
        "standardized revenue by more than 5% (data-quality log P05); this affects comparisons with fundamentals, not revisions.",
    ],
    "signals": [
        ("revenue_growth_yoy",
         "Growth of the businesses that fund infrastructure budgets.",
         "Quarters of faster YoY revenue growth may be followed by faster CAPEX growth, if hyperscalers add capacity in "
         "response to realized demand; the lag, if any, may differ by company."),
        ("revenue_accel_yoy",
         "Turning points in business momentum that could precede changes in investment plans.",
         "Revenue acceleration may turn before CAPEX acceleration; this would be consistent with budgets responding to "
         "realized demand, but common shocks could also move both at once."),
        ("capex_growth_qoq",
         "Short-term change in investment outlays, sensitive to project timing and within-year phasing.",
         "QoQ CAPEX growth may be dominated by timing noise relative to YoY growth; if so, it may add little "
         "information beyond `capex_growth_yoy`."),
        ("capex_growth_yoy",
         "Primary proxy for the pace of infrastructure investment (consolidated CAPEX).",
         "If hyperscaler investment follows a shared infrastructure cycle, YoY CAPEX growth may show build-out and "
         "digestion phases that are broadly synchronized across the four companies."),
        ("capex_accel_yoy",
         "Directly addresses the subsector question of whether investment growth is strengthening or fading.",
         "Changes in the sign of CAPEX acceleration may cluster in time across companies, marking potential "
         "transitions between build-out and digestion phases."),
        ("capex_intensity",
         "Investment relative to business scale; separates capital-heavy cloud models from lighter ones.",
         "CAPEX intensity may differ structurally between cloud-heavy models (Amazon, Microsoft, Alphabet) and the "
         "advertising-led model (Meta), and may rise during build-out phases."),
        ("capex_intensity_change_yoy",
         "Change in investment commitment relative to revenue.",
         "Rising intensity may indicate investment ahead of revenue; such periods may later be followed by slower "
         "CAPEX growth (digestion)."),
        ("ppe_growth_yoy",
         "Growth of the installed asset base, a slower-moving stock measure than CAPEX.",
         "PP&E growth may lag and smooth CAPEX growth; persistent divergence between them may reflect depreciation, "
         "lease accounting or acquisitions rather than investment pace."),
        ("revenue_ppe_growth_gap",
         "Whether business growth keeps pace with asset expansion.",
         "Negative gaps (assets growing faster than revenue) may mark build-out phases; positive gaps may indicate "
         "capacity tightness or rising asset productivity."),
        ("capex_revision_fq1",
         "Near-term changes in expected spending, often driven by company guidance.",
         "Upward FQ1 CAPEX revisions may cluster around earnings updates and may precede higher realized CAPEX growth."),
        ("capex_revision_fy1",
         "Changes in expected annual infrastructure budgets.",
         "FY1 CAPEX revisions may be smoother than FQ1 revisions and may indicate the direction of next-year CAPEX "
         "growth before it is reported."),
        ("revenue_revision_fq1",
         "Changes in expected near-term business growth.",
         "Revenue and CAPEX revisions may move together if expected demand drives budgets; divergence could indicate "
         "changes in investment strategy independent of near-term demand."),
    ],
}

SUBSECTORS["chip_design"] = {
    "title": "Chip Design",
    "companies": ["NVDA.O", "AMD.O", "AVGO.O", "MRVL.O"],
    "research_question": "Is realized and expected chip demand accelerating, and are designers successfully absorbing inventory?",
    "secondary_questions": [
        "Do inventory dynamics (absorption gap, DIO) change before revenue growth or gross margin?",
        "Do analysts' revenue revisions and expected growth anticipate or follow realized revenue inflections?",
        "Do the four designers share a common demand cycle, or are company-specific product cycles dominant?",
    ],
    "focus": "Realized and expected chip demand, inventory absorption, pricing power, and changes in growth expectations.",
    "overview": (
        "Fabless chip designers buy wafers from foundries and packaging/test services from OSATs, and sell chips "
        "into data-centre, PC, gaming, networking, storage and smartphone markets. Revenue is the most direct "
        "company-level measure of realized chip demand; inventory (purchased wafers, work in progress and finished "
        "goods) records how well supply commitments match demand; gross margin reflects pricing power and mix. "
        "Analyst expectations add a forward-looking view of demand. Designers are typically exposed to both end-demand "
        "swings and supply constraints at foundries."
    ),
    "limitations": [
        "Consolidated revenue mixes end markets: data-centre, gaming, PC and networking demand are not separated "
        "(segment data are not collected in Version 1).",
        "Acquisitions create inorganic growth and margin shifts: Broadcom (CA Technologies 2018, Symantec enterprise "
        "2019; software lifts gross margin), Marvell (Cavium 2018, Inphi 2021).",
        "Fiscal years end in late January (NVIDIA, Marvell; 52/53-week), October/November (Broadcom) and December (AMD); "
        "lags use fiscal identifiers and plots use availability dates.",
        "Expectations, expected growth and surprises use I/B/E/S estimates and actuals (analyst-comparable basis, "
        "GAAP vs adjusted not verified, E09); Marvell has one missing revenue period (F05).",
    ],
    "signals": [
        ("revenue_growth_qoq",
         "Near-term realized chip demand; responsive to product launches and inventory corrections.",
         "QoQ revenue growth may reveal demand inflections earlier than YoY growth, at the cost of seasonal noise."),
        ("revenue_growth_yoy",
         "Primary measure of realized chip demand, controlling for seasonality.",
         "If end demand is the dominant driver, YoY revenue growth may share a common cycle across designers; "
         "company-specific product cycles may cause departures from it."),
        ("revenue_accel_yoy",
         "Identifies when realized demand growth strengthens or weakens.",
         "Revenue acceleration may change sign before inventory measures do, consistent with demand shocks reaching "
         "inventory with a delay."),
        ("inventory_growth_yoy",
         "Accumulation of purchased wafers and finished goods relative to a year earlier.",
         "Inventory growth persistently above revenue growth may precede revenue deceleration (for example after a "
         "demand boom), subject to the alternative that inventory is built for anticipated demand."),
        ("inventory_absorption_gap",
         "Whether sales are outpacing inventory build-up.",
         "Negative absorption gaps may precede weaker revenue growth or gross margin; positive gaps may coincide with "
         "tight supply and improving pricing."),
        ("cogs_inventory_growth_gap",
         "Cost-based comparison of consumption and accumulation, less affected by pricing than the revenue-based gap.",
         "This gap may track the revenue-based absorption gap; divergences may indicate price or mix effects rather "
         "than volume changes."),
        ("dio_days",
         "Days of inventory relative to cost of sales; levels reflect each business model.",
         "Rising DIO may precede gross-margin pressure; structural level differences between companies may make "
         "changes more informative than levels."),
        ("dio_change_yoy",
         "Seasonality-controlled change in inventory days.",
         "Large positive YoY DIO changes may coincide with demand slowdowns or with deliberate stock-building during "
         "supply shortages; distinguishing the two may require context."),
        ("gross_margin",
         "Pricing power and product mix.",
         "Gross-margin levels may differ persistently across designers; level shifts may coincide with product cycles "
         "or acquisitions rather than with the demand cycle."),
        ("gross_margin_change_yoy",
         "Change in pricing power and mix over a year.",
         "Margin expansion may coincide with positive absorption gaps and upward revenue revisions."),
        ("revenue_revision_fq1",
         "Near-term changes in expected chip demand.",
         "Upward FQ1 revisions may precede realized revenue acceleration; revisions may also cluster after earnings "
         "reports (reacting rather than anticipating)."),
        ("revenue_revision_fy1",
         "Changes in expected annual demand.",
         "FY1 revisions may be smoother than FQ1 revisions and may move in the same direction across designers during "
         "industry-wide demand shifts."),
        ("expected_revenue_growth_yoy_fq1",
         "Analysts' expected year-on-year growth for the next quarter.",
         "Expected growth may closely track recently realized growth, which would suggest extrapolation by analysts."),
        ("revenue_growth_expectation_gap",
         "Whether analysts expect growth to strengthen or weaken relative to recently realized growth.",
         "Positive gaps may precede realized acceleration if analysts anticipate inflections; alternatively, the gap "
         "may mainly reflect mean reversion of extreme realized growth."),
        ("revenue_surprise",
         "Realized revenue relative to the latest pre-announcement monthly consensus.",
         "Surprises may be positive on average (guidance conservatism); unusually large surprises may cluster around "
         "demand inflections."),
    ],
}

SUBSECTORS["memory"] = {
    "title": "Memory",
    "companies": ["000660.KS", "MU.O", "005930.KS"],
    "research_question": "Is demand growing faster than inventories and production capacity, or is oversupply emerging?",
    "secondary_questions": [
        "Do inventory measures (absorption gap, DIO) turn before revenue growth and gross margin at cyclical turning points?",
        "Does capacity investment (CAPEX growth, intensity, PP&E growth) respond to margins with a lag, and does it precede oversupply?",
        "Does analyst uncertainty (dispersion) rise around cyclical turning points?",
    ],
    "focus": "Inventory cycles, oversupply, pricing pressure, production capacity investment, and uncertainty around cyclical turning points.",
    "overview": (
        "DRAM and NAND memory are close to commodities: prices are set by the balance between bit demand and bit "
        "supply, supply is added in large, lumpy capacity investments, and inventory accumulates quickly when demand "
        "slows. Memory is therefore the most cyclical part of the chain, with pronounced swings in revenue, gross "
        "margin and inventory. Revenue growth reflects both prices and volumes; COGS growth is closer to volume "
        "and cost, so the two together can separate price-driven from volume-driven phases."
    ),
    "limitations": [
        "**Samsung Electronics is consolidated:** mobile devices, displays, consumer electronics and foundry are "
        "included with memory, so its signals are diluted proxies for memory conditions. SK Hynix is close to a "
        "pure memory company; Micron is pure memory (DRAM and NAND).",
        "No DRAM/NAND split, bit shipments, bit production or average selling prices are collected (Version 1 uses "
        "consolidated financial proxies).",
        "SK Hynix and Samsung report in KRW; fundamentals are provider-translated to USD, so USD growth includes "
        "currency effects (F11). Estimates are in KRW for both.",
        "Micron's fiscal year ends in late August/early September (52/53-week).",
        "Dispersion requires at least two analysts; values with exactly two are kept and flagged `stddev_unreliable_flag_n_lt_3`.",
    ],
    "signals": [
        ("revenue_growth_yoy",
         "Realized memory revenue growth, combining price and volume.",
         "YoY revenue growth may swing more widely than in other subsectors and turn at broadly common dates for the "
         "three companies, with Samsung's swings dampened by its non-memory businesses."),
        ("revenue_accel_yoy",
         "Identifies cyclical inflections in realized demand and pricing.",
         "Revenue acceleration may change sign before revenue growth peaks or troughs, offering an earlier view of "
         "turning points."),
        ("cogs_growth_yoy",
         "Cost growth, closer to volume and production cost than revenue.",
         "Revenue growth well above COGS growth may indicate price-driven upturns; the reverse may indicate pricing "
         "pressure."),
        ("inventory_growth_yoy",
         "Inventory accumulation, a central indicator of oversupply in memory.",
         "Rapid inventory growth may precede revenue deceleration and margin compression at cyclical peaks."),
        ("inventory_absorption_gap",
         "Whether revenue growth outpaces inventory growth.",
         "Negative absorption gaps may lead gross-margin declines, consistent with oversupply emerging before prices fall."),
        ("cogs_inventory_growth_gap",
         "Consumption versus accumulation on a cost basis (less affected by memory prices).",
         "This gap may turn negative when shipments slow relative to production, possibly before the revenue-based "
         "gap if prices initially hold up."),
        ("dio_days",
         "Days of inventory relative to cost of sales.",
         "DIO may rise sharply in downturns; peaks in DIO may coincide with or follow troughs in gross margin."),
        ("dio_change_yoy",
         "Seasonality-controlled change in inventory days.",
         "Positive YoY DIO changes may precede declines in gross margin; their timing relative to margins is to be examined."),
        ("gross_margin",
         "Pricing power, strongly linked to the memory supply-demand balance.",
         "Gross margin may swing with the memory cycle more than in other subsectors; Samsung's margin may move less "
         "because of its diversified mix."),
        ("gross_margin_change_yoy",
         "Change in pricing conditions over a year.",
         "Margin changes may follow inventory and absorption measures with a lag of one or more quarters."),
        ("capex_growth_yoy",
         "Pace of investment in production capacity.",
         "CAPEX growth may respond to high margins with a lag and may remain elevated into downturns, contributing "
         "to subsequent oversupply."),
        ("capex_accel_yoy",
         "Whether capacity investment is strengthening or slowing.",
         "Negative CAPEX acceleration may follow negative absorption gaps (supply discipline after oversupply)."),
        ("capex_intensity",
         "Investment relative to revenue; high in capital-intensive memory manufacturing.",
         "Intensity may rise mechanically in downturns (revenue falls faster than CAPEX), so levels may need to be read "
         "together with revenue growth."),
        ("ppe_growth_yoy",
         "Growth in the installed productive asset base, a financial proxy for capacity.",
         "PP&E growth may lag CAPEX growth and may remain positive into downturns, consistent with capacity additions "
         "arriving after demand weakens."),
        ("revenue_ppe_growth_gap",
         "Whether revenue growth keeps pace with asset-base growth.",
         "Negative gaps may indicate capacity growing faster than revenue (potential oversupply); positive gaps may "
         "indicate tight supply."),
        ("revenue_revision_fq1",
         "Near-term changes in expected memory revenue.",
         "Downward FQ1 revisions may cluster ahead of reported revenue deceleration at cyclical peaks."),
        ("capex_revision_fy1",
         "Changes in expected annual capacity investment.",
         "Downward FY1 CAPEX revisions may follow deteriorating inventory measures, consistent with supply discipline."),
        ("revenue_dispersion_fq1",
         "Analyst disagreement about near-term memory revenue.",
         "Revenue dispersion may rise around cyclical turning points, when the direction of prices is most uncertain."),
        ("eps_dispersion_fq1",
         "Analyst disagreement about near-term profitability, which is highly levered to memory prices.",
         "EPS dispersion may be higher and more volatile than revenue dispersion, rising sharply when expected earnings "
         "approach zero (small denominators are flagged)."),
    ],
}

SUBSECTORS["foundries"] = {
    "title": "Foundries",
    "companies": ["2330.TW", "INTC.O", "GFS.O"],
    "research_question": "Is manufacturing demand outpacing capacity expansion?",
    "secondary_questions": [
        "Does revenue growth outpace PP&E growth during periods described as capacity-constrained?",
        "How does capacity investment (CAPEX growth, intensity, CAPEX relative to PP&E) respond to demand and margins?",
        "Is operating leverage visible as gross-margin expansion when revenue growth exceeds cost growth?",
    ],
    "focus": "Manufacturing demand, capacity investment, potential capacity constraints, and operating leverage.",
    "overview": (
        "Foundries manufacture wafers for chip designers (and, for Intel, mainly for its own products). Capacity is "
        "built through very large, multi-year investments, so CAPEX, PP&E and their relationship to revenue are the "
        "available financial proxies for capacity expansion and utilization. High fixed costs make gross margin "
        "sensitive to utilization (operating leverage)."
    ),
    "limitations": [
        "**Intel's consolidated financials are imperfect proxies for its foundry operations.** Intel is an integrated "
        "device manufacturer: revenue is mostly the sale of its own CPUs and other products, CAPEX funds its own "
        "process roadmap, and Intel Foundry Services/Intel Foundry was not reported separately during the analysis "
        "period. Intel signals therefore reflect Intel's product competitiveness and process execution as much as "
        "external foundry demand.",
        "**GlobalFoundries listed on 2021-10-28.** Point-in-time availability of its pre-listing periods is set to its "
        "first trading session, so analysis-period observations are concentrated in late 2021 and most GlobalFoundries "
        "series contribute very few or no analysis-period points.",
        "TSMC reports in TWD; fundamentals are provider-translated to USD (F11). Fab utilization, wafer shipments and "
        "wafer capacity are not collected.",
    ],
    "signals": [
        ("revenue_growth_yoy",
         "Realized manufacturing demand (wafer revenue) at a pure-play foundry; product demand at Intel.",
         "TSMC revenue growth may track demand from chip designers; Intel's may diverge because it reflects Intel's own "
         "product cycle."),
        ("revenue_accel_yoy",
         "Inflections in manufacturing demand.",
         "Revenue acceleration at TSMC may move with chip-design revenue acceleration, possibly with a short lead or lag."),
        ("cogs_growth_yoy",
         "Growth in production costs, including depreciation of new capacity.",
         "COGS growth may rise when new capacity starts depreciating; revenue growth exceeding COGS growth may indicate "
         "operating leverage."),
        ("inventory_absorption_gap",
         "Whether revenue growth outpaces inventory growth (wafers in process and finished goods).",
         "Persistently positive gaps may coincide with strong demand and high utilization."),
        ("dio_days",
         "Inventory days relative to cost of sales; influenced by manufacturing cycle times.",
         "DIO may be structurally different for a foundry and an IDM; changes may be more informative than levels."),
        ("gross_margin",
         "Profitability, sensitive to utilization given high fixed costs.",
         "Gross margin may rise in periods of tight capacity and fall when new capacity outpaces demand."),
        ("gross_margin_change_yoy",
         "Change in profitability; a proxy for operating leverage and pricing.",
         "Margin expansion may coincide with revenue growth exceeding PP&E growth (positive `revenue_ppe_growth_gap`)."),
        ("capex_growth_yoy",
         "Pace of capacity investment.",
         "CAPEX growth may increase after periods of strong revenue growth and high margins, consistent with capacity "
         "being added in response to demand."),
        ("capex_accel_yoy",
         "Whether capacity investment is strengthening or slowing.",
         "CAPEX acceleration may lag revenue acceleration by several quarters."),
        ("capex_intensity",
         "Investment relative to revenue; very high for leading-edge manufacturing.",
         "Intensity may rise during process-node transitions and capacity build-outs independent of short-term demand."),
        ("capex_to_lagged_ppe",
         "New investment relative to the existing asset base (pace of capacity expansion).",
         "High CAPEX relative to existing PP&E may precede faster PP&E growth and, later, pressure on utilization."),
        ("ppe_growth_yoy",
         "Growth in the installed asset base, a financial proxy for capacity.",
         "PP&E growth may lag CAPEX growth by several quarters as construction completes."),
        ("revenue_ppe_growth_gap",
         "Whether manufacturing demand (revenue) grows faster than capacity (PP&E).",
         "Positive gaps may indicate capacity pressure; negative gaps may indicate capacity being added ahead of demand."),
        ("revenue_revision_fq1",
         "Near-term changes in expected manufacturing demand.",
         "Upward revisions may precede reported revenue acceleration at TSMC; Intel revisions may be dominated by "
         "company-specific factors."),
        ("capex_revision_fy1",
         "Changes in expected capacity investment, often following company guidance.",
         "Upward FY1 CAPEX revisions may follow periods of strong demand and may lead realized CAPEX growth."),
    ],
}

SUBSECTORS["packaging_testing"] = {
    "title": "Packaging & Testing",
    "companies": ["3711.TW", "AMKR.O", "600584.SS"],
    "research_question": "Is demand for packaging and testing services growing faster than available manufacturing capacity?",
    "secondary_questions": [
        "Does revenue growth outpace PP&E growth during periods of strong semiconductor demand?",
        "Does capacity investment respond to revenue growth and margins with a lag?",
        "Are the three OSATs' cycles synchronized with chip-design and foundry cycles?",
    ],
    "focus": "Packaging and testing demand, investment in capacity, and potential manufacturing bottlenecks.",
    "overview": (
        "Outsourced semiconductor assembly and test (OSAT) companies package and test chips after wafer fabrication. "
        "Their revenue follows unit volumes of finished chips across all end markets; their capacity is added through "
        "equipment-heavy CAPEX. Margins are typically lower than for designers or leading foundries and sensitive "
        "to utilization."
    ),
    "limitations": [
        "**Consolidated packaging revenue and CAPEX are not measurements of advanced packaging.** Revenue and CAPEX "
        "include conventional wire-bond and flip-chip packaging, test services and, for ASE, electronic manufacturing "
        "services (USI). Advanced packaging revenue and capacity are not collected.",
        "ASE Technology Holding was formed in April 2018 (ASE + SPIL); predecessor securities are not spliced, so its "
        "history starts later, and several 2017 quarters were first published in 2019 (they plot at their 2019 "
        "availability dates).",
        "JCET had long trading suspensions in 2015-2016 and acquired STATS ChipPAC (2015), creating inorganic growth; "
        "a JCET FY2015 CAPEX consensus value has an abrupt-scale flag (excluded from revisions).",
        "ASE and JCET report in TWD and CNY; fundamentals are provider-translated to USD (F11).",
    ],
    "signals": [
        ("revenue_growth_yoy",
         "Realized demand for packaging and test services (unit-volume driven).",
         "OSAT revenue growth may move with chip-design and foundry revenue growth, possibly with a short lag."),
        ("revenue_accel_yoy",
         "Inflections in packaging and test demand.",
         "Revenue acceleration may change sign at similar dates across the three companies if industry volume dominates."),
        ("inventory_absorption_gap",
         "Whether revenue growth outpaces inventory growth (materials and work in process).",
         "Negative gaps may precede slower revenue growth; positive gaps may coincide with high utilization."),
        ("gross_margin",
         "Profitability, sensitive to utilization of equipment-heavy capacity.",
         "Gross margin may rise when revenue growth outpaces capacity growth and fall when new capacity is underused."),
        ("gross_margin_change_yoy",
         "Change in profitability; a proxy for utilization and pricing changes.",
         "Margin expansion may coincide with positive revenue-PP&E growth gaps."),
        ("capex_growth_yoy",
         "Pace of investment in packaging and test capacity (consolidated).",
         "CAPEX growth may follow revenue growth and margins with a lag of several quarters."),
        ("capex_accel_yoy",
         "Whether capacity investment is strengthening or slowing.",
         "CAPEX acceleration may follow revenue acceleration with a lag."),
        ("capex_intensity",
         "Investment relative to revenue.",
         "Intensity may rise during capacity build-outs and may differ structurally across companies (ASE includes "
         "lower-intensity EMS revenue)."),
        ("capex_to_lagged_ppe",
         "New investment relative to the existing asset base.",
         "High values may indicate rapid capacity expansion and may precede faster PP&E growth."),
        ("ppe_growth_yoy",
         "Growth in the installed asset base, a financial proxy for capacity.",
         "PP&E growth may lag CAPEX growth and may be affected by acquisitions (JCET 2015, ASE 2018)."),
        ("revenue_ppe_growth_gap",
         "Whether demand (revenue) grows faster than capacity (PP&E).",
         "Positive gaps may indicate potential bottlenecks; negative gaps may indicate capacity ahead of demand."),
        ("revenue_revision_fq1",
         "Near-term changes in expected packaging and test demand.",
         "Revisions may move with chip-design revenue revisions if analysts view OSAT demand as derived demand."),
        ("capex_revision_fy1",
         "Changes in expected capacity investment.",
         "Upward FY1 CAPEX revisions may follow periods of strong revenue growth and high margins."),
    ],
}

SUBSECTORS["equipment"] = {
    "title": "Semiconductor Manufacturing Equipment",
    "companies": ["ASML.O", "AMAT.O", "LRCX.O", "KLAC.O", "8035.T", "ACMR.O"],
    "research_question": "Are semiconductor manufacturers' investment decisions translating into stronger equipment demand?",
    "secondary_questions": [
        "Do equipment revenue cycles show common timing across toolmakers, and how do company-specific cycles differ?",
        "Do inventory dynamics (absorption gap, DIO) indicate build-ups ahead of shipments or slowdowns?",
        "Do analysts' revenue revisions and expected growth anticipate realized equipment revenue changes?",
    ],
    "focus": "Equipment demand cycles, inventory accumulation, order-to-revenue conversion proxies, and expected future demand.",
    "overview": (
        "Equipment makers supply lithography, deposition, etch, inspection, cleaning and other tools to foundries, "
        "memory makers and IDMs. Their revenue is driven by customers' capital expenditure, recognized when tools ship "
        "or are accepted, so it lags customers' investment decisions. Inventory includes tools in production and "
        "systems shipped but not yet accepted, so inventory dynamics can reflect expected future shipments as well as "
        "demand slowdowns. Customer CAPEX is investigated later through cross-subsector relationships."
    ),
    "limitations": [
        "**Equipment revenue is not bookings or backlog.** Orders, book-to-bill and backlog were not collected; revenue "
        "and inventory signals are only indirect proxies for order-to-revenue conversion.",
        "ASML estimates and actuals are in EUR (consistent within I/B/E/S comparisons); Tokyo Electron reports in JPY "
        "and its CAPEX is semiannual (no CAPEX signals are selected here).",
        "ACM Research listed in November 2017 and is much smaller than its peers; its percentage changes are large and "
        "dominate full-range plots (a central-range panel is added where needed).",
        "Fiscal years end in June (Lam Research, KLA), late October (Applied Materials), March (Tokyo Electron) and "
        "December (ASML, ACM Research). KLA acquired Orbotech in February 2019 (inorganic growth).",
    ],
    "signals": [
        ("revenue_growth_qoq",
         "Near-term change in tool shipments and acceptances.",
         "QoQ revenue growth may be lumpy because of large tool shipments; it may still identify turning points "
         "earlier than YoY growth."),
        ("revenue_growth_yoy",
         "Realized equipment demand, controlling for seasonality.",
         "Equipment revenue growth may be more cyclical than chip-design revenue growth, reflecting customers' "
         "investment cycles."),
        ("revenue_accel_yoy",
         "Inflections in realized equipment demand.",
         "Revenue acceleration may change sign at broadly similar dates across toolmakers if customer CAPEX cycles "
         "dominate company-specific factors."),
        ("inventory_growth_yoy",
         "Accumulation of tools in production, evaluation systems and components.",
         "Inventory growth may rise ahead of expected shipment increases (preparation) or during slowdowns (unsold "
         "tools); the two cases may be distinguishable by subsequent revenue growth."),
        ("inventory_absorption_gap",
         "Whether revenue growth outpaces inventory growth.",
         "Negative gaps followed by revenue acceleration would be consistent with preparation for demand; negative gaps "
         "followed by deceleration would be consistent with a slowdown."),
        ("cogs_inventory_growth_gap",
         "Cost-based consumption versus accumulation.",
         "This gap may track the revenue-based gap; divergences may reflect pricing or product-mix changes."),
        ("dio_days",
         "Days of inventory; long manufacturing cycles make levels high for toolmakers.",
         "DIO levels may differ structurally by tool type and company; changes may be more informative than levels."),
        ("dio_change_yoy",
         "Seasonality-controlled change in inventory days.",
         "Increases in DIO may precede revenue slowdowns, unless they reflect preparation for large shipment ramps."),
        ("gross_margin",
         "Pricing power and mix (e.g. EUV lithography for ASML).",
         "Gross margin may rise in strong demand phases through utilization and pricing, and may differ structurally "
         "by company."),
        ("gross_margin_change_yoy",
         "Change in pricing power and utilization.",
         "Margin expansion may coincide with revenue acceleration (operating leverage)."),
        ("revenue_revision_fq1",
         "Near-term changes in expected equipment demand.",
         "Upward FQ1 revisions may precede realized revenue acceleration, as customers' investment plans become known."),
        ("revenue_revision_fy1",
         "Changes in expected annual equipment demand, linked to customers' annual CAPEX plans.",
         "FY1 revisions may move in the same direction across toolmakers during industry-wide CAPEX changes."),
        ("expected_revenue_growth_yoy_fq1",
         "Analysts' expected year-on-year growth for the next quarter.",
         "Expected growth may track realized growth; departures may signal anticipated inflections."),
        ("revenue_growth_expectation_gap",
         "Whether analysts expect growth to strengthen or weaken relative to recently realized growth.",
         "Positive gaps may precede realized acceleration; alternatively the gap may mainly mean-revert."),
        ("revenue_surprise",
         "Realized revenue relative to the latest pre-announcement monthly consensus.",
         "Surprises may cluster in sign during demand upturns or downturns, which would suggest analysts adjust slowly."),
    ],
}


def subsector_names() -> list[str]:
    return list(SUBSECTORS)


def selected(subsector: str) -> list[str]:
    return [s[0] for s in SUBSECTORS[subsector]["signals"]]
