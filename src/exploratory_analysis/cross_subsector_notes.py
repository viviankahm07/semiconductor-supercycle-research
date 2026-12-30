"""Draft research notes for the cross-subsector exploratory document.

Written from the analysis-period CSV values only (observation dates 2015-03-31..
2021-12-31). Numeric facts in the document are recomputed by the runner from the
signal files; the prose here interprets them. Every recommendation is a
PRELIMINARY suggestion, not a researcher decision: the decision checkboxes in the
document are always left unticked. The notes are used only when the document is
first created; an existing document is never rewritten.

Public version: estimated statistics have been replaced with qualitative wording.
Every recommendation (Retain / Deprioritize) is unchanged.
"""
from __future__ import annotations

R, D = "Retain", "Deprioritize"

ACCEL_REC = (D, "Acceleration spreads are, by construction, approximately the quarter-on-quarter change of the "
                "raw spread (see the identity check in the coverage line); they add many sign changes and little "
                "information beyond the raw variant at this stage.")

# relationship -> {"obs": interpretation common to all variants,
#                  "<transformation>": variant-specific remark,
#                  "rec": {transformation: (recommendation, reason)}}
NOTES: dict[str, dict] = {}

# --------------------------------------------------------------------------- #
# 4.1 Demand transmission
# --------------------------------------------------------------------------- #
NOTES["dt_end_market_to_chip_design"] = {
    "obs": "The two legs alternate in leading the spread. In 2016-2017 chip-design revenue growth exceeded "
           "hyperscaler CAPEX growth, so the spread was negative; the chip-design leg in these years includes "
           "inorganic growth from Avago's acquisition of Broadcom Corporation (February 2016), and Broadcom is the "
           "dominant constituent. In 2018 the sign reversed abruptly as end-market CAPEX growth surged while "
           "chip-design growth stayed comparatively steady. From 2019 onward the spread averaged close to zero: "
           "both legs weakened together in 2019 and recovered together in 2020-2021. End-market CAPEX also contains "
           "land, buildings and non-semiconductor equipment, so the 2018 surge overstates the semiconductor content "
           "of hyperscaler demand. The phases do not show a simple pattern of CAPEX expanding first and chip "
           "revenue following; relative timing is left to the lead-lag stage.",
    "standardized": "Standardization concentrates the series into one strongly positive episode (2018) and a "
                    "negative 2020-2021 phase in which chip-design growth was high relative to its own history.",
    "rec": {"raw": (R, "Core demand-chain relationship; distinct 2016-2017, 2018 and 2019-2021 phases."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "Removes the volatility difference between the CAPEX and revenue legs; keep as "
                                "the scale-free counterpart of the raw spread.")},
}
NOTES["dt_end_market_to_memory"] = {
    "obs": "End-market CAPEX growth exceeded memory revenue growth in most quarters, so the raw level mostly "
           "measures the structural growth difference between hyperscaler investment and memory revenue. The few "
           "negative quarters fall in 2017, at the peak of the memory upcycle. The positive 2019 spread reflects "
           "memory revenue contracting while CAPEX growth merely slowed, i.e. a memory-specific downturn rather "
           "than weaker infrastructure demand. The memory leg is dominated by Samsung Electronics, whose "
           "consolidated revenue includes mobile, display and consumer products, so the leg understates the "
           "amplitude of the pure memory cycle.",
    "standardized": "After standardization the 2017 memory upcycle becomes a clear negative phase and the 2018 "
                    "CAPEX surge a positive one; 2019-2021 stay close to the historical norm.",
    "rec": {"raw": (R, "Despite the positive level bias, the swings line up with the 2017 upcycle, the 2018 CAPEX "
                       "surge and the 2019 memory contraction."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "Removes the persistent positive level, which is the main weakness of the raw "
                                "variant.")},
}
NOTES["dt_chip_design_to_foundries"] = {
    "obs": "Chip-design revenue grew faster than foundry revenue in a majority of quarters. The large positive "
           "values in 2016-2017 coincide with the inorganic Broadcom growth in the chip-design leg, while foundry "
           "revenue grew slowly. The foundry leg is the revenue sum of TSMC and Intel (GlobalFoundries enters only "
           "at the end of the analysis period), and Intel is the dominant constituent, so the leg mostly reflects "
           "an integrated manufacturer's own product revenue rather than wafer-foundry revenue. The 2019 negative "
           "values correspond to chip-design revenue contracting while foundry revenue was broadly flat; the 2020 "
           "trough occurs when foundry revenue growth exceeded chip-design growth; 2021 turns clearly positive as "
           "chip-design growth accelerated.",
    "standardized": "Mostly negative through 2017-2020 and positive in 2021, with several sign changes.",
    "rec": {"raw": (R, "Core demand-chain relationship; interpret with the Intel-dominance caveat."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "Chip-design growth is far more volatile than foundry growth; the standardized "
                                "variant puts both legs on a comparable scale.")},
}
NOTES["dt_chip_design_to_packaging"] = {
    "obs": "The spread is small relative to its legs. In 2016 both legs carry inorganic growth (Avago-Broadcom in "
           "chip design; JCET's 2015 acquisition of STATS ChipPAC in packaging), and the two largely offset. The "
           "packaging leg has two constituents (Amkor, JCET) until ASE Technology Holding enters in 2018, after "
           "which ASE dominates; ASE's own growth may include the April 2018 ASE-SPIL combination. Some March "
           "observations are missing because one of the two packaging constituents was stale. The 2019 negative "
           "phase reflects chip-design revenue contracting while packaging revenue still grew; the positive 2021 "
           "phase reflects chip-design growth outpacing packaging.",
    "standardized": "Stays near the historical norm with frequent sign changes; no clear phases.",
    "rec": {"raw": (R, "Plausible sign pattern (negative 2019, positive 2021) and few distortions once the 2016 "
                       "acquisitions offset."),
            "acceleration": ACCEL_REC,
            "standardized": (D, "The raw spread is already centred near zero; the standardized variant loses "
                                "quarters to warm-up and shows no persistent phases.")},
}
NOTES["dt_foundries_to_packaging"] = {
    "obs": "Foundry revenue grew more slowly than packaging revenue in most quarters. The 2016 trough is the "
           "JCET-STATS ChipPAC acquisition in the packaging leg, not a demand effect. Outside 2016 the spread is "
           "modestly negative; only 2020 shows positive values, when foundry revenue growth picked up. Economically "
           "the relationship is weakened by the composition of the foundry leg: Intel, its dominant constituent, "
           "assembles and tests most of its own products, so a large part of foundry-leg revenue does not pass "
           "volume to the outsourced packaging companies.",
    "standardized": "Removes the structural negative level: positive in 2018 and 2020, negative in 2021; few sign "
                    "changes.",
    "rec": {"raw": (D, "Persistent negative level, the 2016 extreme is an acquisition, and the Intel-dominated "
                       "foundry leg weakens the wafer-to-back-end interpretation."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "The only variant that removes the structural level; keep for review of the leg "
                                "composition.")},
}

# --------------------------------------------------------------------------- #
# 4.2 Supply-demand imbalances: inventory growth and efficiency gaps
# --------------------------------------------------------------------------- #
NOTES["inv_gap_end_market_chip_design"] = {
    "obs": "Chip-design inventory grew quickly in 2016-2017 (Broadcom Corporation's inventory included) and again "
           "in 2021, close to or above CAPEX growth, giving negative or near-zero spreads. The large positive 2018 "
           "values come almost entirely from the end-market CAPEX surge, while designer inventory growth slowed. "
           "The 2019 minimum combines weak CAPEX growth with designer inventory still growing, the pattern the "
           "hypothesis associates with an inventory correction. In 2021 inventory growth nearly matched CAPEX "
           "growth, so the spread stayed near zero despite strong demand, consistent with inventory building during "
           "the 2021 shortage.",
    "standardized": "Positive 2018, negative 2021; few sign changes.",
    "rec": {"raw": (R, "The 2019 correction pattern matches the hypothesis; the 2018 extreme is a CAPEX-leg effect "
                       "to keep in mind."),
            "standardized": (R, "Few sign changes and a distinct 2021 phase that the raw spread hides.")},
}
NOTES["inv_eff_gap_end_market_chip_design"] = {
    "obs": "Chip-design ΔDIO alternates sign almost every year. The positive 2018 phase combines the CAPEX surge "
           "with falling designer DIO. The negative 2019 phase combines weak CAPEX growth with lengthening DIO, the "
           "weak-demand/lengthening-DIO pattern in the hypothesis. The extreme 2018 value measures how far CAPEX "
           "growth was from its preceding three-year history, not an inventory event. The researcher deprioritized "
           "chip_design.dio_change_yoy at the company level; it is kept here only as a required dependency.",
    "rec": {"standardized": (R, "The only variant of this relationship; distinct 2018 and 2019 phases. Review "
                                "together with the company-level deprioritization of chip-design ΔDIO.")},
}
NOTES["inv_gap_end_market_memory"] = {
    "obs": "Memory inventory kept growing through 2017-2019 while end-market CAPEX growth surged in 2018 and then "
           "slowed. The 2019 negative phase is inventory still growing while CAPEX growth fell and memory revenue "
           "contracted, the inventory build-up the hypothesis associates with price declines. In 2020 memory "
           "inventory declined slightly while CAPEX grew, giving a positive spread. Samsung dominates the inventory "
           "leg, and its inventory includes finished goods of non-memory businesses.",
    "standardized": "Negative in 2017 and 2019, positive in 2018 and 2020; several sign changes.",
    "rec": {"raw": (R, "The 2019 inventory build-up and 2020 drawdown are visible as hypothesized."),
            "standardized": (R, "Separates the 2017 and 2019 negative episodes, which have different causes.")},
}
NOTES["inv_eff_gap_end_market_memory"] = {
    "obs": "Memory DIO lengthened in every year from 2015 to 2019 and shortened in 2020-2021. Because DIO "
           "lengthened even during the 2017-2018 upcycle, only the standardized ΔDIO separates 2019 (DIO rising "
           "while CAPEX weakened: negative) from 2018 and 2020 (positive; DIO falling in 2020). The 2019 negative "
           "phase coincides with the memory revenue contraction. The researcher deprioritized memory.dio_change_yoy "
           "at the company level; it is kept here only as a required dependency.",
    "rec": {"standardized": (R, "Clear 2018 / 2019 / 2020 phases; review together with the company-level "
                                "deprioritization of memory ΔDIO.")},
}
NOTES["inv_gap_chip_design_foundries"] = {
    "obs": "Foundry inventory (TSMC and Intel; GlobalFoundries enters only at the end of the analysis period) grew "
           "in every year, with faster growth in 2015 and 2018, while chip-design revenue was far more cyclical. "
           "The negative spreads of 2015 and 2019 combine weak designer revenue with foundry inventory still "
           "growing, consistent with work-in-process accumulating ahead of demand. 2018 is near zero because "
           "foundry inventory growth matched designer revenue growth. Intel's inventory is a large part of the leg "
           "and includes its own finished goods, not only foundry work-in-process.",
    "standardized": "Long phases: negative 2018-2019, positive 2020-2021; few sign changes.",
    "rec": {"raw": (R, "The 2015 and 2019 negative phases match the hypothesis."),
            "standardized": (R, "Smooth, persistent phases with few sign changes.")},
}
NOTES["inv_eff_gap_chip_design_foundries"] = {
    "obs": "Foundry DIO lengthened in most years, with a clear shortening in 2020. The gap is negative in 2017-2019 "
           "(foundry DIO lengthening while designer growth slowed), strongly positive in 2020 (designer revenue "
           "growth with foundry DIO shortening) and smaller in 2021 as foundry DIO lengthened again. Sign changes "
           "are few. foundries.dio_change_yoy was not reviewed in the company-level exploratory analysis.",
    "rec": {"standardized": (R, "Persistent, interpretable phases; the company-level foundry ΔDIO it depends on "
                                "should be reviewed.")},
}
NOTES["inv_gap_chip_design_packaging"] = {
    "obs": "Packaging inventory is mostly materials and supplies for a service business. Its growth is driven by "
           "the same acquisitions as packaging revenue (JCET-STATS ChipPAC in 2016). The spread follows the "
           "chip-design revenue leg (negative 2015 and 2019, positive 2016 and 2018). In 2021 packaging inventory "
           "growth roughly matched designer revenue growth, leaving the spread near zero. "
           "packaging_testing.inventory_growth_yoy was not reviewed in the company-level exploratory analysis.",
    "standardized": "Moderate range with frequent sign changes over a short history.",
    "rec": {"raw": (D, "Variation comes mainly from the designer-revenue leg; packaging inventory carries little "
                       "cyclical information and is distorted by acquisitions."),
            "standardized": (D, "Frequent sign changes, and the same leg-composition weakness.")},
}
NOTES["inv_eff_gap_chip_design_packaging"] = {
    "obs": "Packaging ΔDIO is small, so its standardized term moves on small absolute changes. The valid history is "
           "short (first values in 2018). The 2019 negative phase comes mainly from the designer-demand term. "
           "packaging_testing.dio_change_yoy was not reviewed in the company-level exploratory analysis.",
    "rec": {"standardized": (D, "Short history and a near-flat packaging ΔDIO; the hypothesis already expected "
                                "a weak signal.")},
}

# --------------------------------------------------------------------------- #
# 4.2 Supply-demand imbalances: capacity growth gaps
# --------------------------------------------------------------------------- #
NOTES["cap_gap_end_market_memory"] = {
    "obs": "Memory PP&E growth accelerated in 2017-2018 and slowed markedly in 2019-2020; end-market CAPEX grew "
           "faster in most quarters. The negative values in 2017 are the only period in which memory asset growth "
           "outpaced hyperscaler CAPEX: the capacity build of the 2017 upcycle. The near-zero 2019 average reflects "
           "both legs slowing together. Memory PP&E is dominated by Samsung and includes non-memory fabs and "
           "display assets.",
    "standardized": "Strongly negative in 2017, positive in 2018, then close to the historical norm.",
    "rec": {"raw": (R, "Identifies the 2017 memory capacity build against demand."),
            "standardized": (R, "Removes the persistent positive level; few sign changes.")},
}
NOTES["cap_gap_chip_design_foundries"] = {
    "obs": "Foundry PP&E growth rose from about zero in 2015-2016 to sustained expansion in 2017-2021, so the raw "
           "spread fell from clearly positive (2016) to negative (2019) and stayed near zero in 2020 despite solid "
           "designer growth: the foundry asset base expanded ahead of designer demand. 2021 turns positive again as "
           "designer growth outpaced PP&E growth.",
    "standardized": "Negative for 2017-2020 and positive only in 2021, so it behaves as a slow regime indicator "
                    "rather than a cycle oscillator.",
    "rec": {"raw": (R, "Shows the 2017-2020 expansion of foundry assets ahead of demand."),
            "standardized": (R, "Very persistent; complements the raw spread as a regime measure.")},
}
NOTES["cap_gap_chip_design_packaging"] = {
    "obs": "Packaging PP&E growth is dominated by 2016 (JCET-STATS ChipPAC) and 2018 (ASE Technology entering the "
           "set). The raw extremes at the end of 2015 and 2016 are acquisition effects. The positive 2021 spread "
           "reflects designer revenue growth well ahead of packaging PP&E growth.",
    "standardized": "Mildly positive in 2017, negative in 2019 and positive in 2021; few sign changes.",
    "rec": {"raw": (D, "The extremes are acquisitions, not capacity decisions."),
            "standardized": (R, "The 2017-2021 values are persistent and less dominated by the 2015-2016 "
                                "acquisitions; note that the z history window still contains them in 2017.")},
}

# --------------------------------------------------------------------------- #
# 4.3 Capacity investment: demand-investment gaps
# --------------------------------------------------------------------------- #
NOTES["invest_gap_end_market_memory"] = {
    "obs": "Memory CAPEX swung far more than hyperscaler CAPEX, with Samsung the dominant constituent of the leg: a "
           "boom in 2017 and a cut in 2019. The positive spreads of 2015 and 2017 mark memory investment booms. The "
           "2018 trough is the end-market CAPEX surge, not a memory cut (memory CAPEX still grew). The negative "
           "2019 value reflects the memory CAPEX cut. Some March observations are missing because of stale "
           "exclusion.",
    "standardized": "Positive in 2017, strongly negative in 2018, close to the historical norm in 2019-2021.",
    "rec": {"raw": (R, "The 2015/2017 memory booms and the 2019 cut are visible as hypothesized; the 2018 trough "
                       "belongs to the end-market leg."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "Keeps the 2017 boom and 2018 trough on a comparable scale.")},
}
NOTES["invest_gap_chip_design_foundries"] = {
    "obs": "Foundry CAPEX is the sum of two companies (TSMC and Intel; the dominant constituent alternates between "
           "them) and is lumpy from quarter to quarter, so the spread changes sign often. Annual phases are easier "
           "to read. Foundries invested ahead of designer demand in 2017 and 2019 (designer revenue contracted in "
           "2019). They invested behind it in 2015, 2016 (designer revenue inflated by the Broadcom acquisition) "
           "and 2021 (strong designer revenue growth).",
    "standardized": "Positive 2017 and 2019, negative 2021; few sign changes.",
    "rec": {"raw": (R, "Core investment relationship; read on annual phases because quarterly foundry CAPEX "
                       "is lumpy."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "Fewer sign changes than raw; same phases.")},
}
NOTES["invest_gap_chip_design_packaging"] = {
    "obs": "Packaging CAPEX includes the 2016 integration of STATS ChipPAC into JCET and, from 2018, ASE "
           "Technology. Quarterly values swing widely within 2016. With frequent sign changes the raw spread has "
           "little persistence. The researcher deprioritized packaging_testing.capex_accel_yoy at the company "
           "level; it is kept only as a dependency of the acceleration variant.",
    "standardized": "Positive 2017-2019 and negative 2021; few sign changes.",
    "rec": {"raw": (D, "Frequent sign changes, with acquisition-driven extremes."),
            "acceleration": (D, "Same reason as the other acceleration spreads; it also depends on a "
                                "company-level signal the researcher deprioritized."),
            "standardized": (R, "The only persistent variant (few sign changes).")},
}

# --------------------------------------------------------------------------- #
# 4.3 Capacity investment: equipment demand transmission
# --------------------------------------------------------------------------- #
NOTES["equip_dt_foundries_to_equipment"] = {
    "obs": "Equipment revenue (six makers, the most diversified leg in the analysis) moved smoothly through the "
           "cycle: weak in 2015 and 2019, strong in 2017 and 2021. The foundry CAPEX leg is lumpy and has only two "
           "companies, so most of the spread's variation is foundry-CAPEX timing. The positive 2016 and 2019 values "
           "occurred when foundry CAPEX held up while equipment revenue was weak. 2019 is consistent with foundries "
           "continuing to invest through a memory-led equipment downturn. The negative values in 2015 and early "
           "2021 are foundry-leg events.",
    "standardized": "Positive 2019, negative 2017 and 2021; few sign changes.",
    "rec": {"raw": (R, "Economically direct (foundries are major tool buyers); read with the lumpy-CAPEX caveat."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "Few sign changes; the 2019 divergence stands out.")},
}
NOTES["equip_dt_memory_to_equipment"] = {
    "obs": "Memory CAPEX ran ahead of equipment revenue in 2015 and 2017. It fell behind in 2018, when memory CAPEX "
           "growth slowed sharply while equipment revenue still grew, and stayed slightly negative in 2019-2021. "
           "Sign changes are frequent. Samsung dominates the CAPEX leg and its CAPEX includes non-memory fabs and "
           "display lines.",
    "standardized": "Positive 2017 and 2019, negative 2018; frequent sign changes.",
    "rec": {"raw": (R, "The 2017 memory investment surge and 2018 reversal are visible."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "Retain for comparability with the foundry version; it oscillates more.")},
}
NOTES["equip_dt_packaging_to_equipment"] = {
    "obs": "Packaging CAPEX buys mainly back-end tools (bonders, test and handling equipment), which the selected "
           "front-end equipment makers supply only in part. The raw extremes in 2016-2017 are acquisition effects "
           "around the JCET-STATS integration, and sign changes are frequent. This relationship changed most under "
           "the Section 2 aggregation (see section 1.2).",
    "rec": {"raw": (D, "Weak economic link and acquisition-driven extremes."),
            "acceleration": ACCEL_REC,
            "standardized": (D, "Same weak link; most sensitive to the aggregation method.")},
}
NOTES["equip_dt_manufacturing_to_equipment"] = {
    "obs": "The combined CAPEX leg is a matched sum over foundries, memory and packaging companies, with each "
           "member subsector required to meet its own coverage rule, so no company is counted twice. Samsung is the "
           "largest single constituent. The spread is the smallest of the equipment relationships, consistent with "
           "combined CAPEX being the broadest measure of tool demand. Phases: CAPEX growth ahead of equipment "
           "revenue in 2017, a reversal in 2018 as CAPEX growth slowed while equipment revenue still grew, and "
           "equipment revenue ahead of CAPEX in 2021. Some March observations are missing because a member "
           "subsector failed coverage after stale exclusion.",
    "standardized": "Negative 2017-2018, positive 2019, close to the historical norm after; few sign changes.",
    "rec": {"raw": (R, "The most economically direct equipment-demand measure."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "Complements the raw spread on a scale-free basis.")},
}

# --------------------------------------------------------------------------- #
# 4.3 Capacity investment: equipment-capacity expansion gaps
# --------------------------------------------------------------------------- #
NOTES["expansion_gap_equipment_foundries"] = {
    "obs": "Both legs are smooth aggregates (equipment revenue; foundry net PP&E), giving the most persistent "
           "spread in the capacity family. It is positive through 2015-2018 and negative through 2019-2020: 2019 "
           "combines contracting equipment revenue with foundry PP&E still growing. It turns positive again in "
           "2021, as equipment revenue outpaced foundry PP&E growth.",
    "standardized": "Negative 2019-2020, positive 2021; few sign changes.",
    "rec": {"raw": (R, "Persistent phases with an interpretable 2019 divergence."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "Same phases on a scale-free basis.")},
}
NOTES["expansion_gap_equipment_memory"] = {
    "obs": "Similar shape to the foundry version, but with the 2018 spread near zero, because memory PP&E grew "
           "almost as fast as equipment revenue at the peak of the memory build-out. 2019 is negative. 2020 is "
           "positive because memory PP&E growth slowed while equipment revenue recovered.",
    "standardized": "Negative 2017-2019, positive 2020-2021; few sign changes.",
    "rec": {"raw": (R, "Captures the 2018 memory build-out and the 2020 slowdown in memory asset growth."),
            "acceleration": ACCEL_REC,
            "standardized": (R, "Very persistent, few sign changes.")},
}
NOTES["expansion_gap_equipment_packaging"] = {
    "obs": "Front-end equipment revenue is only loosely related to outsourced packaging assets. The raw extremes in "
           "2016-2017 are acquisitions in the packaging PP&E leg, including the year after the JCET-STATS "
           "consolidation dropped out of the comparison.",
    "rec": {"raw": (D, "Weak economic link; extremes are acquisition effects."),
            "acceleration": ACCEL_REC,
            "standardized": (D, "Weak economic link; large change under the Section 2 aggregation.")},
}

# --------------------------------------------------------------------------- #
# Final summary text (section 5)
# --------------------------------------------------------------------------- #
KEY_FINDINGS = [
    "Three phases recur across most relationships in 2015-2021: a 2017 upcycle (memory revenue, memory CAPEX and "
    "equipment revenue all accelerating), a 2018 end-market CAPEX surge that dominates every spread with an "
    "end-market leg, and a 2019 contraction concentrated in memory and equipment, followed by a 2020-2021 recovery.",
    "Spreads between smooth aggregates (equipment revenue against foundry or memory PP&E; chip-design revenue "
    "against foundry PP&E) are the most persistent. Spreads involving quarterly CAPEX of two- or three-company "
    "subsectors change sign much more often.",
    "Several raw spreads have a persistent sign (end market − memory mostly positive; foundries − packaging "
    "mostly negative). For these, the standardized variant is the one that can change sign with the cycle.",
    "Concentration is a first-order issue: Samsung (memory), Intel (foundries) and ASE "
    "(packaging from 2018) dominate their aggregates. These are the Section 2 "
    "aggregates, as specified, so the subsector legs largely describe these companies.",
    "Acquisitions create the largest single-quarter values in the packaging and chip-design legs (JCET-STATS "
    "ChipPAC 2015-2016, Avago-Broadcom 2016, ASE-SPIL 2018). The matched-set method removes membership effects "
    "but cannot remove inorganic growth within one company.",
]
REDUNDANT = [
    "Acceleration spreads equal the quarter-on-quarter change of the raw spread exactly in most quarters; "
    "they differ only where the constituent set changes or a raw value is missing. They are preliminarily "
    "deprioritized as redundant with the raw variant.",
    "The end-market relationships (demand transmission, inventory growth gap, capacity gap with memory) share "
    "the same end-market CAPEX leg, so their 2018 extremes are the same event.",
    "inv_gap_* (growth) and inv_eff_gap_* (ΔDIO) relationships use different second legs (inventory growth "
    "against ΔDIO) and diverge in 2017-2018 for memory, so they are complementary rather than redundant.",
    "The foundry and memory equipment-transmission and expansion spreads share the equipment-revenue leg; the "
    "combined-manufacturing version summarizes the individual CAPEX legs without double counting.",
]
LIMITATIONS = [
    "Only 28 calendar quarter ends in the analysis period; standardized variants have fewer (first in 2017) "
    "because of the 8-observation warm-up within a 12-calendar-quarter window.",
    "Stale exclusion (more than 135 days) removes some March observations for several CAPEX and "
    "packaging legs; values are never carried forward or filled.",
    "Foundries have two constituents until GlobalFoundries enters in late 2021; packaging had two until ASE "
    "Technology entered in 2018. Minimum-coverage rules hold, but aggregates are thin.",
    "Consolidated company figures include non-semiconductor businesses (Samsung mobile/display, hyperscaler "
    "real estate in CAPEX, Intel's in-house assembly).",
    "Company-level signals required by Section 3 but not reviewed in the subsector analyses: "
    "foundries.dio_change_yoy, foundries.inventory_growth_yoy, foundries.ppe_accel_yoy, memory.ppe_accel_yoy, "
    "packaging_testing.dio_change_yoy, packaging_testing.inventory_growth_yoy, packaging_testing.ppe_accel_yoy. "
    "Required but deprioritized by the researcher: chip_design.dio_change_yoy, foundries.revenue_accel_yoy, "
    "memory.dio_change_yoy, packaging_testing.capex_accel_yoy.",
]
LEAD_LAG = [
    "End-market CAPEX growth relative to chip-design and memory revenue (dt_end_market_*): does the 2018 "
    "positive phase precede the 2019 contraction of the receiving revenue?",
    "Inventory gaps (inv_gap_end_market_memory, inv_eff_gap_end_market_memory): do negative phases (2019) "
    "precede memory revenue declines, or coincide with them?",
    "Equipment demand transmission (equip_dt_manufacturing_to_equipment, equip_dt_foundries_to_equipment): "
    "does positive manufacturing-CAPEX-minus-equipment-revenue precede equipment revenue acceleration?",
    "Expansion gaps (expansion_gap_equipment_foundries / _memory): does equipment revenue running ahead of PP&E "
    "growth precede faster PP&E growth as tools are installed?",
    "These are hypotheses for the later lead-lag stage only; nothing here tests them.",
]
# Qualitative record only: the measured size of the change is not published (licensed-data derivative).
RECONCILIATION = {
    "date": "2026-12-28",
    "n_signals": 63, "valid_counts_unchanged": True,
    "largest": ["equip_dt_packaging_to_equipment__standardized", "expansion_gap_equipment_packaging__standardized",
                "equip_dt_memory_to_equipment__standardized", "equip_dt_memory_to_equipment__raw",
                "invest_gap_end_market_memory__standardized"],
}
