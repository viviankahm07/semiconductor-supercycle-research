`# Project Planning
## Section 1: Data 

### Subsectors & Companies) 
- **End-market demand:** Microsoft (MSFT), Amazon (AMZN), Alphabet (GOOGL), Meta (META)
- **Chip design:** NVIDIA (NVDA), AMD (AMD), Broadcom (AVGO), Marvell (MRVL)
- **Memory:** SK Hynix, Micron (MU), Samsung Electronics
- **Foundries:** TSMC (TSM), Intel (INTC), GlobalFoundries (GFS)
- **Packaging & testing:** ASE Technology (ASX), Amkor (AMKR), JCET 
- **Semiconductor manufacturing equipment:** ASML (ASML), Applied Mateirals (AMAT), Lam Research (LRCX), KLA (KLAC), Tokyo Electron, ACM Research (ACMR) 

### Quantitative Data) 
- **Universal Company Metrics**: Revenue, COGS, Inventory, Gross margin, CAPEX, PP&E, historical stock prices, P/E 
- **End-market demand (Is end-market infrastructure accelerating or decelerating?)**: Total capex, CAPEX guidance, cloud revenue, revenue guidance
- **Chip design (Can chip designers secure enough manufacturing capacity to meet increases in customer demand?)**: Data center revenue, AI accelerator revenue, product shipments, inventory, manufacturing purchase commitments, backlog/customer orders, revenue guidance
- **Memory (Is memory demnad growing faster than production capacity?)**: DRAM revenue, NAND revenue, HBM revenue, DRAM/NAND shipments, DRAN/NAND Average Selling Price (ASP), bit production growth 
- **Foundries (Are foundries approaching capacity constraints, and how quickly are they investing to expand supply?**: Foundry revenue, wafer shipments, wafer production capacity, fab utilization rate
- **Packaging & Testing (Is advanced packaging becoming a bottleneck as demand for increasingly complex AI chips grows?)**: Packaging and testing revenue, advanced packaging revenue, packaging capacity, capacity utilization, packaging CAPEX 
- **Semiconductor manufacturing equipment (Are semiconductor manufacturers accelerating investment in new production capacity?)**: Equipment revenue, equipment orders, order backlog, equipment shipments

## Section 2: Supply-Demand Signal Engineering 
- **Growth and acceleration**: calculate QoQ and YoY growth rates, changes in growth rates, and historical standardized scores for each company 
- **Subsector signals**: construct supply-demand imbalance indicators for each subsector (use aggregated subsector revenue to combine) 

### Within-Subsector Signals

Notation:
- g(x): YoY growth of metric x
- a(x): Growth acceleration of metric x
- z(x): Historically standardized YoY growth of metric x
- Δ(x): Quarter-over-quarter change in metric x

#### End-Market Demand

| Signal | Calculation | Economic Interpretation |
|---|---|---|
| Capex momentum | g(CAPEX) | Growth in infrastructure investment |
| Capex acceleration | a(CAPEX) | Whether spending growth is accelerating |
| Capex guidance revision | New guidance − Previous comparable guidance | Changes in expected future spending |
| Capex intensity | CAPEX / Revenue | Investment relative to business size |
| Cloud demand momentum | g(Cloud Revenue) | Growth in underlying cloud demand |

#### Chip Design

| Signal | Calculation | Economic Interpretation |
|---|---|---|
| AI demand momentum | g(Data Center Revenue) | Growth in realized AI chip demand |
| Inventory absorption | g(Revenue) − g(Inventory) | Whether sales are outpacing inventory buildup |
| Inventory pressure | Average Inventory / Quarterly COGS × Days in Quarter | Inventory days outstanding |
| Supply procurement | g(Manufacturing Purchase Commitments) | Changes in committed future manufacturing supply |
| Order momentum | g(Customer Orders) | Growth in forward demand |
| Guidance revision | New guidance − Previous comparable guidance | Changes in near-term revenue expectations |

#### Memory

| Signal | Calculation | Economic Interpretation |
|---|---|---|
| Memory demand momentum | g(Bit Shipments) | Growth in realized memory demand |
| Memory supply momentum | g(Bit Production) | Growth in memory production |
| Memory imbalance | g(Bit Shipments) − g(Bit Production) | Whether shipments are outpacing production |
| Pricing momentum | g(ASP) | Changes in memory pricing |
| Inventory absorption | g(Memory Revenue) − g(Memory Inventory) | Inventory correction or accumulation |
| Memory investment | a(Memory CAPEX) | Acceleration in future capacity investment |

#### Foundries

| Signal | Calculation | Economic Interpretation |
|---|---|---|
| Wafer shipment momentum | g(Wafer Shipments) | Growth in realized manufacturing volume |
| Capacity growth | g(Wafer Capacity) | Growth in manufacturing supply |
| Capacity pressure | g(Wafer Shipments) − g(Wafer Capacity) | Whether shipments are growing faster than capacity |
| Utilization pressure | Fab Utilization Rate | Tightness of manufacturing capacity |
| Utilization momentum | Δ(Fab Utilization Rate) | Improving or declining capacity usage |
| Foundry investment | a(Foundry CAPEX) | Acceleration in future production investment |

#### Packaging & Testing

| Signal | Calculation | Economic Interpretation |
|---|---|---|
| Advanced packaging momentum | g(Advanced Packaging Revenue) | Growth in realized high-end packaging demand |
| Capacity growth | g(Packaging Capacity) | Expansion in packaging supply |
| Packaging pressure | z(Advanced Packaging Revenue) − z(Packaging Capacity) | Proxy for an emerging packaging bottleneck |
| Utilization pressure | Packaging Utilization Rate | Tightness of packaging capacity |
| Packaging investment | a(Packaging CAPEX) | Acceleration in future packaging investment |

#### Semiconductor Manufacturing Equipment

| Signal | Calculation | Economic Interpretation |
|---|---|---|
| Equipment demand momentum | g(Equipment Orders) | Growth in forward equipment demand |
| Equipment shipment momentum | g(Equipment Shipments) | Growth in realized equipment deliveries |
| Book-to-bill ratio | Equipment Booking Value / Comparable Equipment Revenue | Whether bookings are outpacing sales |
| Backlog momentum | g(Order Backlog) | Growth in unfulfilled equipment orders |
| Equipment demand acceleration | a(Equipment Orders) | Whether equipment demand is accelerating |

- **Cross subsector signals**: Indicators to capture relationships between subsectors 

### Cross-Subsector Signals

#### End-Market Demand Propagation

| Signal | Calculation | Affected Subsector | Economic Interpretation |
|---|---|---|---|
| AI investment momentum | a(Hyperscaler CAPEX) | Chip Design | Acceleration in demand for AI chips |
| Compute fulfillment pressure | z(Hyperscaler CAPEX) − z(AI Chip Shipments) | Chip Design | Potential imbalance between infrastructure investment and chip availability |
| Memory demand pressure | z(Hyperscaler CAPEX) − z(Memory Bit Production) | Memory | Potential memory supply constraints arising from infrastructure demand |

#### Chip Design Demand Propagation

| Signal | Calculation | Affected Subsector | Economic Interpretation |
|---|---|---|---|
| Foundry demand momentum | g(Chip Design Revenue) | Foundries | Increasing manufacturing demand from chip designers |
| Wafer supply pressure | z(Chip Design Revenue) − z(Wafer Capacity) | Foundries | Potential imbalance between chip demand and manufacturing capacity |
| AI memory demand momentum | g(AI Accelerator Shipments) | Memory | Increasing demand for memory, particularly HBM |
| Packaging bottleneck pressure | z(AI Accelerator Shipments) − z(Advanced Packaging Capacity) | Packaging & Testing | Potential advanced packaging capacity constraints |

#### Manufacturing Investment Propagation

| Signal | Calculation | Affected Subsector | Economic Interpretation |
|---|---|---|---|
| Foundry investment momentum | a(Foundry CAPEX) | Manufacturing Equipment | Increasing equipment demand from foundries |
| Memory investment momentum | a(Memory CAPEX) | Manufacturing Equipment | Increasing equipment demand from memory manufacturers |
| Packaging investment momentum | a(Packaging CAPEX) | Manufacturing Equipment | Increasing demand for packaging and testing equipment |
| Aggregate manufacturing investment | g(Foundry CAPEX + Memory CAPEX + Packaging CAPEX) | Manufacturing Equipment | Overall growth in manufacturing equipment demand |

#### Equipment-to-Capacity Feedback

| Signal | Calculation | Affected Subsector | Economic Interpretation |
|---|---|---|---|
| Manufacturing capacity leading indicator | g(Front-End Equipment Shipments) | Foundries, Memory | Leading indicator of future fabrication capacity expansion |
| Packaging capacity leading indicator | g(Back-End Equipment Shipments) | Packaging & Testing | Leading indicator of future packaging capacity expansion |

## Section 3: Temporal Supply Chain Modelling 
- **Lead-lag analysis**: Identify if changes in one subsector precedes changes in another
- **Signal propagation**: Estimate direction, magnitude, and time lag of supply-demand relationships 
- **Temporal modelling**: Use historical data to model how supply-demand conditions evolve over time 

## Section 4: Probabilistic Subsector Forecasting 
- **Prediction targets**: Define future subsector revenue growth, margin changes, and equity returns 
- **Probabalistic modelling**: Generate probability distributions of future outcomes using supply-demand signals and learned temporal relationships 
- **Subsector ranking**: Estimate and compare each subsector's probability of outperfroming the broader semiconductor sector over different horizons 

## Section 5: Historical Backtesting 
- **Data split**: Use data from 2015 - 2021 for analysis, 2022 - 2026 for testing 
- **Evaluation**: evaluate finalized signals, calculate IC and IR, assess forecast accuracy

## Future Plans 
- Qualitative data component - include AI analysis of earnigns calls, etc. 
- Split semiconductor manufacturing equipment into different sections (ex. deposition, lithography, etching & cleaning) 