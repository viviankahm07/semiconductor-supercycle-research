# Data

No data is distributed with this repository. This directory is git-ignored except for this file.

## Required sources

All inputs come from LSEG Workspace (formerly Refinitiv) through the LSEG Data Library and are written to `data/raw/`.

| Dataset | Collection script | Main output |
|---|---|---|
| Quarterly company fundamentals | `src/scripts/collect_fundamentals.py` | `fundamentals_master.csv` |
| Daily prices, total returns and market capitalization | `src/scripts/collect_market_data.py` | `market_data_master.csv` |
| Monthly trailing P/E | `src/scripts/collect_historical_pe.py` | `historical_pe_master.csv` |
| Daily foreign exchange rates | `src/scripts/collect_fx_data.py` | `fx_rates_master.csv` |
| I/B/E/S consensus estimates and reported actuals | `src/scripts/collect_expectations.py` | `expectations_master.csv`, `ibes_actuals_master.csv` |

No industry-level dataset is collected in Version 1. The preprocessing stage reports it as unavailable and continues.

## Why it is excluded

The data is licensed and may not be redistributed. The exclusion also covers everything derived from it: processed
panels, signal time series, figures, estimated statistics, fitted models and backtest results. The exploratory notes
with the researcher's observations are private for the same reason.

## Regenerating the data

You need your own LSEG license, with LSEG Workspace installed, running and signed in on the same machine. Your
agreement governs how you may use the output. From the repository root, with Python 3.12:

```bash
pip install -r requirements-collection.txt

python3 src/scripts/collect_fundamentals.py
python3 src/scripts/collect_market_data.py
python3 src/scripts/collect_historical_pe.py                # writes separate P/E files
python3 src/scripts/collect_historical_pe.py --merge-only   # merges P/E into the market data
python3 src/scripts/collect_fx_data.py
python3 src/scripts/collect_expectations.py
```

Each script accepts `--smoke-test` for a small trial request. Vendor data is revised over time, so a new extraction may
not match the original one exactly. The later stages are listed in the [main README](../README.md#research-pipeline).

## What works without licensed data

| Available | Not available |
|---|---|
| All synthetic unit tests (`python3 -m pytest`) | Integration tests on real data, which skip automatically |
| All source code, `config/` specifications and methodology notes | Every pipeline stage: each needs collected data or the output of an earlier stage |
| The committed signal and temporal relationship decisions in `config/` | Numerical results, figures and fitted models |
