# Signal Pipeline: Regeneration and Outputs

How to regenerate every signal stage and the exploratory outputs. The methodology is defined in
[`supply-demand-signal-engineering.md`](supply-demand-signal-engineering.md); this note is only the runbook.
No data values appear here. All outputs are derived from licensed LSEG/Refinitiv data and are git-ignored
(`data/signals/`, `project-notes/exploratory_analysis*/figures/`).

## Run order

Run from the repository root. Each stage reads only the outputs of the stages before it and refuses to
modify its protected inputs, which it hashes before and after the run.

```bash
python3 src/preprocessing/run_preprocessing.py                     # 0. processed data (see preprocessing.md)
python3 src/signal_engineering/run_company_signals.py              # 1. Section 1 company-level signals
python3 src/signal_engineering/run_within_subsector_signals.py     # 2. Section 2 within-subsector aggregates
python3 src/signal_engineering/run_cross_subsector_signals.py      # 3. Section 3 cross-subsector signals
python3 src/signal_engineering/run_subsector_signals.py            # 4. selection, standardization, final panels
python3 src/exploratory_analysis/run_exploratory_analysis.py       # company-level graphs (+ missing docs)
python3 src/exploratory_analysis/run_cross_subsector_analysis.py   # cross-subsector graphs (+ missing doc)
python3 -m pytest -q                                               # tests
```

Useful options:

| Command | Option | Effect |
|---|---|---|
| `run_within_subsector_signals.py` | `--dry-run` | compute and validate; write nothing |
| `run_cross_subsector_signals.py` | `--dry-run` | compute and validate; write nothing |
| `run_subsector_signals.py` | `--dry-run` | compute and validate; write nothing |
| `run_cross_subsector_analysis.py` | `--graphs-only` | regenerate figures; never touch the document |
| | `--docs-only` | create `cross_subsector.md` only if it is missing |
| | `--family <section or family>` | e.g. `demand_transmission`, `capacity_investment`, `demand_inventory_growth_gap` |
| | `--relationship <name>` | one relationship (repeatable) |

Stage 3 requires the stage 2 outputs and stage 4 requires stages 1-3; each stops if its inputs are missing. After rerunning stage 1 or 2, rerun the
later stages. The exploratory documents (`project-notes/exploratory_analysis.md/*.md`) are created only when
missing; reruns never overwrite observations, reasoning or decision checkboxes.

## Signal selection source

Stages 2 and 4 need the researcher's Retain / Deprioritize decisions. The seven exploratory documents that record them
contain licensed-data derivatives, so they are private.

| Situation | Behaviour |
|---|---|
| The documents record decisions | Decisions are parsed from the documents, as in the original research. Stage 4 writes `config/signal_selection.json`. |
| No document records a decision (absent, or blank templates created by the exploratory runners) | The committed `config/signal_selection.json` is used unchanged and never rewritten. |
| Only some documents record decisions | The run fails. The two sources are never mixed. |

Before use, the committed file is checked for valid and unique decisions. Stage 4 also checks that every signal exists in
the company signal schema and the cross-subsector registry, that every registry signal has a decision, and that the
listed dependencies match the registry. Any mismatch stops the run. Stage 4 records the source used as
`signal_selection_source` in `data/signals/final/validation_issues.csv`.

The later stages do not read the private documents: temporal modelling reads
`config/temporal_relationship_selection.json`, and forecasting reads the JSON files in `config/`.

## Outputs

| Stage | Directory | Main files |
|---|---|---|
| 1 | `data/signals/company_level/` | quarterly and monthly company signals, signal schema |
| 2 | `data/signals/within_subsector/` | `quarterly_signals.csv`, `monthly_signals.csv`, `quarterly_constituents.csv` (per company × date × signal: status, period, availability, age), `signal_registry.csv`, `coverage_summary.csv`, `dominance_summary.csv`, `validation_issues.csv`, `aggregation_validation_summary.md` |
| 3 | `data/signals/cross_subsector/` | `cross_subsector_signals.csv`, `cross_subsector_panel.csv`, `subsector_inputs.csv`, `signal_dependencies.csv`, coverage, `validation_issues.csv` |
| 4 | `config/signal_selection.json`, `data/signals/standardized/`, `data/signals/subsector_level/`, `data/signals/final/` | decisions + dependencies; company z-scores; standardized subsector aggregates and diagnostics; equal- and market-cap-weighted monthly research panels (see [standardization.md](standardization.md), [aggregation-methodology.md](aggregation-methodology.md)) |
| EA | `project-notes/exploratory_analysis.md/figures/cross_subsector/` | one figure per relationship, `plot_manifest.csv` |

## Section 2 implementation choices

Configurable values are in `src/signal_engineering/within_subsector/config.py`. Each documented
interpretation has an ID (WS-A01..WS-A09) and is listed in `aggregation_validation_summary.md`.

- Monetary aggregates are sums; growth is Σ X_t / Σ X_t−k − 1 over a matched set (each company valid in
  both periods, never zero-filled). Ratios are Σ numerator / Σ denominator. DIO = Σ average inventory /
  Σ (COGS / days), using only periods of 80-100 days.
- Acceleration is the change in aggregate growth on one common constituent set, using native fiscal lags
  (WS-A01).
- Coverage requires at least 2 valid companies and at least 2/3 of eligible constituents. A company is
  eligible once it has entered the observable universe and the metric is structurally available, e.g.
  semiannual CAPEX filers are excluded from quarterly CAPEX (WS-A03). Snapshots more than 135 days old are
  excluded (WS-A05). Dominance above 0.5 is flagged (WS-A06).
- Monthly signals are equal-weighted means per company signal. P/E uses the median of positive values;
  sales yield is Σ TTM revenue / Σ market cap.
- Combined manufacturing CAPEX is one matched sum over foundry, memory and packaging companies; each member
  subsector must meet its own coverage rule, and every company appears once.
- Standardization (Section 4.1) happens only in stage 3: preceding 12 calendar quarters, at least 8 valid
  non-repeated observations, sample standard deviation (WS-A08 / CS-U01).

The stage 3 open interpretations are in `UNRESOLVED` in `src/signal_engineering/cross_subsector/config.py`.
CS-U02, U03, U04 and U07 are now resolved by Section 2.
