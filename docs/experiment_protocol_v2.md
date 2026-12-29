# Experiment protocol v2: new features and band candidates (pre-registered)

Written and committed 2026-10-30, **before any v2 experiment was run or any
v2 code was written**. Nothing in this file may change after v2 results are
seen. Any deviation gets reported as a deviation, not edited in.

v1: [`experiment_protocol.md`](experiment_protocol.md). Same conventions
unless stated otherwise.

## Windows

| window | origins | role |
|---|---|---|
| Development | from 2015-01, with **target month ≤ 2021-12** (purged per horizon, as in v1) | **all selection** |
| 2022+ | 2022-01 → latest origin with target month < 2026-01 | **labeled second look**, not a clean final test |

**The 2022+ window is not fresh.** Protocol v1 already evaluated the
production models, persistence, majority and the v1 logistic model on it.
Any 2022+ v2 number is reported as a second look on an already-used window
and labeled that way. Selection never uses it. It is run only after the dev
tables are reviewed.

All evaluation is expanding-window walk-forward, with one refit per origin
month. Each fold trains only on rows whose target month is strictly before
the origin, with the same linear recency weights as production. CIs use a
non-circular moving-block bootstrap: block length = horizon in months, 2000
resamples, seed 42, one shared index set per horizon, so paired differences
are paired.

## Part A — prediction bands

All bands are nominal 80% central intervals (P10–P90), built per origin from
that fold's training rows only. "Point forecast" means the production XGBoost
regressor (`XGB_PARAMS`, all `FEATURE_COLS`) fit on the fold. "CV residuals"
means `walk_forward_cv_residuals()` over the fold's training rows:
TimeSeriesSplit(5, gap=1), out-of-sample within the fold.

| id | band | definition |
|---|---|---|
| B0 | naive (reference; the currently served method) | `urea_t × exp(q10)`, `urea_t × exp(q90)`, where q are the empirical quantiles of the fold's h-month log changes `log(urea[r+h]/urea[r])` (`naive_band()`) |
| B1 | model band, no mean shift | `run_monte_carlo()` with residual mean **0** and the fold's CV-residual std (10,000 draws, seed 42); P10/P90 |
| B2 | naive width re-centred on the model | `pred × exp(q10 − q50)`, `pred × exp(q90 − q50)`: B0's log-shape, centred on the point forecast instead of `urea_t × exp(q50)`. Tests whether the model's centre adds anything. |
| B3 | B1 with split-conformal width | `pred ± ĉ`, where ĉ is the ⌈0.8·(n+1)⌉-th smallest \|CV residual\| in the fold (n = number of CV residuals), i.e. scaled so the fold's own out-of-sample residuals are covered at 80%. No mean shift. |

**Metric:** interval score with α = 0.2 (lower is better), plus coverage and
mean width for context. Each candidate gets a paired block-bootstrap CI for
(candidate − B0) mean interval score.

**Selection (bands):** a candidate replaces B0 only if its paired
interval-score CI vs B0 lies **entirely below zero at both the 60-day (t2)
and the 90-day (t3) horizons**. If several qualify, the one with the lowest
average of its t2 and t3 mean interval scores wins. If none qualifies, B0
stays. t1 is reported but not used for selection.

**Tests:** 3 candidates × 2 horizons = 6 paired comparisons. Requiring a pass
at both horizons makes a false replacement less likely than a single test
would be. At 95%, the chance of any candidate passing both by luck is at
most about 3 × 5% = 15%, and much less if the two horizons' errors are not
strongly correlated.

## Part B — direction with new features

### What the existing data contains

Checked in the Pink Sheet file we already ingest from
(`data/raw/CMO-Historical-Data-Monthly-2026.xlsx`, sheet "Monthly Prices").
No new or paid sources.

| asked for | available? | series used | notes |
|---|---|---|---|
| European natural gas | **yes** | `Natural gas, Europe` ($/mmbtu), 1960 → 2026-05 | Definition changes: Netherlands TTF from 2015-04; 2010-04 → 2015-03 average import border price + spot component incl. UK; 2000-06 → 2010-03 excluding UK. Expect breaks at those dates. |
| Corn | **yes** | `Maize` (US no. 2 yellow, f.o.b. Gulf, $/mt), 1960 → 2026-05 | — |
| Wheat | **yes** | `Wheat, US HRW` ($/mt), 1960 → 2026-05 | HRW chosen over SRW for the longer history (SRW starts 1979). |
| DAP | **yes, already ingested** | `DAP` (f.o.b. US Gulf, $/mt) | Already in the feature store; `dap`, `dap_lag1`, `dap_urea_ratio` are already in `FEATURE_COLS`, so the XGBoost classifier already sees DAP levels. |

Today only urea and DAP go through the Postgres/dbt mart. For this
experiment, the three new series are read directly from the same Pink Sheet
file and joined on month. If a new-feature model is selected, wiring those
series into the ingest and the dbt mart is a required follow-up before it
could be served.

**Timing:** these are monthly averages from the same table as urea,
published together, so a value for month t is available exactly when
urea[t] is. Values are the file's current vintage, not real-time
first-release data. The same caveat already applies to urea.

### New features

Each is computed at row t from data at or before t only.

| feature | definition | rationale |
|---|---|---|
| `eu_ng_mom_3m` | 3-month % change of European gas | European producers are often the marginal, highest-cost urea suppliers, so rising European gas pushes up the global price floor. |
| `eu_us_ng_spread` | log(European gas / US gas), both Pink Sheet | The European–US gas cost gap measures how far the marginal producer's cost sits above the US cost base the existing features describe. |
| `corn_mom_3m` | 3-month % change of maize | Higher corn prices encourage more corn acreage, the most nitrogen-intensive major crop, which raises expected urea demand. |
| `wheat_mom_3m` | 3-month % change of US HRW wheat | Wheat is the other large nitrogen user. Rising prices encourage planting and fertilizer purchases. |
| `dap_mom_3m` | 3-month % change of DAP | Shared application season and the ammonia input (DAP contains ammonia) make phosphate and nitrogen prices co-move. Momentum is new; DAP levels are already in `FEATURE_COLS`. |

These five are added **as one block**. They were chosen for the reasons in
the table, before any v2 result exists.

### Candidates

| id | model | features | Brier-eligible |
|---|---|---|---|
| E1 | XGBoost classifier, `XGB_CLF_PARAMS` (v1 E1, unchanged) | `FEATURE_COLS` | yes |
| E1N | same | `FEATURE_COLS` + the 5 new features | yes |
| E2 | L2 logistic regression, C = 1.0, StandardScaler fit per fold (v1 E2, unchanged) | v1 small set (10 columns) | yes |
| E2N | same | v1 small set + the 5 new features | yes |

Hyperparameters are fixed and identical to v1. Training labels are v1's
`dir_t{h}` (ties count as 0), so E1 and E2 reproduce their v1 dev numbers
exactly. That doubles as a check that nothing else changed.

Baselines on the same points: persistence (a zero past change is a miss),
majority (recomputed per fold), coin flip.

### Metrics and selection (direction)

Directional accuracy and Brier score on dev, with the same tie rule and
scoring code as v1 (`score_horizon()` from `scripts/run_direction_experiment.py`).

**Selection, per horizon (same as v1):** among E1, E1N, E2 and E2N, a
candidate clears the bar if its paired 95% CI for (candidate − persistence)
directional accuracy on dev has a lower bound > 0. The selected model is the
one with the lowest dev Brier among those that clear it. If none clears,
it's persistence.

**Tests:** 4 candidates × 3 horizons = **12** candidate-vs-persistence
comparisons. At 95% that means **0.6 expected false positives**, about a
**46%** chance of at least one if the tests were independent (they are
positively correlated, so the real figure is lower but not small). A single
pass must be read with that in mind.

## Leakage requirements

Every new feature goes into an every-row perturbation sweep: perturb each new
input series at each row s and assert that no feature value at a row before
s changes. The new band constructions (B1–B3) get the same every-row sweep on
their outputs, plus a check that the conformal width ĉ uses only the fold's
CV residuals.

## Prior exposure (disclosed)

- **v1 dev results are known** for E1 and E2: at t2 E2 cleared the bar (+17.7
  pt [+3.8, +32.9]); nothing else did. The new features were chosen knowing
  that.
- **The dev-window band comparison B0 vs the old model band is known**
  (`docs/walkforward_bands_dev.json`). The old model band lost at every
  horizon, and B1–B3 were designed in response to it. B1 removes the mean
  shift, the suspected cause.
- **The urea series changes definition inside the 2022+ window**: f.o.b.
  Middle East from 2022-03, previously f.o.b. Black Sea (Pink Sheet notes).
  This affects every 2022+ number, v1 and v2.

## Addendum, 2026-10-30 (written after the dev results): 2022+ second look not run

This section reports a deviation. Nothing above it was edited.

The protocol allowed a labeled second look at 2022+ after the dev review.
**It was not run**, for two reasons:

1. **It would add nothing new.** The dev stage selected B0 for the bands and
   persistence / E2 / persistence for direction at t1 / t2 / t3
   (`docs/experiment_v2_dev.json`). Those are exactly the models v1 selected
   and already reported on 2022+: persistence at t1/t3 and E2 at t2 in
   `docs/direction_experiment_final.json`, and the naive band's coverage in
   the README. A v2 second look would re-score the same models on the same
   window.
2. **The target series changes inside that window.** The Pink Sheet urea
   price switches from f.o.b. Black Sea to f.o.b. Middle East in 2022-03, so
   a 2022+ score mixes two different price series. That is a confound no v2
   choice can fix.

No v2 model, feature or band is therefore evaluated on 2022+.
