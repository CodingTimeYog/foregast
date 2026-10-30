# Direction-model experiment protocol (pre-registered)

Written and committed 2026-10-30, **before any experiment below was run**.
Nothing in this file may change after the dev results are seen. Any
deviation gets reported as a deviation, not edited in.

## Goal

Find out whether any direction model beats the naive persistence baseline
on 1/2/3-month urea price direction. Earlier evaluation found it doesn't:
walk-forward from 2015-01 had the XGBoost model at 52–55% with every paired
CI vs the baselines including zero (`docs/walkforward_report.json`).

## Data windows

All evaluation is expanding-window walk-forward with one refit per origin
month. Each fold trains only on rows whose **target month** (origin + h) is
strictly before the origin, the same per-horizon purge as the single cutoff.

| window | origins | used for |
|---|---|---|
| Development | from 2015-01, with **target month ≤ 2021-12** | candidate comparison and selection (C2) |
| Final test | 2022-01 → latest origin with target month < 2026-01 (pre-shock) | evaluated **once**, selected model only (C3) |

The development window is purged per horizon so that no dev score uses a
2022+ outcome. Dev origins therefore end at 2021-11 (t1), 2021-10 (t2) and
2021-09 (t3). Origins between that point and 2021-12 belong to neither
window. This is the only refinement of "dev = origins 2015-01 → 2021-12":
without it, origins 2021-10..12 at t3 would score 2022 outcomes.

The dev run enforces this in code: it drops every row whose target month is
2022-01 or later **before** any fitting or scoring, and asserts that no dev
origin's target month lands in 2022+.

## Candidates

Selection runs **separately for each horizon** (t1, t2, t3). t3 is the headline.

| id | model | features | outputs a probability? | eligible for Brier selection? |
|---|---|---|---|---|
| E0 | current XGBoost **regressor**, direction = sign(ŷ − urea_t) | all 43 `FEATURE_COLS` | no | **no** (accuracy only, reference) |
| E1 | current XGBoost **classifier** (`XGB_CLF_PARAMS`) | all 43 `FEATURE_COLS` | yes | yes |
| E2 | L2 logistic regression, standardized | small set (below) | yes | yes |
| E3 | shallow, strongly regularized XGBoost classifier | small set (below) | yes | yes |
| E4 | E2 with abstention when \|p − 0.5\| < 0.10 | small set | yes | **no** (separate decision-support result) |

Baselines, scored on the same points: persistence `sign(urea_t − urea_{t−h})`,
where a zero past change is a miss; majority, recomputed per fold from that
fold's training rows; coin flip 50% (theoretical).

### Small feature set (E2, E3, E4)

Chosen from the existing `FEATURE_COLS` for economic reasons, before any
E2–E4 result exists. Every column is already covered by the feature leakage
sweep in `tests/features/test_engineer_leakage.py`.

| feature | rationale |
|---|---|
| `urea_mom_1m` | Short-run price momentum: commodity price moves are autocorrelated month to month. |
| `urea_mom_3m` | Medium-run momentum over the forecast-horizon scale. Its sign *is* the t3 persistence call, so the model can learn to follow or override persistence. |
| `urea_zscore_12m` | Mean reversion: urea far above or below its 12-month average tends to revert as supply responds. Uses only past and present data. |
| `ng_mom_3m` | Gas cost push: natural gas is the feedstock and the bulk of ammonia's variable production cost (commonly cited at 70–90%), so a recent rise in gas raises producer cost floors. |
| `ng_mom_6m` | The lead-lag thesis: Henry Hub leads urea by ~4–6 months, so the 6-month gas change sets the cost pressure arriving in the next 1–3 months. |
| `storage_zscore` | Gas supply tightness: low storage relative to history (expanding window) signals upward gas-price pressure ahead, feeding urea costs. |
| `season_q1`, `season_q2`, `season_q3`, `season_q4` | Seasonal demand: Northern Hemisphere spring application and pre-season fill move urea demand within the year. |

Ten columns total. Gas features enter as **changes**, not levels, because
direction depends on cost changes and price levels are non-stationary.

### Fixed hyperparameters (no tuning on dev outcomes)

Nothing is tuned. All values are fixed here:

- **E0:** `XGB_PARAMS` (unchanged production regressor, `n_jobs=1`).
- **E1:** `XGB_CLF_PARAMS` (unchanged production classifier, `n_jobs=1`).
- **E2:** `StandardScaler` then `LogisticRegression(penalty="l2", C=1.0,
  solver="lbfgs", max_iter=1000)`. The scaler is fit on **that fold's
  training rows only**, inside a sklearn `Pipeline`, and the origin row is
  transformed with the fold's training mean and std.
- **E3:** `XGBClassifier(max_depth=2, min_child_weight=20, n_estimators=200,
  learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0,
  objective="binary:logistic", random_state=42, n_jobs=1)`.
- **E4:** E2's probabilities, abstain when |p − 0.5| < 0.10.

All models use the same linear recency sample weights (1.0 → 1.5 over the
fold's training rows) as the production models. Classifier training labels
are the existing `dir_t{h}` (urea[t+h] > urea[t]; ties count as 0), the same
labels E1 already uses.

## Scoring

- **Points scored:** dev origins whose actual change is non-zero. This is
  the existing `_directional_accuracy` tie rule, used for every method.
- **Directional accuracy:** predicted direction = +1 if p_up > 0.5 else −1
  for the classifiers; sign(ŷ − urea_t) for E0.
- **Brier score:** mean of (p_up − 1[actual up])² over the scored points,
  for E1, E2 and E3. Lower is better. A constant p = 0.5 scores 0.25.
- **CIs:** non-circular moving-block bootstrap with `block_len = h` (in
  months), 2000 resamples, seed 42. The 95% percentile interval is computed
  for each method's accuracy and for the **paired** difference in
  directional accuracy (candidate minus baseline), using one shared set of
  block indices.
- **E4:** accuracy on non-abstained points, the abstention rate, and a 95%
  CI from the same resampled blocks, with accuracy computed over the
  non-abstained points in each resample.

## Selection rule (per horizon)

1. Eligible: E1, E2, E3.
2. A candidate **clears the bar** if the lower bound of its paired 95% CI for
   (candidate accuracy − persistence accuracy) on dev is **> 0**.
3. Selected = the candidate that clears the bar with the **lowest mean dev
   Brier score**.
4. If none clears the bar, the selected model is **persistence**, and that is
   the reported result.

## Final test (C3)

Run once, after the dev table is reviewed and the selection is approved. For
each horizon, only the selected model is evaluated on the final-test
origins: the same walk-forward refits, which now include dev-period rows in
training, scored with the same baselines and bootstrap. No changes to
features, hyperparameters or code are allowed after the final test is seen.

## Prior exposure (disclosed)

This is not a clean-room experiment. These facts were known before the protocol was written:

- E0, E1, persistence and majority have **already been scored on the final-test
  window**: by the single 2022-01 cutoff, and by the 2015-01+ walk-forward
  in `docs/walkforward_report.json`, which spans both dev and final-test
  origins. Their final-test numbers are not fresh. If persistence, E0 or E1
  is selected, the "final test" re-reports a known number.
- The aggregate 2015+ walk-forward accuracy of E0/E1 (~52%) was known when
  the small feature set was chosen.
- It was also known that persistence at t3 equals sign(`urea_mom_3m`)
  (tested in `tests/models/test_baselines.py`).
- No E2, E3 or E4 result on any window existed when this protocol was committed.
