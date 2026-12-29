# Evaluation

The full results, methods and caveats behind the [README](../README.md). Paths are relative to the repo root.

**Contents:** [Price level](#price-level-worse-than-assuming-no-change) · [Direction](#direction-no-reliable-edge-over-the-naive-baselines) · [Other notes](#other-notes) · [Live forecast log](#live-forecast-log) · [Methodology](#evaluation-methodology) · [Limitations](#limitations) · [Reproduction notes](#reproduction-notes)

**Data snapshot:** every number in Results and Limitations was computed on the snapshot with **urea through 2026-05**: the World Bank Pink Sheet file committed before the 2026-10-30 data refresh, with EIA gas data as of 2026-09-22. They use the pinned environment (xgboost 3.2.0, single-threaded training). The 2026-10-30 refresh adds urea through 2026-09 and rounds historical Pink Sheet values to one decimal. These evaluations have not been re-run on it, so treat the figures below as of that earlier snapshot.

**Reproducing them:** the results were computed at commit `206fca7`, which holds the matching Pink Sheet file. I reproduced these on 2026-12-29 using a locally saved copy of the gas data, which isn't in the repo. That covers the walk-forward, 2015–2021 and band-coverage results, and every value matched. The 2022–2025 final test was not re-run, because its protocol allows it once. To run them yourself you need that commit, the listed package versions and your own gas data from a free EIA API key; EIA revises past values, so your numbers may differ slightly. Steps, tolerance and file hashes: [Reproduction notes](#reproduction-notes).

**Reading the tables:** a direction forecast counts as correct when the sign of its predicted 1/2/3-month price change matches the actual sign. Months with exactly zero change are not scored. Brackets are 95% moving-block bootstrap CIs (see [Evaluation methodology](#evaluation-methodology)).

## Price level: worse than assuming no change

The XGBoost price model had higher error than a forecast that says the price will not change. Both are scored on the same walk-forward forecasts from 2015-01, in $/mt:

| horizon | model RMSE | no-change RMSE | model MAE | no-change MAE | n |
|---|---|---|---|---|---|
| 30-day | $73.0 | $49.1 | $41.0 | $28.8 | 131 |
| 60-day | $109.8 | $76.1 | $66.8 | $45.6 | 130 |
| 90-day | $132.0 | $92.2 | $82.0 | $54.0 | 129 |

These exclude the 2026 shock months. Including them, RMSE is $75.4 / $116.1 / $138.3 for the model and $53.6 / $86.5 / $105.7 for no change, so the conclusion is the same. I added this comparison on 2026-12-29, after the model results were known, and computed no CI for the difference. Source: `docs/no_change_baseline.json`, from `scripts/check_no_change_baseline.py`.

### What a chronological split changed

**An early version looked better because its test was easier.** It used a random train/test split, which lets a time-series model train on months after the ones it is tested on. Under a chronological split, holdout RMSE rose about 1.7×:

| horizon | random split | chronological, without 2026 shock months | ratio | ratio with shock months |
|---|---|---|---|---|
| 30-day | $41.5 | $71.7 | 1.73× | 1.90× |
| 60-day | $63.8 | $114.2 | 1.79× | 1.95× |
| 90-day | $82.0 | $135.0 | 1.65× | 1.64× |

Not all of that is leakage. The two test sets cover different periods. As a check, a forecast that assumes no price change also did worse on the chronological test months, by 1.18× / 1.12× / 0.95×, so the period explains a little of the gap at 30 and 60 days and none at 90. The chronological figures also leave out the 2026 shock months, while the random split never excluded them: by chance its test set had none at 30 and 60 days and one of 50 at 90 days. So the 90-day comparison differs in that way too. Source: `docs/split_fix_rmse.json`.

## Direction: no reliable edge over the naive baselines

**Walk-forward from 2015-01 (headline).** The model is refit every month and forecasts the next 1–3 months, about 130 forecasts per horizon. A paired difference is model accuracy minus baseline accuracy on the same forecasts.

| horizon | model | persistence | majority | model − persistence | model − majority | n (≈ independent) |
|---|---|---|---|---|---|---|
| 30-day | 54.5% [45.5, 63.4] | 53.7% [44.7, 62.6] | 50.4% [41.5, 59.3] | +0.8 [−12.2, +13.8] | +4.1 [−8.1, +16.3] | 123 (123) |
| 60-day | 52.0% [43.3, 61.4] | 43.3% [34.6, 52.0] | 48.0% [39.4, 58.3] | +8.7 [−4.7, +23.6] | +3.9 [−8.7, +16.5] | 127 (64) |
| 90-day | 52.3% [43.0, 63.3] | 50.8% [41.4, 60.2] | 47.7% [37.5, 60.2] | +1.6 [−13.3, +17.2] | +4.7 [−10.2, +18.8] | 128 (43) |

Every paired CI includes zero. A coin flip scores 50%. The table shows the price model's direction. The separate direction classifier scored 58.5% / 55.1% / 57.8% on the same forecasts; no CIs were saved for it, so that is not evidence of an edge. Full report: `docs/walkforward_report.json`, from `scripts/evaluate_walkforward.py`.

**Model search under a fixed protocol.** I committed the [evaluation protocol](experiment_protocol.md) before the final test. Four direction models were compared on 2015–2021 forecasts: the production XGBoost regressor and classifier, an L2 logistic regression, and a shallow XGBoost classifier, the last two on a 10-feature subset chosen for economic reasons. The protocol's rule picked persistence at 30 and 90 days and the logistic regression at 60 days. Each pick was then evaluated once on the 2022–2025 final test:

| horizon | selected | accuracy | selected − persistence | selected − majority | n (≈ independent) |
|---|---|---|---|---|---|
| 30-day | persistence | 52.2% [37.0, 67.4] | — | +13.0 [−8.7, +34.8] | 46 (46) |
| 60-day | logistic regression | 56.5% [41.3, 73.9] | +8.7 [−13.0, +32.6] | +10.9 [−6.5, +30.4] | 46 (23) |
| 90-day | persistence | 62.2% [46.7, 77.8] | — | +15.6 [−11.1, +40.0] | 45 (15) |

- **60-day:** the logistic regression did beat persistence on 2015–2021: 59.5% vs 41.8%, +17.7 [+3.8, +32.9], which is why it was selected. But persistence was unusually weak there, and the model did not clearly beat majority (+8.9 [−3.8, +22.8]). It was also 1 of 9 such tests (3 models × 3 horizons). At 95% the expected number of false positives across 9 tests is about 0.45, a roughly 37% chance of at least one if the tests were independent, so a single pass is weak evidence. On the final test the result was inconclusive: its CIs against both baselines include zero. Its Brier score is 0.242; a constant 50% forecast scores 0.250.
- **30- and 90-day:** these rows re-report persistence on a window where it had already been scored (single-cutoff and walk-forward evaluations), so they are not fresh results. The protocol discloses this.

2015–2021 and final results: `docs/direction_experiment_dev.json`, `docs/direction_experiment_final.json`.

**Second search.** A [second protocol](experiment_protocol_v2.md) tried five new features (European gas, corn, wheat and DAP signals) and three other price bands on 2015–2021. None was adopted (`docs/experiment_v2_dev.json`).

**Withdrawn figure.** Earlier versions of the README reported a higher 90-day accuracy from one fixed train/test cutoff. I withdrew it because it could not be reproduced: it changed with the XGBoost build and the training thread count. The walk-forward result above is the one to use.

## Other notes

**On the 2026 supply shock:** in early 2026 a fertilizer supply shock (Strait of Hormuz disruption) pushed urea to multi-year highs. Forecasts whose target month falls in 2026 are scored separately, as an out-of-distribution window (n=3–5 months, too small to conclude anything), and are excluded from the headline numbers. Error widens sharply there. Forecast confidence should be discounted during such breaks.

**Eval vs deploy:** the metrics above come from models fit only on data before each forecast. The deployed model is then refit on the full history (same features, same recency weighting), so live forecasts use the most recent data.

**Tests for look-ahead leakage:**
- **Features:** look-ahead tests were added that perturb input data and check that no feature at an earlier row changes. A separate leak was fixed in the same change: `storage_zscore` was normalized with full-panel statistics.
- **Baselines and walk-forward folds:** they get the same treatment.
- **Experiment models:** they get the same treatment, and the logistic regression's scaler is checked to be fit on each fold's training rows only.

A seed-sensitivity sweep is in `scripts/run_experiments.py`.

## Live forecast log

The backtests above can be argued with; a forecast written down before the outcome is known can't. `scripts/log_forecast.py` appends a month's forecasts to [`data/forecast_log.csv`](../data/forecast_log.csv), one row per horizon. **It has one entry so far** (the 2026-09 forecast), with no outcomes scored yet. Each row holds:
- the **served** range (P10/P50/P90) and historical rise rate;
- the **model's** point forecast, Monte Carlo band and classifier P(up);
- the UTC time it was logged;
- `data_snapshot`: the latest month with an observed urea price.

A month can be logged only once.

Every row is also tagged with `target_month_status`:

- **`future`:** the target month hadn't started when the row was logged. Only these rows count as the prospective record.
- **`in_progress`:** the target month had already started at logging time (the Pink Sheet publishes a month's average after it ends, so the 1-month forecast is usually logged partway through its target month). These rows are scored and reported **separately**, never mixed into the prospective numbers.

The logger refuses to write a row whose target month has already ended. `python scripts/log_forecast.py --score` fills in outcomes as prices arrive and reports the two groups separately.

## Evaluation methodology

- **Chronological splits only, purged by horizon.** A row is used for training only if its target month falls strictly before the forecast origin, so no training label overlaps the period being forecast. There are no shuffled splits. An early version used one; see [What a chronological split changed](#what-a-chronological-split-changed) for how much that changed.
- **Walk-forward.** Expanding window, refit every month from 2015-01. This is an offline job (`scripts/evaluate_walkforward.py`, ~5 min). The serving refresh runs only the fast single-cutoff evaluation.
- **Baselines**, scored on the same forecasts with the same tie rule:
  - **coin flip:** 50%;
  - **majority:** always predict the direction most common in that fold's training data;
  - **persistence:** predict that the past h-month change continues; a zero past change counts as a miss.
- **Block bootstrap.** Monthly forecasts of a 3-month change overlap: consecutive 90-day windows share 2 of their 3 months. Their outcomes are therefore correlated, and the raw count overstates the evidence, roughly n/h independent windows. CIs therefore use a moving-block bootstrap with block length equal to the horizon (2000 resamples, seed 42). Paired differences resample the same blocks for model and baseline.
- **Protocol.** I committed [`docs/experiment_protocol.md`](experiment_protocol.md) before the final test, on the same day. It fixes the dev and final-test windows, the candidates and their exact features and hyperparameters, and the selection rule. It also discloses what was already known.
- **Reproducibility.** `xgboost==3.2.0` is pinned and training is single-threaded. XGBoost's multithreaded float summation makes the fitted trees depend on the thread count, so a fixed seed alone is not enough. A test fails if this regresses.

## Limitations

- **Direction is not reliably predictable from these features.** The one result whose CI excluded zero, the 60-day logistic regression against persistence on 2015–2021, was not confirmed on the final test. Walk-forward accuracy is 52–55% for the price model and 55–59% for the classifier.
- **Uncertainty bands: the model's band loses to a no-model band, so the app serves the no-model band.**
  - **Dev-window comparison:** on 2015–2021 walk-forward forecasts (`docs/walkforward_bands_dev.json`), the band built around the model forecast covered 87–95% of outcomes against a nominal 80%, at 2–4× the width of the naive band. The naive band (today's price × historical P10/P90 of h-month changes) covered 80–85%. On interval score (α = 0.2, lower is better) the model band was worse at every horizon: model − naive +177 / +190 / +157 $/mt at 30 / 60 / 90 days, with every paired CI excluding zero.
  - **What is served:** the app therefore serves the naive band (`BAND_METHOD = "naive"` in `backend/src/models/bands.py`). The served P50, P10/P90 and probability of rising describe historical price behaviour, not the model's view. The model's point forecast is kept in `model_metadata` as `model_point_t1..t3`, for reference.
  - **No buy/wait call:** the app shows the range and the historical rise rate (about 52–54%) instead. With no direction skill, a BUY / WAIT call built on either the naive or the model band would have presented a base rate, or noise, as advice.
  - **Model band, if re-enabled:** its residuals come from walk-forward CV on the training pool. They average +$46–58/mt, and that mean is added to the point forecast, shifting the band upward. Over the 2022–25 holdout it covered 85.1% [72.3, 92.6] (30-day, n=47), 78.3% [64.4, 87.7] (60-day, n=46) and 80.0% [66.2, 89.1] (90-day, n=45) of outcomes. These are Wilson CIs, in `docs/mc_coverage_report.json`; good coverage alone doesn't make it the better band.
  - **The naive band failed on the 2026 crash.** The naive band was validated on 2015–2021, a period with no price spike comparable to 2026. Urea peaked at $857/mt in April 2026 and was still $770 in May. It then fell to $453 / $400 / $390 in June, July and August. The naive band forecast from May ($683–883 / $655–956 / $626–1,021) missed all three months. The previous model band ($572–763 / $321–611 / $240–597) caught July and August and missed June. This is one episode and three overlapping windows, which is not enough to reverse the dev-window result, so the naive band stays served. That previous band is also not the model band that lost on 2015–2021: it estimated its error from the holdout, and it was generated in September 2026 from data through May, after these outcomes. Details: `docs/crash_2026_bands.json`. The [live forecast log](#live-forecast-log) scores both bands prospectively, so this comparison will build up month by month.
- **The abstention result is exploratory.** It was reported under the protocol but was not eligible for selection. Over 2015–2021, the logistic model acting only when its probability was at least 10 points from 50% scored 57–61% on the forecasts it acted on, while abstaining on 30–49% of them, with CIs of about ±13–18 points. It was not evaluated on the final test.
- **Small samples.** At 90 days there are about 15 (final test) to 43 (walk-forward) independent windows, so even a real edge of several points would be hard to detect.
- **The 2026 supply shock is excluded from the headline numbers** (see above).
- **The urea price series changes definition.** The Pink Sheet switches from Black Sea to Middle East prices in March 2022, inside the final-test window. Every score that includes 2022 or later mixes the two series: the final test, the walk-forward results and the chronological split. The 2015–2021 results are not affected.

## Reproduction notes

On 2026-12-29: a re-run of saved evaluations to check that they come out the same. It is not a new test, and no saved result or README number was changed.

### What was reproduced

At commit `206fca7`, with its own Pink Sheet file:

| Saved report | Script | Result |
|---|---|---|
| `walkforward_report.json` | `evaluate_walkforward.py` | identical |
| `walkforward_bands_dev.json` | `evaluate_walkforward.py --bands` | identical |
| `direction_experiment_dev.json` | `run_direction_experiment.py --stage dev` | identical |
| `experiment_v2_dev.json` | `run_experiment_v2.py` | identical |
| `mc_coverage_report.json` | `check_mc_coverage.py` | identical |

"Identical" means every field except the runtime.

**Not re-run:** the final test (`direction_experiment_final.json`). Its protocol allows it to run once.

**Checked separately:** the RMSE change from the split fix. See `split_fix_rmse.json`.

### Tolerance

- Counts, selected models and accuracies: identical.
- Confidence-interval ends: within 0.0005.
- RMSE, MAE, band widths, interval scores, residuals and Brier scores: within 0.1%.

This was written after the runs started, but before any output existed. It ended up not mattering, because nothing differed.

### Data

- **Urea and DAP:** `data/raw/CMO-Historical-Data-Monthly-2026.xlsx` as committed at `206fca7`, urea through 2026-05. SHA-256 `78a3373386d63020b6b45cb3df1c1c97bfb9347fda92ecd1e116cbffc8799ba9`. Later commits hold a newer version of this file.
- **Gas and storage:** a feature store saved on my machine on 2026-10-30. **It is not in the repo.** It is also not the September 2026 pull the original results used, which was not kept. SHA-256 `962ba1111d9fa2ee8a408a43897c7bafec4311a5119906a5e78d681747e6a1aa`.

The urea and DAP columns came from the first file and the gas and storage columns from the second. `build_features()` at `206fca7` then rebuilt the features. 327 complete rows, 1998-12 to 2026-02.

### Environment

Python 3.13.12, xgboost 3.2.0 (single-threaded), scikit-learn 1.9.0, pandas 3.0.3, numpy 2.4.6, scipy 1.17.1, pyarrow 24.0.0, on Windows.

### Running it yourself

You need commit `206fca7`, the versions above, and your own gas data from a free [EIA API key](https://www.eia.gov/opendata/):

1. Check out `206fca7`. It already holds the right Pink Sheet file.
2. Set `EIA_API_KEY` and follow the README's Quick start. Training writes `data/processed/feature_store.parquet`.
3. Run each script above with `--out some_other_file.json`, so the saved report isn't overwritten.

**Your numbers may differ slightly**, because EIA revises past values and your pull will be newer than mine. The older gas files in the repo are not a substitute: the bundled storage file ends in 2025-12 and differs from my copy in 192 of the 325 months they share. I have not tested these steps from a fresh clone.
