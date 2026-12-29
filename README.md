# foreGASt — Fertilizer Price Forecasting

[![CI](https://github.com/CodingTimeYog/foregast/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/CodingTimeYog/foregast/actions/workflows/ci.yml)

Forecasting urea (and DAP) fertilizer prices 1–3 months ahead from natural-gas market signals, served to farmers as a 3-month price range. Built end-to-end: a data pipeline landing in Postgres, a dbt-modeled analytics mart, an XGBoost + Monte Carlo forecasting layer, and a FastAPI inference service behind a Streamlit app.

> Hypothesis: natural gas is the dominant feedstock for nitrogen fertilizer, and Henry Hub price movements lead urea by roughly 4–6 months. foreGASt builds a probabilistic forecast on that idea and tests it against naive baselines. So far the direction forecasts show **no reliable edge** over those baselines (see [Results](#results)).

Started as a 4-person team project at HooHacks 2026 (1st Place, Finance track). This is my own copy, which I've continued solo since May 2026. The original repo is unchanged. The Monte Carlo and signal modules were written by a teammate.

---

## What it does

- Pulls natural-gas spot and storage data (EIA API, 1997–present) and monthly fertilizer prices (World Bank Pink Sheet).
- Models them into a clean monthly commodity panel with **dbt** on **Postgres**.
- Trains horizon-specific **XGBoost** regressors and direction classifiers (t+1 / t+2 / t+3 months).
- Serves an 80% price band (P10/P50/P90) and a probability of rising from a **naive historical baseline**: today's price × the empirical distribution of past 1/2/3-month changes. A 10,000-path Monte Carlo band around the model forecast is still available (`BAND_METHOD = "model"`), but it scored worse (see [Limitations](#limitations)).
- Shows a **range view** instead of a buy/wait call: the served P10–P90 range for each of the next 3 months, plus how often urea rose over that many months historically. That rise rate is labeled as a **historical base rate, not a prediction**. The old BUY / WAIT / NEUTRAL signal was removed from the app because no evaluated model showed a reliable direction edge.
- Serves the result through a typed **FastAPI** endpoint and a **Streamlit** dashboard.

## Architecture

```
EIA API ─┐
         ├─► raw (Postgres) ─► dbt staging (views) ─► mart_commodity_panel_monthly ─┐
World Bank ┘                                                                         │
                                                                                     ▼
                                                          feature engineering (engineer.py)
                                                                                     │
                                                                                     ▼
                                              XGBoost regressors + classifiers (t1/t2/t3)
                                                                                     │
                                                                                     ▼
                              served band (naive historical; Monte Carlo optional) → range view
                                                                                     │
                                                          run_pipeline.py writes cache.json
                                                                                     │
                                                          ┌──────────────────────────┴───────────┐
                                                          ▼                                       ▼
                                              FastAPI service (/forecast/urea)          Streamlit app
```

Data lineage is validated by a **parity gate** (`scripts/validate_mart_parity.py`) that checks the dbt mart against the legacy pipeline cell-for-cell — a manual check run before retraining, not yet wired into CI. Every data feed — staging, daily moving-average features, fertilizer prices, and the history payload — is sourced from the same Postgres/dbt data layer, with local-file fallbacks when the database is unavailable.

📊 **Browse the data lineage:** [foregast dbt docs](https://codingtimeyog.github.io/foregast/) — auto-published on every push to `main` by `.github/workflows/docs.yml`.

## Results

**Data snapshot:** every number in Results and Limitations was computed on the snapshot with **urea through 2026-05**: the World Bank Pink Sheet file committed before the 2026-10-30 data refresh, with EIA gas data as of 2026-09-22. They use the pinned environment (xgboost 3.2.0, single-threaded training). The 2026-10-30 refresh adds urea through 2026-09 and rounds historical Pink Sheet values to one decimal. These evaluations have not been re-run on it, so treat the figures below as of that earlier snapshot.

**Reproducing them:** the results were computed at commit `206fca7`, which holds the matching Pink Sheet file. I reproduced these on 2026-12-29 using a locally saved copy of the gas data, which isn't in the repo. That covers the walk-forward, 2015–2021 and band-coverage results, and every value matched. The 2022–2025 final test was not re-run, because its protocol allows it once. To run them yourself you need that commit, the listed package versions and your own gas data from a free EIA API key; EIA revises past values, so your numbers may differ slightly. Steps, tolerance and file hashes: [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

**Reading the tables:** a direction forecast counts as correct when the sign of its predicted 1/2/3-month price change matches the actual sign. Months with exactly zero change are not scored. Brackets are 95% moving-block bootstrap CIs (see [Evaluation methodology](#evaluation-methodology)).

### Direction: no reliable edge over the naive baselines

**Walk-forward from 2015-01 (headline).** The model is refit every month and forecasts the next 1–3 months, about 130 forecasts per horizon. A paired difference is model accuracy minus baseline accuracy on the same forecasts.

| horizon | model | persistence | majority | model − persistence | model − majority | n (≈ independent) |
|---|---|---|---|---|---|---|
| 30-day | 54.5% [45.5, 63.4] | 53.7% [44.7, 62.6] | 50.4% [41.5, 59.3] | +0.8 [−12.2, +13.8] | +4.1 [−8.1, +16.3] | 123 (123) |
| 60-day | 52.0% [43.3, 61.4] | 43.3% [34.6, 52.0] | 48.0% [39.4, 58.3] | +8.7 [−4.7, +23.6] | +3.9 [−8.7, +16.5] | 127 (64) |
| 90-day | 52.3% [43.0, 63.3] | 50.8% [41.4, 60.2] | 47.7% [37.5, 60.2] | +1.6 [−13.3, +17.2] | +4.7 [−10.2, +18.8] | 128 (43) |

Every paired CI includes zero. A coin flip scores 50%. The table shows the price model's direction. The separate direction classifier scored 58.5% / 55.1% / 57.8% on the same forecasts; no CIs were saved for it, so that is not evidence of an edge. Full report: `docs/walkforward_report.json`, from `scripts/evaluate_walkforward.py`.

**Model search under a fixed protocol.** I committed the [evaluation protocol](docs/experiment_protocol.md) before the final test. Four direction models were compared on 2015–2021 forecasts: the production XGBoost regressor and classifier, an L2 logistic regression, and a shallow XGBoost classifier, the last two on a 10-feature subset chosen for economic reasons. The protocol's rule picked persistence at 30 and 90 days and the logistic regression at 60 days. Each pick was then evaluated once on the 2022–2025 final test:

| horizon | selected | accuracy | selected − persistence | selected − majority | n (≈ independent) |
|---|---|---|---|---|---|
| 30-day | persistence | 52.2% [37.0, 67.4] | — | +13.0 [−8.7, +34.8] | 46 (46) |
| 60-day | logistic regression | 56.5% [41.3, 73.9] | +8.7 [−13.0, +32.6] | +10.9 [−6.5, +30.4] | 46 (23) |
| 90-day | persistence | 62.2% [46.7, 77.8] | — | +15.6 [−11.1, +40.0] | 45 (15) |

- **60-day:** the logistic regression did beat persistence on 2015–2021: 59.5% vs 41.8%, +17.7 [+3.8, +32.9], which is why it was selected. But persistence was unusually weak there, and the model did not clearly beat majority (+8.9 [−3.8, +22.8]). It was also 1 of 9 such tests (3 models × 3 horizons). At 95% the expected number of false positives across 9 tests is about 0.45, a roughly 37% chance of at least one if the tests were independent, so a single pass is weak evidence. On the final test the result was inconclusive: its CIs against both baselines include zero. Its Brier score is 0.242; a constant 50% forecast scores 0.250.
- **30- and 90-day:** these rows re-report persistence on a window where it had already been scored (single-cutoff and walk-forward evaluations), so they are not fresh results. The protocol discloses this.

2015–2021 and final results: `docs/direction_experiment_dev.json`, `docs/direction_experiment_final.json`.

**Second search.** A [second protocol](docs/experiment_protocol_v2.md) tried five new features (European gas, corn, wheat and DAP signals) and three other price bands on 2015–2021. None was adopted (`docs/experiment_v2_dev.json`).

**Withdrawn figure.** Earlier versions of this README reported a higher 90-day accuracy from one fixed train/test cutoff. I withdrew it because it could not be reproduced: it changed with the XGBoost build and the training thread count. The walk-forward result above is the one to use.

### Price level

Walk-forward RMSE from 2015, excluding the 2026 shock months: **$73.0 / $109.8 / $132.0** per mt at 30 / 60 / 90 days.

**An early version looked better because its test was easier.** It used a random train/test split, which lets a time-series model train on months after the ones it is tested on. Under a chronological split, holdout RMSE rose about 1.7×:

| horizon | random split | chronological, without 2026 shock months | ratio | ratio with shock months |
|---|---|---|---|---|
| 30-day | $41.5 | $71.7 | 1.73× | 1.90× |
| 60-day | $63.8 | $114.2 | 1.79× | 1.95× |
| 90-day | $82.0 | $135.0 | 1.65× | 1.64× |

Not all of that is leakage. The two test sets cover different periods. As a check, a forecast that assumes no price change also did worse on the chronological test months, by 1.18× / 1.12× / 0.95×, so the period explains a little of the gap at 30 and 60 days and none at 90. The chronological figures also leave out the 2026 shock months, while the random split never excluded them: by chance its test set had none at 30 and 60 days and one of 50 at 90 days. So the 90-day comparison differs in that way too. Source: `docs/split_fix_rmse.json`.

### Other notes

**On the 2026 supply shock:** in early 2026 a fertilizer supply shock (Strait of Hormuz disruption) pushed urea to multi-year highs. Forecasts whose target month falls in 2026 are scored separately, as an out-of-distribution window (n=3–5 months, too small to conclude anything), and are excluded from the headline numbers. Error widens sharply there. Forecast confidence should be discounted during such breaks.

**Eval vs deploy:** the metrics above come from models fit only on data before each forecast. The deployed model is then refit on the full history (same features, same recency weighting), so live forecasts use the most recent data.

**Tests for look-ahead leakage:**
- **Features:** look-ahead tests were added that perturb input data and check that no feature at an earlier row changes. A separate leak was fixed in the same change: `storage_zscore` was normalized with full-panel statistics.
- **Baselines and walk-forward folds:** they get the same treatment.
- **Experiment models:** they get the same treatment, and the logistic regression's scaler is checked to be fit on each fold's training rows only.

A seed-sensitivity sweep is in `scripts/run_experiments.py`.

## Live forecast log

The backtests above can be argued with; a forecast written down before the outcome is known can't. `scripts/log_forecast.py` appends a month's forecasts to [`data/forecast_log.csv`](data/forecast_log.csv), one row per horizon. **It has one entry so far** (the 2026-09 forecast), with no outcomes scored yet. Each row holds:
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

- **Chronological splits only, purged by horizon.** A row is used for training only if its target month falls strictly before the forecast origin, so no training label overlaps the period being forecast. There are no shuffled splits. An early version used one; see [Price level](#price-level) for how much that changed.
- **Walk-forward.** Expanding window, refit every month from 2015-01. This is an offline job (`scripts/evaluate_walkforward.py`, ~5 min). The serving refresh runs only the fast single-cutoff evaluation.
- **Baselines**, scored on the same forecasts with the same tie rule:
  - **coin flip:** 50%;
  - **majority:** always predict the direction most common in that fold's training data;
  - **persistence:** predict that the past h-month change continues; a zero past change counts as a miss.
- **Block bootstrap.** Monthly forecasts of a 3-month change overlap: consecutive 90-day windows share 2 of their 3 months. Their outcomes are therefore correlated, and the raw count overstates the evidence, roughly n/h independent windows. CIs therefore use a moving-block bootstrap with block length equal to the horizon (2000 resamples, seed 42). Paired differences resample the same blocks for model and baseline.
- **Protocol.** I committed [`docs/experiment_protocol.md`](docs/experiment_protocol.md) before the final test, on the same day. It fixes the dev and final-test windows, the candidates and their exact features and hyperparameters, and the selection rule. It also discloses what was already known.
- **Reproducibility.** `xgboost==3.2.0` is pinned and training is single-threaded. XGBoost's multithreaded float summation makes the fitted trees depend on the thread count, so a fixed seed alone is not enough. A test fails if this regresses.

## Limitations

- **Direction is not reliably predictable from these features.** The one result whose CI excluded zero, the 60-day logistic regression against persistence on 2015–2021, was not confirmed on the final test. Walk-forward accuracy is 52–55% for the price model and 55–59% for the classifier.
- **Uncertainty bands: the model's band loses to a no-model band, so the app serves the no-model band.**
  - **Dev-window comparison:** on 2015–2021 walk-forward forecasts (`docs/walkforward_bands_dev.json`), the band built around the model forecast covered 87–95% of outcomes against a nominal 80%, at 2–4× the width of the naive band. The naive band (today's price × historical P10/P90 of h-month changes) covered 80–85%. On interval score (α = 0.2, lower is better) the model band was worse at every horizon: model − naive +177 / +190 / +157 $/mt at 30 / 60 / 90 days, with every paired CI excluding zero.
  - **What is served:** the app therefore serves the naive band (`BAND_METHOD = "naive"` in `backend/src/models/bands.py`). The served P50, P10/P90 and probability of rising describe historical price behaviour, not the model's view. The model's point forecast is kept in `model_metadata` as `model_point_t1..t3`, for reference.
  - **No buy/wait call:** the app shows the range and the historical rise rate (about 52–54%) instead. With no direction skill, a BUY / WAIT call built on either the naive or the model band would have presented a base rate, or noise, as advice.
  - **Model band, if re-enabled:** its residuals come from walk-forward CV on the training pool. They average +$46–58/mt, and that mean is added to the point forecast, shifting the band upward. Over the 2022–25 holdout it covered 85.1% [72.3, 92.6] (30-day, n=47), 78.3% [64.4, 87.7] (60-day, n=46) and 80.0% [66.2, 89.1] (90-day, n=45) of outcomes. These are Wilson CIs, in `docs/mc_coverage_report.json`; good coverage alone doesn't make it the better band.
  - **The naive band failed on the 2026 crash.** The naive band was validated on 2015–2021, a period with no price spike comparable to 2026. After urea peaked at $770/mt in May 2026, it fell to $453 / $400 / $390 in June, July and August. The naive band forecast from May ($683–883 / $655–956 / $626–1,021) missed all three months. The previous model band ($572–763 / $321–611 / $240–597) caught July and August and missed June. This is one episode and three overlapping windows, which is not enough to reverse the dev-window result, so the naive band stays served. That previous band is also not the model band that lost on 2015–2021: it estimated its error from the holdout, and it was generated in September 2026 from data through May, after these outcomes. Details: `docs/crash_2026_bands.json`. The [live forecast log](#live-forecast-log) scores both bands prospectively, so this comparison will build up month by month.
- **The abstention result is exploratory.** It was reported under the protocol but was not eligible for selection. Over 2015–2021, the logistic model acting only when its probability was at least 10 points from 50% scored 57–61% on the forecasts it acted on, while abstaining on 30–49% of them, with CIs of about ±13–18 points. It was not evaluated on the final test.
- **Small samples.** At 90 days there are about 15 (final test) to 43 (walk-forward) independent windows, so even a real edge of several points would be hard to detect.
- **The 2026 supply shock is excluded from the headline numbers** (see above).

## Tech stack

Python · Postgres · dbt · XGBoost · pandas/NumPy · FastAPI · Pydantic v2 · Streamlit · Docker · Weights & Biases (experiment tracking)

## Running it

### Prerequisites
- Docker Desktop, or Python 3.12 with a virtual environment
- An [EIA API key](https://www.eia.gov/opendata/) (free)

### Quick start (Docker)
```bash
cp .env.example .env          # then set EIA_API_KEY=your_key_here
docker-compose up --build
```
Brings up Postgres, runs the loader + dbt build, trains models against the mart, and starts the app — the full architecture above, in one command. Open the app at http://localhost:8501.

### Local (Python)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python backend/train_models.py     # train the XGBoost models (run once)
python backend/run_pipeline.py     # ingest data + generate forecasts → cache.json
streamlit run app.py               # launch the dashboard
```

### Inference API
```bash
docker build -f Dockerfile.api -t foregast-api .
docker run -p 8000:8000 -v "$(pwd)/data/processed:/data/processed:ro" foregast-api
curl http://localhost:8000/forecast/urea
curl http://localhost:8000/health
```
The API is a read-only consumer of the forecast cache, designed for a serverless swap (local file → S3) behind API Gateway + Lambda.

**Check `band_method` before reading forecast fields.** Several fields kept their names but now describe historical price changes instead of model output. [`docs/API.md`](docs/API.md) lists them.

**`signal` is deprecated.** `/forecast/urea` and `/forecast/urea/summary` now return `range_view`: the served P10/P50/P90 per horizon plus `historical_rise_rate`, with `rise_rate_label` = "historical base rate, not a prediction". The old `signal` object (BUY_NOW / CONSIDER_BUYING / WAIT / NEUTRAL) is still returned, marked `deprecated` in the OpenAPI schema, until `schema_version` 2. For the range and rise rate, switch to `range_view`.

## Repository layout

```
backend/
  api/            FastAPI service (routes, Pydantic schemas, cache store)
  src/            ingestion, feature engineering, models, signal logic
  train_models.py, run_pipeline.py
foregast_dbt/     dbt project (staging views + commodity-panel mart)
scripts/          mart-parity gate, walk-forward + coverage evaluation, direction experiment
pages/, app.py    Streamlit UI
docs/             architecture, API field guide, experiment protocols, evaluation reports
```

## Roadmap

- Cloud deployment: containerized API on AWS Lambda + API Gateway, scheduled refresh via EventBridge → Fargate, forecast cache on S3.
- A soft data-quality alert (warn, not reject) on anomalous month-over-month price moves.

## License & data

Data from the U.S. EIA (public domain) and the World Bank Commodity Markets "Pink Sheet" (publicly available). This project is a personal portfolio piece and is not investment advice.