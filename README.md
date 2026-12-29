# foreGASt: urea price data pipeline and forecast evaluation

[![CI](https://github.com/CodingTimeYog/foregast/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/CodingTimeYog/foregast/actions/workflows/ci.yml)

foreGASt is a data pipeline and evaluation for urea fertilizer prices: it loads gas and fertilizer data into Postgres, models it with dbt, and tests whether XGBoost can forecast prices 1–3 months ahead. The model had higher price error than assuming no change and no reliable edge at predicting direction, so the app and API serve a historical price range instead.

Started at HooHacks 2026 (1st Place, Finance track), where I worked with Damien, Miles Hall and Christopher Zhai. I've since rebuilt much of it on my own in this repo. The Monte Carlo and signal modules are still Damien's work.

![Dashboard showing the 3-month urea price range](images/dashboard.png)

## What I found

- **The XGBoost model had higher error than assuming no price change.** Walk-forward RMSE from 2015, in $/mt, excluding the 2026 supply-shock months (including them gives the same conclusion):

  | horizon | XGBoost | no change |
  |---|---|---|
  | 30-day | $73.0 | **$49.1** |
  | 60-day | $109.8 | **$76.1** |
  | 90-day | $132.0 | **$92.2** |

- **It had no reliable edge at predicting direction.** Over 128 forecasts at 90 days it was right 52.3% of the time, against 50.8% for assuming the last move continues: +1.6 points, 95% CI [−13.3, +17.2].
- **So the app serves a simple historical price range:** today's price × how much urea moved over past 1, 2 and 3-month periods. It beat the model's range on 2015–2021 data, but missed all three months of the June–August 2026 crash, when the previous model range caught two (generated afterwards, from data through May).

Full tables, methods and caveats: **[docs/EVALUATION.md](docs/EVALUATION.md)**.

**The original idea:** natural gas is the main feedstock for nitrogen fertilizer, so gas prices might lead urea by roughly 4–6 months. That was the hypothesis behind the project. These results don't show a usable forecast from it.

## Architecture

```
EIA API ─┐
         ├─► raw (Postgres) ─► dbt staging (views) ─► mart_commodity_panel_monthly ─┐
World Bank ┘                                                                         │
                                                                                     ▼
                                                          feature engineering (engineer.py)
                                                                                     │
                                                                                     ▼
                                              XGBoost models: tested and kept for reference, not served
                                                                                     │
                                                                                     ▼
                              served range: today's price × past price changes (no model)
                                                                                     │
                                                          run_pipeline.py writes cache.json
                                                                                     │
                                                          ┌──────────────────────────┴───────────┐
                                                          ▼                                       ▼
                                              FastAPI service (/forecast/urea)          Streamlit app
```

- **Data:** EIA natural-gas prices and storage (1997–present) and World Bank Pink Sheet fertilizer prices, with local-file fallbacks if the database is unavailable. Browse the lineage in the [dbt docs](https://codingtimeyog.github.io/foregast/).
- **Evaluation:** monthly walk-forward refits, block-bootstrap confidence intervals, look-ahead leakage tests, and an [evaluation protocol](docs/experiment_protocol.md) committed before the final test.
- **Data check:** `scripts/validate_mart_parity.py` compares the dbt mart with the original pipeline cell by cell. It is a manual check, not part of CI.
- **Forecast log:** `scripts/log_forecast.py` records forecasts before outcomes are known. It has one entry so far.

**Stack:** Python · Postgres · dbt · XGBoost · pandas · FastAPI · Pydantic v2 · Streamlit · Docker · Weights & Biases

## Running it

You need Docker Desktop (or Python 3.12) and a free [EIA API key](https://www.eia.gov/opendata/).

```bash
cp .env.example .env          # then set EIA_API_KEY=your_key_here
docker-compose up --build     # Postgres, dbt, training and the app at http://localhost:8501
```

Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python backend/train_models.py     # train the models (run once)
python backend/run_pipeline.py     # write cache.json
streamlit run app.py
```

To re-run the evaluation, see the [reproduction notes](docs/EVALUATION.md#reproduction-notes). The gas data behind the saved results isn't in the repo.

## API

```bash
docker build -f Dockerfile.api -t foregast-api .
docker run -p 8000:8000 -v "$(pwd)/data/processed:/data/processed:ro" foregast-api
curl http://localhost:8000/forecast/urea
```

The API only reads the saved forecast cache. **Check `band_method` before reading forecast fields:** several kept their names but now describe historical price changes, not model output. The old BUY / WAIT `signal` is deprecated and stays until `schema_version` 2; use `range_view`. Details: [docs/API.md](docs/API.md).

## Limitations

- **Small samples.** The 90-day results rest on about 43 independent windows, so a real edge of several points would be hard to detect.
- **The served range can fail badly.** It assumes the future moves like the past, and it missed the 2026 crash.
- **The urea series changes in 2022-03,** from Black Sea to Middle East prices. That is inside the final-test window, so results that include 2022 or later mix two series.
- **The results use data through May 2026** and have not been re-run on the newer data in this repo.

[All limitations](docs/EVALUATION.md#limitations), including the one test the model search did pass and why it isn't strong evidence.

## Repository layout

```
backend/        API, ingestion, features, models, signal logic
foregast_dbt/   dbt staging views and the monthly mart
scripts/        evaluation, forecast log, parity check
pages/, app.py  Streamlit app
docs/           evaluation, API guide, protocols, saved results
```

Code is [MIT licensed](LICENSE). Data files and images are not covered by that license and stay under their owners' terms. Price data comes from the U.S. EIA and the World Bank. A personal portfolio project, not investment advice.
