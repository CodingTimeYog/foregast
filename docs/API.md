# Forecast API: reading the fields

**Check `band_method` before interpreting any forecast field.** It is returned by `/forecast/urea`, `/forecast/urea/summary` and `/monte-carlo/urea`:

- `naive` (what the pipeline now writes): the served range is today's price × past price changes over the same number of months. No model output is involved.
- `model`: the XGBoost point forecast plus a Monte Carlo band. Caches written before the field existed are reported as `model`.

## Fields whose meaning changed under `schema_version` 1

No field was removed, renamed or retyped, so `schema_version` is still 1 and schema validation will not catch the change. With `band_method = "naive"`, these fields mean something different:

| Field | With `model` | With `naive` |
|---|---|---|
| `forecast.mean`, `signal.forecast_t1..t3` | Median of the model's simulated prices | Today's price × the median past change |
| `forecast.low` / `high`, `monte_carlo.p10..p90_*`, `signal.p10_t2` / `p90_t2` | Percentiles of the model's simulated prices | Today's price × percentiles of past changes |
| `monte_carlo.prob_*`, `signal.prob_rising` | Model probability | Share of past periods in which it happened: a historical base rate, not a prediction |
| `signal.confidence` | Based on the model probability | Based on the historical base rate |
| `monte_carlo.n_simulations` | Number of simulated prices (10,000) | Number of past 2-month changes (331 in the 2026-09 forecast) |
| `sim_t2_distribution` | Sample of simulated prices | Today's price × each past 2-month change |
| `signal.signal`, `recommendation`, `best_month`, `best_price` | BUY/WAIT rule applied to the model band | The same rule applied to historical changes; not advice |
| `model_metadata.test_*` | Backtest of the model being served | Backtest of a model that is **not** being served |

`model_metadata.residual_mean_*` and `residual_std_*` changed for both methods. They now come from cross-validation inside the training data, not from the holdout.

## Deprecation

`signal` is deprecated and stays until `schema_version` 2. It is currently the only source of `ng_current`, `ng_change_30d` and `key_driver`, so version 2 must provide those elsewhere first.

- **`signal.key_driver`** is a legacy name. It reports the 30-day gas price change only, not a cause of urea price moves, and will be renamed in `schema_version` 2.
- **`signal.rationale`** no longer gives advice. It says that no buy or wait call is made and repeats the gas change, even when the deprecated `signal.signal` label says otherwise.

For the served range and rise rate, use `range_view`.
