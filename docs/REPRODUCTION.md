# Reproduction notes (2026-12-29)

A re-run of saved evaluations to check that they come out the same. It is not a new test, and no saved result or README number was changed.

## What was reproduced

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

## Tolerance

- Counts, selected models and accuracies: identical.
- Confidence-interval ends: within 0.0005.
- RMSE, MAE, band widths, interval scores, residuals and Brier scores: within 0.1%.

This was written after the runs started, but before any output existed. It ended up not mattering, because nothing differed.

## Data

- **Urea and DAP:** `data/raw/CMO-Historical-Data-Monthly-2026.xlsx` as committed at `206fca7`, urea through 2026-05. SHA-256 `78a3373386d63020b6b45cb3df1c1c97bfb9347fda92ecd1e116cbffc8799ba9`. Later commits hold a newer version of this file.
- **Gas and storage:** a feature store saved on my machine on 2026-10-30. **It is not in the repo.** It is also not the September 2026 pull the original results used, which was not kept. SHA-256 `962ba1111d9fa2ee8a408a43897c7bafec4311a5119906a5e78d681747e6a1aa`.

The urea and DAP columns came from the first file and the gas and storage columns from the second. `build_features()` at `206fca7` then rebuilt the features. 327 complete rows, 1998-12 to 2026-02.

## Environment

Python 3.13.12, xgboost 3.2.0 (single-threaded), scikit-learn 1.9.0, pandas 3.0.3, numpy 2.4.6, scipy 1.17.1, pyarrow 24.0.0, on Windows.

## Running it yourself

You need commit `206fca7`, the versions above, and your own gas data from a free [EIA API key](https://www.eia.gov/opendata/):

1. Check out `206fca7`. It already holds the right Pink Sheet file.
2. Set `EIA_API_KEY` and follow the README's Quick start. Training writes `data/processed/feature_store.parquet`.
3. Run each script above with `--out some_other_file.json`, so the saved report isn't overwritten.

**Your numbers may differ slightly**, because EIA revises past values and your pull will be newer than mine. The older gas files in the repo are not a substitute: the bundled storage file ends in 2025-12 and differs from my copy in 192 of the 325 months they share. I have not tested these steps from a fresh clone.
