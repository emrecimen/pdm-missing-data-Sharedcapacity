# Selecting Predictive-Maintenance Models Under Missing Sensor Data and Shared Repair Capacity

Code and result files for the paper *Selecting Predictive-Maintenance Models Under Missing Sensor Data and Shared Repair Capacity*.

## Overview

Predictive-maintenance models are usually chosen by their prediction error. The experiments in this repository ask whether, under missing sensor data, the model with the lowest remaining-useful-life (RUL) error also gives the lowest maintenance cost for a fleet that shares limited repair capacity, and how the answer depends on the capacity pressure under which a model is calibrated.

The notebook:

1. Downloads the NASA C-MAPSS data (FD001–FD004).
2. Generates and caches the missingness masks: MCAR, MAR, MNAR, and MIXED, each at 10%, 30%, 50%, 70%, and 90% of the predictor matrix (20 settings), with five seeds. Only the sensor channels are masked; unit, cycle, and the RUL target are never masked.
3. Trains three families of XGBoost models on the same incomplete data, using XGBoost's native missing-value handling (no imputation):
   - **prediction only**: squared-error model, plus a complete-data reference;
   - **regret calibrated**: predictions shifted by a safety margin chosen on validation regret;
   - **cost-aware training**: quantile regression at a theoretical and at a validated quantile, and a hybrid squared-error + regret-surrogate loss.
4. Solves the capacity-constrained maintenance scheduling problem exactly (HiGHS via `scipy.optimize.milp`) for every set of predictions and for the perfect-information plan, and computes realized cost, failures, downtime, and **regret**.
5. Runs the distribution-shift setting (train on MCAR-10, test on MNAR-30) and the sensitivity grids for the failure cost, the early-replacement cost, and the capacity (on MNAR-30, first two seeds).
6. Writes the summary files and the table bodies and figures of the paper.
7. Runs four further experiments (section 12 of the notebook, described below). They add results and do not change any result of steps 1–6.

## Additional experiments (section 12)

| Key in `REV["RUN"]` | Question | Design | Blocks |
|---|---|---|---|
| `alt_models` | Do the findings depend on XGBoost? | Same masks, features, planner, and margin protocol with **LightGBM** (native missing-value handling) and an **MLP** (standardized inputs, missing cells set to 0, one missing-indicator per feature; no imputation model is fitted). Four data sets, 8 settings (four mechanisms at 30% and 70%), three seeds. | 96 |
| `pressure` | How do the results change with capacity pressure and fleet size, and does calibration under matched pressure transfer? | Predictions are computed once; only the planning problem changes. Capacity grid K = 1, 2, 3, 4, 5, 6, 8, 10 on the test fleet; fleet-size grids by resampling test units, with K fixed and with K proportional to the fleet size. The margin (and, in the capacity grid, the quantile) is selected on three validation fleets: the original one (`native`), one resampled to the size of the deployment fleet (`size_matched`), and one resampled so that its demand-to-capacity index equals that of the deployment fleet (`rho_matched`). Every fixed margin or quantile is also evaluated on the deployment fleet; the best one in hindsight is the reference. MNAR-30, two seeds. | 160 |
| `shift` | What happens when the missing-data distribution drifts after deployment? | The model is trained once at 10% missing. The test rate then moves along 10 → 30 → 50 → 70 → 90% (MCAR and MNAR), plus mechanism switches at 30%. Three responses are compared: `frozen` (model and calibration as deployed), `recal` (same model, margin or quantile re-selected on validation data masked like the current test data), and `retrained`. Three seeds. | 168 |
| `reg_lambda` | Do the results depend on the L2 regularization of the trees? | Squared-error XGBoost is retrained with `reg_lambda` = 0, 0.1, 1, 10, 100 (all other hyper-parameters unchanged) on MNAR-30, four data sets, two seeds, K = 2. The margin is selected on the original and on the `rho_matched` validation fleet. | 40 |

The demand-to-capacity index of the deployment fleet uses the true residual lives of the test units. The `rho_matched` fleet is therefore a diagnostic and not a deployable selection rule.

## Repository contents

| File | Description |
|---|---|
| `pdm_missing_data_Sharedcapacity_revision.ipynb` | Experiment notebook: runs all experiments and produces the tables and figures. |

## Data

No manual download is needed. The notebook fetches C-MAPSS from the NASA Prognostics Center of Excellence repository and stores them under `./data/`.

If the automatic download fails, place `train_FD00x.txt`, `test_FD00x.txt`, and `RUL_FD00x.txt` (x = 1–4) in `./data/cmapss/`. In Google Colab the notebook opens an upload dialog instead.

## Requirements

Python 3 with `numpy`, `pandas`, `scipy` (version 1.9 or later, for `scipy.optimize.milp`), `scikit-learn`, `xgboost`, `lightgbm`, `matplotlib`, and `requests`. The notebook installs any of these that are missing.

The main matrix was run with Python 3.13.15, NumPy 2.1.3, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, and XGBoost 3.4.1 on Google Colab. The additional experiments were run with Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, and LightGBM 4.6.0 on Google Colab.

## Running the experiments

Open the notebook in Jupyter or Google Colab and run all cells. The settings of steps 1–6 are in the `CONFIG` cell at the top; the settings of the additional experiments are in the `REV` cell of section 12. Nothing else needs to be edited.

Useful options in `CONFIG`:

| Option | Default | Meaning |
|---|---|---|
| `OUT_DIR` | `./outputs` | Output folder. |
| `RESUME` | `True` | Results are saved after every block; a re-run skips the blocks already present in `results_raw.csv` and `results_revision.csv`. |
| `USE_DRIVE` | `True` | In Colab, mounts Google Drive and keeps data, masks, and results there. Has no effect outside Colab. |
| `SMOKE_TEST` | `False` | If `True`, runs the pipeline on small synthetic data to check that the code works. These results must not be reported. |

Useful options in `REV`:

| Option | Default | Meaning |
|---|---|---|
| `RUN` | all `True` | One switch per additional experiment (`alt_models`, `pressure`, `shift`, `reg_lambda`). Set one to `False` to skip it. |

The main matrix has 4 data sets × 20 settings × 5 seeds = 400 blocks. The additional experiments have 464 blocks (96 + 160 + 168 + 40).

If a grid in `REV` or `CONFIG` is changed, delete `results_revision.csv` and the folder `rev_predictions/` in `OUT_DIR` before running section 12 again.

## Outputs

Everything is written to `OUT_DIR`.

| File or folder | Content |
|---|---|
| `results_raw.csv` | One row per model and block of steps 1–6. |
| `summary_main.csv`, `summary_shift.csv`, `by_mechanism.csv`, `by_rate.csv`, `sensitivity_*.csv`, and further CSV files | Summaries of steps 1–6. |
| `SUMMARY_FOR_PAPER.json` | Summary of steps 1–6, with the package versions of the run. |
| `results_revision.csv` | One row per evaluation of the additional experiments (column `exp`: `alt_models`, `pressure`, `shift`, `reg_lambda`). |
| `rev_alt_models_*.csv`, `rev_pressure_*.csv`, `rev_shift_summary.csv`, `rev_reglambda_*.csv` | Summaries of the additional experiments. |
| `rev_fit_times.csv`, `rev_planner_solve_times.csv` | Training times and planner solve times. |
| `SUMMARY_REVISION.json` | Summary of the additional experiments, with consistency checks against the earlier results. |
| `rev_predictions/` | Cached predictions of the additional experiments. |
| `paper/tables/`, `paper/figs/` | Table bodies (`.tex`) and figures (`.pdf`) of the paper; files of the additional experiments start with `tab_rev_` and `rev_`. |

## Citation

`Will be provided when the paper is accepted.`
