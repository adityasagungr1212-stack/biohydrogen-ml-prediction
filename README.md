# Machine Learning Prediction of Biohydrogen Production from Microalgal Hydrolysate

Reproducible Python workflows accompanying the manuscript on machine-learning prediction of H₂ and CO₂ production from *Chlorella vulgaris* FSP-E hydrolysate under dark-fermentation conditions.

## Repository contents

- `data/Rawdata.xlsx` — the raw experimental dataset supplied with this repository.
- `00_Integrated_All_Models.py` — runs all six algorithms in one workflow.
- `01_XGBoost.py` — standalone XGBoost workflow.
- `02_Random_Forest.py` — standalone Random Forest workflow.
- `03_SVR.py` — standalone support vector regression workflow.
- `04_kNN.py` — standalone k-nearest neighbors workflow.
- `05_LightGBM.py` — standalone LightGBM workflow.
- `06_CatBoost.py` — standalone CatBoost workflow.
- `requirements.txt` — Python package dependencies.
- `outputs/` — created automatically when a script is run; generated results are not included in the repository.

## Dataset

`data/Rawdata.xlsx` contains 440 observations and eight columns:

| Variable | Description |
|---|---|
| `Time` | Fermentation time (h) |
| `Conc CVH` | Concentration of *C. vulgaris* hydrolysate (g/L) |
| `Treatment` | Pretreatment category |
| `Chemical additives` | Chemical-additive category |
| `VS` | Volatile solids |
| `TS` | Total solids |
| `H2` | Hydrogen production response |
| `CO2` | Carbon dioxide production response |

The dataset represents 40 experimental conditions, with repeated measurements at 11 fermentation time points (0–120 h, at 12-h intervals) for each condition. These are repeated time-series observations, not 440 independent biological replicates.

## Method overview

- H₂ and CO₂ are modelled independently using separate single-output regression estimators.
- Six algorithms are evaluated: XGBoost, Random Forest, SVR, k-NN, LightGBM, and CatBoost.
- The data are randomly divided into training, validation, and test subsets using a 70:15:15 design and `random_state=1`.
- Bayesian hyperparameter optimization uses 20 iterations and 3-fold cross-validation on the training subset.
- Model selection is based on validation RMSE, separately for H₂ and CO₂. The test subset is reserved for final performance assessment.
- `Treatment` and `Chemical additives` are one-hot encoded. The literal category `NA` is retained as a valid treatment label (Non-Autoclave); it is not interpreted as a missing value.
- Missing numeric predictor values, if present, are imputed using medians calculated from the training subset. The same medians are applied to validation and test subsets.
- SVR and k-NN use standardization within their estimator pipelines. Tree-based models are not standardized.

The categorical one-hot encoding is performed before the train/validation/test split in the supplied implementation. Therefore, this repository does not describe category encoding as being fitted exclusively on the training subset.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the integrated workflow

From the repository root:

```bash
python 00_Integrated_All_Models.py
```

This runs all six algorithms for both response variables (12 independent Bayesian optimization runs).

## Run individual algorithms

Run any one of the following from the repository root:

```bash
python 01_XGBoost.py
python 02_Random_Forest.py
python 03_SVR.py
python 04_kNN.py
python 05_LightGBM.py
python 06_CatBoost.py
```

Each standalone script runs the selected algorithm separately for H₂ and CO₂. It is intended for reproducing that algorithm's analysis; compare validation RMSE values across the six standalone runs when comparing algorithms.

## Generated outputs

Each script creates its own subdirectory under `outputs/`. The integrated script writes to `outputs/integrated/`; standalone scripts write to their corresponding model-specific subdirectories.

The workflows export Excel workbooks containing model metrics, Bayesian optimization records and selected parameters, test-set predictions and residuals, learning-curve data, Taylor-diagram data, feature-importance data, SHAP importance summaries, and correlation results. Figures are saved in both TIFF (600 dpi) and PNG formats.

The integrated workflow additionally generates model-comparison plots across the six algorithms. SHAP plots are generated for each fitted algorithm and each target.

## Reproducibility notes and scope

- The scripts use a fixed random seed (`1`) for the data split, Bayesian optimization, and relevant sampling operations.
- The test set is held out from hyperparameter optimization and validation-based model selection.
- The data split is a random observation-level split. Because the dataset contains repeated time-series observations from experimental conditions, the split should not be interpreted as a condition-level or independent-batch external validation.
- The analysis evaluates model performance within the supplied experimental dataset. It does not constitute external validation using independent feedstocks, laboratories, or reactor systems.
- SHAP and feature-importance results describe model associations and predictor contributions; they do not establish causal relationships.

## Citation

Please cite the associated manuscript when using this code or dataset. Add the final publication citation and DOI here once available.
