# ============================================================
# INTEGRATED MACHINE-LEARNING ANALYSIS
# Dark fermentation of C. vulgaris hydrolysate
#
# Targets are optimized and evaluated independently:
# H2 and CO2.
#
# Methods covered:
# - 70:15:15 train/validation/test split
# - Bayesian optimization: 20 iterations, 3-fold CV
# - XGBoost, Random Forest, SVR, k-NN, LightGBM, CatBoost
# - Parity plots with 1:1 line, regression line, 95% prediction interval
# - Residual histograms with KDE
# - Learning curves (20-100% of training data)
# - Train/test R2 and RMSE
# - Test-set Taylor diagrams
# - Test-set R2, MSE, MAE, RMSE comparisons
# - Model-derived feature importance
# - Pearson correlation heatmaps (numeric and one-hot)
# - SHAP waterfall, beeswarm, violin, clustering and dependence plots
#   for ALL six models and BOTH targets
# - Consistent black axis spines; no gridlines on Cartesian figures
#
# IMPORTANT:
# H2 and CO2 are optimized independently (12 optimization runs).
# Model selection uses VALIDATION RMSE only, separately per target.
# The TEST set is reserved for final, unbiased evaluation.
# ============================================================

import os
import re
import time
import random
import warnings
from pathlib import Path

os.environ["PYTHONHASHSEED"] = "1"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

from skopt import BayesSearchCV
from skopt.space import Integer, Real, Categorical

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

import shap


# ============================================================
# 0. GLOBAL SETTINGS
# ============================================================

SEED = 1
N_ITER = 20
CV_FOLDS = 3
TEST_SIZE = 0.15
VALIDATION_FRACTION_OF_REMAINING = 0.1765
TRAINING_PERCENTAGES = [20, 40, 60, 80, 100]

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs" / "integrated"

DATA_PATH = PROJECT_DIR / "data" / "Rawdata.xlsx"

os.makedirs(OUTPUT_DIR, exist_ok=True)

FIGURE_DPI = 170
SAVE_DPI = 600
FIGURE_SIZE = (7, 6)

AXIS_FONT = 23
TICK_FONT = 20
TITLE_FONT = 26
LEGEND_FONT = 18

np.random.seed(SEED)
random.seed(SEED)
warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.grid": False,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "xtick.labelsize": TICK_FONT,
    "ytick.labelsize": TICK_FONT
})

sns.set_style("white")


def save_figure(fig, filename):
    """Save publication-quality TIFF and convenient PNG copies."""
    tiff_path = os.path.join(OUTPUT_DIR, filename + ".tif")
    png_path = os.path.join(OUTPUT_DIR, filename + ".png")

    fig.savefig(
        tiff_path,
        dpi=SAVE_DPI,
        format="tiff",
        bbox_inches="tight",
        facecolor="white"
    )
    fig.savefig(
        png_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)
    print(f"Saved: {tiff_path}")


def format_label(label):
    """Format H2 and CO2 as chemical formulas in plot labels."""
    label = str(label)
    label = re.sub(r"(?<![A-Za-z0-9])H\s*2(?![0-9])",
                   r"H$_2$", label, flags=re.IGNORECASE)
    label = re.sub(r"(?<![A-Za-z0-9])CO\s*2(?![0-9])",
                   r"CO$_2$", label, flags=re.IGNORECASE)
    return label


def enlarge_shap_plot_fonts(fig, tick_size=17, axis_size=22, title_size=25):
    """Enlarge SHAP-generated text consistently without changing plot geometry."""
    for ax in fig.axes:
        ax.tick_params(axis="both", which="major", labelsize=tick_size, pad=6)
        for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
            tick_label.set_fontsize(tick_size)
        if ax.get_xlabel():
            ax.xaxis.label.set_size(axis_size)
        if ax.get_ylabel():
            ax.yaxis.label.set_size(axis_size)
        if ax.get_title():
            ax.title.set_size(title_size)
        # SHAP colorbar axes are also included in fig.axes.
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)


def calculate_metrics(y_true, y_pred):
    """Calculate metrics for one response variable."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": r2_score(y_true, y_pred),
        "MSE": mse,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mse)
    }


def style_axes(ax, axes="both"):
    """Apply the common axis rule: visible black spines, absolutely no grid.

    The axes parameter is retained for compatibility with existing calls.
    X/Y axis lines are the four plot-boundary spines, not gridlines.
    """
    ax.grid(False, which="both", axis="both")
    ax.xaxis.grid(False, which="both")
    ax.yaxis.grid(False, which="both")
    ax.set_axisbelow(False)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.2)

    # Major ticks are shown on both axes; minor ticks and all gridlines are off.
    ax.minorticks_off()
    ax.tick_params(
        axis="both",
        which="major",
        bottom=True,
        top=False,
        left=True,
        right=False,
        direction="out",
        length=7,
        width=1.3,
        colors="black",
        labelsize=TICK_FONT,
        pad=7
    )



# ============================================================
# 1. LOAD DATA
# ============================================================

# Preserve the literal treatment label "NA" (Non-Autoclave). The default
# pandas NA parser would otherwise interpret the text "NA" as a missing value.
# Empty cells remain empty strings and are handled explicitly below.
data = pd.read_excel(DATA_PATH, keep_default_na=False)
original_observation_count = len(data)

required_columns = [
    "Time", "Conc CVH", "Treatment",
    "Chemical additives", "VS", "TS", "H2", "CO2"
]

missing_columns = [c for c in required_columns if c not in data.columns]
if missing_columns:
    raise ValueError(f"Missing required columns in Excel file: {missing_columns}")

data = data[required_columns].copy().reset_index(drop=True)

print("\n" + "=" * 72)
print("DATA INFORMATION")
print("=" * 72)
print("Dataset shape:", data.shape)
print("Observations before preprocessing:", original_observation_count)


# ============================================================
# 2. DEFINE INPUTS AND OUTPUTS - PRESERVE ALL EXPERIMENTS
# ============================================================

X_raw = data[
    ["Time", "Conc CVH", "Treatment",
     "Chemical additives", "VS", "TS"]
].copy()

Y = data[["H2", "CO2"]].apply(pd.to_numeric, errors="coerce")

# Convert numeric predictors. Invalid/missing predictor values are
# imputed later using TRAINING-set medians only (no data leakage).
numeric_predictors = ["Time", "Conc CVH", "VS", "TS"]
for col in numeric_predictors:
    X_raw[col] = pd.to_numeric(X_raw[col], errors="coerce")

# Treatment categories:
# "NA" is the valid experimental label for Non-Autoclave, NOT a missing value.
# The raw dataset has no blank Treatment cells; do not create a zero category
# by filling blanks. Preserve every recorded category, including "NA".
X_raw["Treatment"] = X_raw["Treatment"].astype("string").str.strip()
treatment_blank = X_raw["Treatment"].isna() | X_raw["Treatment"].eq("")
if treatment_blank.any():
    excel_rows = (np.flatnonzero(treatment_blank.to_numpy()) + 2).tolist()
    raise ValueError(
        "Unexpected blank Treatment value(s) detected at Excel row(s) "
        f"{excel_rows}. Treatment categories must be checked against the raw data; "
        "blank values are not automatically converted to zero."
    )
# Normalize numeric zero representations only; keep the literal "NA" label.
X_raw["Treatment"] = X_raw["Treatment"].replace({"0.0": "0"}).astype(str)

# Chemical-additive labels are retained as recorded; no artificial Missing/NA
# category is introduced for this predictor.
X_raw["Chemical additives"] = (
    X_raw["Chemical additives"].astype("string").str.strip()
)
chemical_missing = (
    X_raw["Chemical additives"].isna()
    | X_raw["Chemical additives"].eq("")
)
if chemical_missing.any():
    excel_rows = (np.flatnonzero(chemical_missing.to_numpy()) + 2).tolist()
    raise ValueError(
        "Missing chemical-additive value(s) detected at Excel row(s) "
        f"{excel_rows}. No artificial Missing/NA category was created."
    )
X_raw["Chemical additives"] = X_raw["Chemical additives"].astype(str)

# Report the exact categories used for encoding.
for col in ["Treatment", "Chemical additives"]:
    print(f"\nObserved raw categories - {col}:")
    print(sorted(X_raw[col].unique().tolist()))

# A supervised model cannot learn from a missing response value.
# Do NOT silently delete these experiments: stop and report exact rows.
missing_target_mask = Y.isna().any(axis=1)
if missing_target_mask.any():
    bad_rows = (np.flatnonzero(missing_target_mask.to_numpy()) + 2).tolist()
    missing_by_target = Y.isna().sum().to_dict()
    raise ValueError(
        "Missing/non-numeric target value(s) detected. No observations were "
        "deleted. Excel row(s): " + str(bad_rows) +
        ". Missing counts by target: " + str(missing_by_target) +
        ". Please correct the experimental H2/CO2 values or decide the "
        "target-specific handling before model fitting."
    )

# One-hot encode categorical predictors without dropping observations.
X = pd.get_dummies(
    X_raw,
    columns=["Treatment", "Chemical additives"],
    dtype=int
)

onehot_columns = [
    c for c in X.columns
    if c.startswith("Treatment_") or c.startswith("Chemical additives_")
]

numeric_columns = [
    c for c in numeric_predictors
    if c in X.columns and X[c].nunique(dropna=True) > 1
]

feature_names = X.columns.tolist()

print("\nEncoded predictor matrix:", X.shape)
print("Complete observations used:", len(X))
print("Rows excluded during cleaning:", original_observation_count - len(X))
print("Numeric predictors:", numeric_columns)
print("One-hot features:", len(onehot_columns))


# ============================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

X_train_val, X_test, Y_train_val, Y_test = train_test_split(
    X, Y,
    test_size=TEST_SIZE,
    random_state=SEED,
    shuffle=True
)

X_train, X_val, Y_train, Y_val = train_test_split(
    X_train_val,
    Y_train_val,
    test_size=VALIDATION_FRACTION_OF_REMAINING,
    random_state=SEED,
    shuffle=True
)

# Reset indexes to avoid accidental index alignment issues.
X_train = X_train.reset_index(drop=True)
X_val = X_val.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)
Y_train = Y_train.reset_index(drop=True)
Y_val = Y_val.reset_index(drop=True)
Y_test = Y_test.reset_index(drop=True)

# Impute missing numeric INPUTS using training medians only.
# The same training-derived medians are applied to validation and test sets.
train_medians = X_train[numeric_predictors].median()
if train_medians.isna().any():
    all_missing = train_medians[train_medians.isna()].index.tolist()
    raise ValueError(
        "Cannot impute numeric predictor(s) entirely missing in training "
        f"data: {all_missing}. Please inspect the source Excel file."
    )

for frame in (X_train, X_val, X_test):
    frame.loc[:, numeric_predictors] = frame[numeric_predictors].fillna(train_medians)

if X_train.isna().any().any() or X_val.isna().any().any() or X_test.isna().any().any():
    raise ValueError("Unresolved missing values remain in model predictors.")

print("\nNumeric predictor imputation (training-set medians):")
print(train_medians.to_string())

print("\n" + "=" * 72)
print("DATA SPLITTING")
print("=" * 72)
print(f"Training   : {len(X_train)} ({len(X_train)/len(X):.1%})")
print(f"Validation : {len(X_val)} ({len(X_val)/len(X):.1%})")
print(f"Testing    : {len(X_test)} ({len(X_test)/len(X):.1%})")
print(f"Total      : {len(X_train) + len(X_val) + len(X_test)} / {original_observation_count}")


# ============================================================
# 4. MODEL DEFINITIONS AND BAYESIAN SEARCH SPACES
# ============================================================

def build_models():
    """Return fresh estimator instances for one target."""
    return {
        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            random_state=SEED,
            verbosity=0,
            n_jobs=1
        ),
        "Random Forest": RandomForestRegressor(
            random_state=SEED,
            n_jobs=1
        ),
        "SVR": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", SVR())
        ]),
        "kNN": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", KNeighborsRegressor())
        ]),
        "LightGBM": LGBMRegressor(
            random_state=SEED,
            verbose=-1,
            n_jobs=1
        ),
        "CatBoost": CatBoostRegressor(
            random_seed=SEED,
            verbose=0,
            allow_writing_files=False,
            thread_count=1
        )
    }


param_spaces = {
    "XGBoost": {
        "n_estimators": Integer(100, 500),
        "max_depth": Integer(2, 10),
        "learning_rate": Real(0.01, 0.3, prior="log-uniform"),
        "subsample": Real(0.6, 1.0),
        "colsample_bytree": Real(0.6, 1.0),
        "reg_lambda": Real(0.1, 10.0, prior="log-uniform")
    },
    "Random Forest": {
        "n_estimators": Integer(100, 500),
        "max_depth": Integer(2, 20),
        "min_samples_split": Integer(2, 10),
        "min_samples_leaf": Integer(1, 5)
    },
    "SVR": {
        "regressor__C": Real(0.1, 100, prior="log-uniform"),
        "regressor__epsilon": Real(0.001, 1, prior="log-uniform"),
        "regressor__kernel": Categorical(["rbf", "linear"])
    },
    "kNN": {
        "regressor__n_neighbors": Integer(2, 20),
        "regressor__weights": Categorical(["uniform", "distance"]),
        "regressor__p": Integer(1, 2)
    },
    "LightGBM": {
        "n_estimators": Integer(100, 500),
        "max_depth": Integer(2, 15),
        "learning_rate": Real(0.01, 0.3, prior="log-uniform"),
        "num_leaves": Integer(15, 63)
    },
    "CatBoost": {
        "iterations": Integer(100, 500),
        "depth": Integer(3, 10),
        "learning_rate": Real(0.01, 0.3, prior="log-uniform"),
        "l2_leaf_reg": Real(1, 10)
    }
}

model_markers = {
    "XGBoost": "*",
    "Random Forest": "s",
    "SVR": "^",
    "kNN": "D",
    "LightGBM": "P",
    "CatBoost": "o"
}


# ============================================================
# 5. BAYESIAN OPTIMIZATION, ONE TARGET AT A TIME
# ============================================================

targets = ["H2", "CO2"]
best_models = {target: {} for target in targets}
best_params = {target: {} for target in targets}
optimization_records = []
performance_records = []
validation_predictions = {}
test_predictions = {}
train_predictions = {}

for target in targets:
    print("\n" + "#" * 76)
    print(f"BAYESIAN OPTIMIZATION FOR {target}")
    print("#" * 76)

    y_train = Y_train[target].to_numpy()
    y_val = Y_val[target].to_numpy()
    y_test = Y_test[target].to_numpy()

    model_dict = build_models()

    for model_name, estimator in model_dict.items():
        print("\n" + "-" * 68)
        print(f"Target: {target} | Model: {model_name}")
        print("-" * 68)

        optimizer = BayesSearchCV(
            estimator=estimator,
            search_spaces=param_spaces[model_name],
            n_iter=N_ITER,
            scoring="neg_root_mean_squared_error",
            cv=CV_FOLDS,
            random_state=SEED,
            n_jobs=-1,
            refit=True,
            error_score="raise",
            return_train_score=True
        )

        start = time.perf_counter()
        optimizer.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        fitted_model = optimizer.best_estimator_
        best_models[target][model_name] = fitted_model
        best_params[target][model_name] = optimizer.best_params_

        pred_train = fitted_model.predict(X_train)
        pred_val = fitted_model.predict(X_val)
        pred_test = fitted_model.predict(X_test)

        train_predictions[(target, model_name)] = pred_train
        validation_predictions[(target, model_name)] = pred_val
        test_predictions[(target, model_name)] = pred_test

        train_m = calculate_metrics(y_train, pred_train)
        val_m = calculate_metrics(y_val, pred_val)
        test_m = calculate_metrics(y_test, pred_test)

        performance_records.append({
            "Target": target,
            "Model": model_name,
            **{f"Train_{k}": v for k, v in train_m.items()},
            **{f"Validation_{k}": v for k, v in val_m.items()},
            **{f"Test_{k}": v for k, v in test_m.items()}
        })

        optimization_records.append({
            "Target": target,
            "Model": model_name,
            "CV_Folds": CV_FOLDS,
            "Bayesian_Iterations": N_ITER,
            "CV_Fits": N_ITER * CV_FOLDS,
            "Optimization_Time_s": elapsed,
            "Best_CV_RMSE": -optimizer.best_score_,
            "Best_Parameters": str(optimizer.best_params_)
        })

        print(f"Best CV RMSE: {-optimizer.best_score_:.6f}")
        print(f"Validation RMSE: {val_m['RMSE']:.6f}")
        print(f"Testing RMSE: {test_m['RMSE']:.6f}")
        print(f"Optimization time: {elapsed:.1f} s")


# ============================================================
# 6. MODEL SELECTION USING VALIDATION RMSE
# ============================================================

performance_df = pd.DataFrame(performance_records)
optimization_df = pd.DataFrame(optimization_records)

best_model_names = {}
selected_models = {}

for target in targets:
    target_results = performance_df[
        performance_df["Target"] == target
    ].sort_values("Validation_RMSE").reset_index(drop=True)

    target_results["Validation_RMSE_Rank"] = (
        target_results["Validation_RMSE"].rank(method="min").astype(int)
    )

    selected_name = target_results.iloc[0]["Model"]
    best_model_names[target] = selected_name
    selected_models[target] = best_models[target][selected_name]

    print("\n" + "=" * 72)
    print(f"SELECTED MODEL FOR {target}: {selected_name}")
    print("=" * 72)
    print(target_results[
        ["Model", "Validation_R2", "Validation_MAE",
         "Validation_MSE", "Validation_RMSE",
         "Test_R2", "Test_MAE", "Test_MSE", "Test_RMSE"]
    ].to_string(index=False))


# ============================================================
# 7. EXPORT PREDICTIONS AND MODEL PERFORMANCE
# ============================================================

prediction_sheets = {}

for target in targets:
    for model_name in best_models[target]:
        pred = test_predictions[(target, model_name)]
        prediction_sheets[f"{target}_{model_name}"] = pd.DataFrame({
            "Experimental": Y_test[target].to_numpy(),
            "Predicted": pred,
            "Residual_Experimental_minus_Predicted":
                Y_test[target].to_numpy() - pred
        })

    selected_name = best_model_names[target]
    pred = test_predictions[(target, selected_name)]
    prediction_sheets[f"Best_{target}"] = pd.DataFrame({
        "Experimental": Y_test[target].to_numpy(),
        "Predicted": pred,
        "Residual_Experimental_minus_Predicted":
            Y_test[target].to_numpy() - pred
    })

main_excel = os.path.join(OUTPUT_DIR, "ML_Final_Result.xlsx")

with pd.ExcelWriter(main_excel, engine="openpyxl") as writer:
    performance_df.to_excel(writer, sheet_name="All_Metrics", index=False)
    optimization_df.to_excel(writer, sheet_name="Bayesian_Optimization", index=False)

    for target in targets:
        pd.DataFrame(
            [{"Model": k, "Best_Parameters": str(v)}
             for k, v in best_params[target].items()]
        ).to_excel(writer, sheet_name=f"{target}_Parameters", index=False)

    for sheet_name, frame in prediction_sheets.items():
        safe_sheet = re.sub(r"[\[\]\*:/\\?]", "_", sheet_name)[:31]
        frame.to_excel(writer, sheet_name=safe_sheet, index=False)


# ============================================================
# 8. MODEL COMPARISON: TEST R2, MSE, MAE, RMSE
# ============================================================

comparison_metrics = ["R2", "MSE", "MAE", "RMSE"]

for target in targets:
    target_df = performance_df[
        performance_df["Target"] == target
    ].copy()

    for metric in comparison_metrics:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
        values = target_df[f"Test_{metric}"].to_numpy()
        names = target_df["Model"].tolist()
        colors = sns.color_palette("Set2", n_colors=len(names))

        bars = ax.bar(
            names, values,
            color=colors,
            edgecolor="black",
            linewidth=0.8,
            width=0.68
        )

        # Add headroom so labels placed outside short bars remain visible.
        ax.margins(y=0.20)
        max_abs_value = float(np.nanmax(np.abs(values))) if len(values) else 0.0
        inside_threshold = max_abs_value * 0.16

        for bar, value in zip(bars, values):
            height = float(bar.get_height())
            x_center = bar.get_x() + bar.get_width() / 2
            label = f"{value:.2f}"

            # Keep labels inside only when the bar is tall enough to contain
            # readable text. Otherwise, place them just beyond the bar end.
            if max_abs_value > 0 and abs(height) >= inside_threshold:
                ax.text(
                    x_center, height / 2, label,
                    ha="center", va="center",
                    fontsize=12, fontweight="bold", color="black",
                    clip_on=True
                )
            else:
                if height >= 0:
                    offset_points, vertical_alignment = (0, 5), "bottom"
                else:
                    offset_points, vertical_alignment = (0, -5), "top"
                ax.annotate(
                    label,
                    xy=(x_center, height),
                    xytext=offset_points,
                    textcoords="offset points",
                    ha="center", va=vertical_alignment,
                    fontsize=12, fontweight="bold", color="black",
                    annotation_clip=False
                )

        ax.set_title(f"{target} - Test {metric}", fontsize=TITLE_FONT,
                     fontweight="bold", pad=14)
        ax.set_xlabel("Machine learning models", fontsize=AXIS_FONT)
        ax.set_ylabel(metric, fontsize=AXIS_FONT)
        ax.tick_params(axis="x", labelsize=15, rotation=28)
        ax.tick_params(axis="y", labelsize=TICK_FONT)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
        style_axes(ax, "y")
        fig.tight_layout()
        save_figure(fig, f"ModelComparison_{target}_{metric}")


# ============================================================
# 9. INDIVIDUAL PREDICTED VS EXPERIMENTAL PLOTS
# One separate, large-font figure for every model and target.
# ============================================================

from matplotlib.lines import Line2D

PARITY_FIGURE_SIZE = (10.5, 9.5)
PARITY_AXIS_FONT = 26
PARITY_TICK_FONT = 25
PARITY_TITLE_FONT = 15
PARITY_LEGEND_FONT = 25
PARITY_ANNOTATION_FONT = 25


def regression_prediction_interval(y_true, y_pred, x_line, slope, intercept):
    """Calculate the 95% prediction interval around the fitted regression."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    n = len(y_true)
    fitted = intercept + slope * y_true
    residual_se = np.sqrt(np.sum((y_pred - fitted) ** 2) / max(n - 2, 1))
    t_value = stats.t.ppf(0.975, df=max(n - 2, 1))
    x_bar = np.mean(y_true)
    sxx = np.sum((y_true - x_bar) ** 2)
    if n <= 2 or sxx <= 0:
        return np.full_like(x_line, np.nan), np.full_like(x_line, np.nan)
    prediction_se = residual_se * np.sqrt(1.0 + (1.0 / n) + ((x_line - x_bar) ** 2 / sxx))
    regression_line = intercept + slope * x_line
    return regression_line - t_value * prediction_se, regression_line + t_value * prediction_se


def plot_individual_parity_for_target(target):
    """Save one full-size parity plot per model for a given target."""
    y_true = np.asarray(Y_test[target].to_numpy(), dtype=float).ravel()
    model_names = list(best_models[target].keys())
    all_values = [y_true] + [
        np.asarray(test_predictions[(target, name)], dtype=float).ravel()
        for name in model_names
    ]
    lo = min(float(np.min(v)) for v in all_values)
    hi = max(float(np.max(v)) for v in all_values)
    span = hi - lo
    margin = 0.04 * span if span > 0 else 1.0
    axis_min, axis_max = lo - margin, hi + margin
    x_line = np.linspace(axis_min, axis_max, 300)

    for model_name in model_names:
        y_pred = np.asarray(test_predictions[(target, model_name)], dtype=float).ravel()
        residuals = y_true - y_pred
        metrics = calculate_metrics(y_true, y_pred)
        slope, intercept, _, _, _ = stats.linregress(y_true, y_pred)
        regression_line = intercept + slope * x_line
        lower, upper = regression_prediction_interval(y_true, y_pred, x_line, slope, intercept)

        fig, ax = plt.subplots(figsize=PARITY_FIGURE_SIZE, dpi=FIGURE_DPI)
        ax.scatter(y_true, y_true, s=58, marker='o', color='royalblue',
                   edgecolor='black', linewidth=0.5, alpha=0.9,
                   zorder=3, label='Experimental')
        points = ax.scatter(y_true, y_pred, c=residuals, cmap='jet', s=78,
                            marker=model_markers.get(model_name, 'o'),
                            edgecolor='black', linewidth=0.55, alpha=0.95,
                            zorder=4, label=f'Predicted ({model_name})')
        ax.plot([axis_min, axis_max], [axis_min, axis_max], color='red',
                linestyle='--', linewidth=1.8, label='y = x', zorder=2)
        ax.plot(x_line, regression_line, color='black', linewidth=1.8,
                label='Regression', zorder=2)
        ax.plot(x_line, lower, color='dimgray', linestyle=(0, (4, 3)),
                linewidth=1.35, label='95% PI', zorder=1)
        ax.plot(x_line, upper, color='dimgray', linestyle=(0, (4, 3)),
                linewidth=1.35, zorder=1)

        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('Experimental value', fontsize=PARITY_AXIS_FONT, labelpad=10)
        ax.set_ylabel('Predicted value', fontsize=PARITY_AXIS_FONT, labelpad=10)
        ax.set_title(f'{format_label(target)} – {model_name}',
                     fontsize=PARITY_TITLE_FONT, fontweight='bold', pad=16)
        ax.tick_params(axis='both', which='major', labelsize=PARITY_TICK_FONT,
                       direction='out', length=7, width=1.3, pad=6)
        ax.minorticks_off()
        ax.grid(False, which='both', axis='both')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
            spine.set_linewidth(1.35)

        metric_text = (f"$R^2$ = {metrics['R2']:.4f}\n"
                       f"MAE = {metrics['MAE']:.4f}\n"
                       f"MSE = {metrics['MSE']:.4f}\n"
                       f"RMSE = {metrics['RMSE']:.4f}")
        ax.text(0.97, 0.045, metric_text, transform=ax.transAxes,
                ha='right', va='bottom', fontsize=PARITY_ANNOTATION_FONT,
                linespacing=1.35,
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                          edgecolor='0.65', alpha=0.9), zorder=6)
        ax.legend(loc='upper left', fontsize=PARITY_LEGEND_FONT,
                  frameon=False, borderaxespad=0.5,
                  handlelength=2.2, labelspacing=0.45, markerscale=1.0)
        cbar = fig.colorbar(points, ax=ax, fraction=0.047, pad=0.045)
        cbar.set_label('Residual', fontsize=22, labelpad=12)
        cbar.ax.tick_params(labelsize=18, length=5, pad=5)
        fig.tight_layout(pad=2.2)
        safe_model = re.sub(r'[^A-Za-z0-9]+', '_', model_name).strip('_')
        save_figure(fig, f'Predicted_vs_Experimental_{target}_{safe_model}')


for target in targets:
    plot_individual_parity_for_target(target)


# ============================================================
# 10. RESIDUAL DISTRIBUTIONS: SEPARATE H2 AND CO2
# ============================================================

for target in targets:
    selected_name = best_model_names[target]
    y_true = Y_test[target].to_numpy()
    y_pred = test_predictions[(target, selected_name)]
    residuals = y_true - y_pred

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    sns.histplot(
        residuals,
        bins="auto",
        stat="density",
        kde=True,
        color="steelblue" if target == "H2" else "darkorange",
        alpha=0.45,
        edgecolor="black",
        linewidth=0.6,
        ax=ax
    )
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5,
               label="Zero residual")
    ax.set_xlabel("Residual (experimental − predicted)", fontsize=AXIS_FONT)
    ax.set_ylabel("Density", fontsize=AXIS_FONT)
    ax.set_title(
        f"Residual Distribution - {target} ({selected_name})",
        fontsize=TITLE_FONT, fontweight="bold"
    )
    ax.tick_params(axis="both", labelsize=TICK_FONT)
    ax.legend(frameon=False, fontsize=LEGEND_FONT)
    style_axes(ax, "both")
    fig.tight_layout()
    save_figure(fig, f"Residual_Distribution_{target}")


# ============================================================
# 11. TRAINING VS TESTING: R2 AND RMSE
# ============================================================

fit_records = []

for target in targets:
    selected_name = best_model_names[target]
    model = selected_models[target]

    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    train_m = calculate_metrics(Y_train[target], pred_train)
    test_m = calculate_metrics(Y_test[target], pred_test)

    fit_records.append({
        "Target": target,
        "Model": selected_name,
        "Train_R2": train_m["R2"],
        "Test_R2": test_m["R2"],
        "Train_RMSE": train_m["RMSE"],
        "Test_RMSE": test_m["RMSE"]
    })

fit_df = pd.DataFrame(fit_records)

for target in targets:
    row = fit_df[fit_df["Target"] == target].iloc[0]

    for metric in ["R2", "RMSE"]:
        fig, ax = plt.subplots(figsize=(6, 5), dpi=FIGURE_DPI)
        labels = ["Training", "Testing"]
        vals = [row[f"Train_{metric}"], row[f"Test_{metric}"]]
        bars = ax.bar(
            labels, vals,
            color=["steelblue", "darkorange"],
            edgecolor="black",
            width=0.55
        )
        for bar, value in zip(bars, vals):
            ax.annotate(
                f"{value:.4f}",
                (bar.get_x() + bar.get_width()/2, bar.get_height()),
                xytext=(0, 5), textcoords="offset points",
                ha="center", fontsize=12
            )
        ax.set_title(f"{target} - Training vs Testing {metric}",
                     fontsize=TITLE_FONT, fontweight="bold")
        ax.set_ylabel(metric, fontsize=AXIS_FONT)
        ax.tick_params(axis="both", labelsize=TICK_FONT)
        style_axes(ax, "y")
        fig.tight_layout()
        save_figure(fig, f"Train_Test_{target}_{metric}")


# ============================================================
# 12. TAYLOR DIAGRAMS FOR TEST DATA
# ============================================================

def plot_taylor_diagram(target):
    """Taylor diagram using test observations as the reference."""
    reference = Y_test[target].to_numpy(dtype=float)
    ref_std = np.std(reference, ddof=1)

    if ref_std == 0:
        print(f"Skipping Taylor diagram for {target}: zero reference SD.")
        return

    fig = plt.figure(figsize=(10, 8.5), dpi=FIGURE_DPI)
    ax = fig.add_subplot(111, polar=True)

    # Correlation is the polar angle; standard deviation is radius.
    ax.set_thetamin(0)
    ax.set_thetamax(90)

    max_std = ref_std
    for model_name in best_models[target]:
        pred = test_predictions[(target, model_name)]
        max_std = max(max_std, np.std(pred, ddof=1))
    max_std *= 1.20

    ax.set_ylim(0, max_std)

    # Correlation contours.
    corr_ticks = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0])
    ax.set_thetagrids(
        np.degrees(np.arccos(corr_ticks)),
        labels=[f"{v:.2g}" for v in corr_ticks]
    )

    std_ticks = np.linspace(0, max_std, 6)
    ax.set_yticks(std_ticks)
    ax.set_yticklabels([f"{v:.2f}" for v in std_ticks], fontsize=9)

    # Reference observation.
    ax.scatter(
        0, ref_std,
        marker="*",
        s=180,
        color="black",
        label="Experimental reference",
        zorder=5
    )

    for model_name in best_models[target]:
        pred = test_predictions[(target, model_name)]
        corr = np.corrcoef(reference, pred)[0, 1]
        pred_std = np.std(pred, ddof=1)
        theta = np.arccos(np.clip(corr, -1, 1))

        # Standard Taylor diagram convention displays positive correlation.
        # Negative correlations are placed outside the 0-90 degree domain
        # and reported in the exported numerical table.
        if corr < 0:
            print(f"Negative correlation for {target}/{model_name}: {corr:.4f}; "
                  "not displayed in the 0-90 degree Taylor quadrant.")
            continue

        ax.scatter(
            theta,
            pred_std,
            s=75,
            marker=model_markers[model_name],
            edgecolor="black",
            linewidth=0.5,
            label=model_name
        )

    ax.set_title(
        f"Taylor Diagram - {format_label(target)} (Test Dataset)",
        fontsize=TITLE_FONT,
        fontweight="bold",
        pad=22
    )
    ax.set_ylabel("Standard deviation", fontsize=12, labelpad=30)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.02),
        fontsize=9,
        frameon=False
    )
    fig.tight_layout()
    save_figure(fig, f"Taylor_Diagram_{target}")


taylor_records = []
for target in targets:
    reference = Y_test[target].to_numpy(dtype=float)
    for model_name in best_models[target]:
        pred = test_predictions[(target, model_name)]
        taylor_records.append({
            "Target": target,
            "Model": model_name,
            "Experimental_SD": np.std(reference, ddof=1),
            "Predicted_SD": np.std(pred, ddof=1),
            "Pearson_Correlation": np.corrcoef(reference, pred)[0, 1]
        })
    plot_taylor_diagram(target)

taylor_df = pd.DataFrame(taylor_records)


# ============================================================
# 13. FEATURE IMPORTANCE FOR THE SELECTED MODEL
# Model-derived feature importance where available;
# permutation importance is the consistent fallback.
# ============================================================

feature_importance_frames = {}

for target in targets:
    selected_name = best_model_names[target]
    model = selected_models[target]

    if hasattr(model, "feature_importances_"):
        importance_values = np.asarray(model.feature_importances_, dtype=float)
        importance_method = "Model-derived feature_importances_"
    else:
        perm = permutation_importance(
            model,
            X_val,
            Y_val[target].to_numpy(),
            scoring="neg_root_mean_squared_error",
            n_repeats=30,
            random_state=SEED,
            n_jobs=-1
        )
        importance_values = np.maximum(perm.importances_mean, 0)
        importance_method = "Permutation importance (validation set)"

    if len(importance_values) != len(feature_names):
        raise ValueError(
            f"Feature importance length mismatch for {target}/{selected_name}."
        )

    fi = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    feature_importance_frames[target] = fi

    fig, ax = plt.subplots(
        figsize=(8, max(5.5, 0.36 * min(15, len(fi)) + 2)),
        dpi=FIGURE_DPI
    )
    plot_df = fi.head(15).iloc[::-1]

    bars = ax.barh(
        plot_df["Feature"],
        plot_df["Importance"],
        color=sns.color_palette("plasma", n_colors=len(plot_df)),
        edgecolor="black",
        linewidth=0.45,
        height=0.72
    )
    max_importance = float(plot_df["Importance"].max()) if len(plot_df) else 0.0
    # Give outside labels room while retaining inside labels for sufficiently
    # long bars. All values are shown to two decimal places.
    ax.set_xlim(0, max_importance * 1.24 if max_importance > 0 else 1.0)
    for bar, value in zip(bars, plot_df["Importance"]):
        width = float(bar.get_width())
        y_center = bar.get_y() + bar.get_height() / 2
        label = f"{value:.2f}"
        # Use inside placement only when the bar has enough horizontal space.
        if max_importance > 0 and width >= max_importance * 0.16:
            ax.text(
                width - max_importance * 0.015, y_center, label,
                ha="right", va="center", fontsize=13,
                fontweight="bold", color="white", clip_on=True
            )
        else:
            ax.text(
                width + max_importance * 0.015, y_center, label,
                ha="left", va="center", fontsize=13,
                fontweight="bold", color="black", clip_on=False
            )
    ax.set_xlabel("Feature importance", fontsize=AXIS_FONT)
    ax.set_ylabel("Features", fontsize=AXIS_FONT)
    ax.set_title(
        f"{target} Feature Importance\n{selected_name}",
        fontsize=TITLE_FONT,
        fontweight="bold"
    )
    ax.tick_params(axis="both", labelsize=14)
    style_axes(ax, "x")
    fig.tight_layout()
    save_figure(fig, f"Feature_Importance_{target}")

    print(f"{target} feature importance method: {importance_method}")


# ============================================================
# 14. PEARSON CORRELATION HEATMAPS
# (a) Numerical predictors + H2 + CO2
# (b) One-hot features versus H2 and CO2, vertical layout
#
# This is a descriptive correlation analysis on the complete
# available dataset, not a model-training step.
# ============================================================

correlation_numeric_data = pd.concat(
    [
        X_raw[numeric_predictors].reset_index(drop=True),
        Y.reset_index(drop=True)
    ],
    axis=1
).apply(pd.to_numeric, errors="coerce")

correlation_numeric_data = correlation_numeric_data.dropna(axis=0, how="any")
correlation_numeric_data = correlation_numeric_data.loc[
    :, correlation_numeric_data.nunique(dropna=True) > 1
]

normal_corr = correlation_numeric_data.corr(method="pearson")
normal_corr.index = [format_label(c) for c in normal_corr.index]
normal_corr.columns = [format_label(c) for c in normal_corr.columns]

fig_w = max(8, min(12, 0.8 * len(normal_corr) + 3))
fig_h = max(7, min(12, 0.7 * len(normal_corr) + 3))
fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=FIGURE_DPI)

sns.heatmap(
    normal_corr,
    ax=ax,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 16, "weight": "semibold"},
    linewidths=0.6,
    linecolor="white",
    square=True,
    cbar_kws={
        "label": "Pearson correlation coefficient",
        "shrink": 0.82
    }
)
ax.set_title("(a) Pearson Correlation Heatmap",
             fontsize=TITLE_FONT, fontweight="bold", pad=15)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=16)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=16)
ax.tick_params(length=0)
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=15)
cbar.set_label("Pearson correlation coefficient", fontsize=16)
fig.tight_layout()
save_figure(fig, "Figure_a_Normal_Pearson_Heatmap")

# One-hot encoded features are displayed in exactly TWO figures:
# one for Treatment and one for Chemical additives. All levels are retained.
onehot_corr_data = pd.concat(
    [X[onehot_columns].reset_index(drop=True), Y.reset_index(drop=True)],
    axis=1
).dropna()

valid_onehot = [
    c for c in onehot_columns
    if c in onehot_corr_data.columns
    and onehot_corr_data[c].nunique(dropna=True) > 1
]

if valid_onehot:
    onehot_corr = onehot_corr_data[valid_onehot + ["H2", "CO2"]].corr(method="pearson")
    onehot_heatmap = onehot_corr.loc[valid_onehot, ["H2", "CO2"]].copy()
    onehot_heatmap.index = [format_label(c) for c in onehot_heatmap.index]
    onehot_heatmap.columns = [format_label(c) for c in onehot_heatmap.columns]

    onehot_groups = {
        "Treatment": [c for c in valid_onehot if c.startswith("Treatment_")],
        "Chemical additives": [c for c in valid_onehot if c.startswith("Chemical additives_")]
    }

    for group_index, (group_name, group_columns) in enumerate(onehot_groups.items(), start=1):
        if not group_columns:
            print(f"No non-constant one-hot levels found for {group_name}; figure skipped.")
            continue

        group_data = onehot_corr.loc[group_columns, ["H2", "CO2"]].copy()
        group_data.index = [format_label(c) for c in group_data.index]
        group_data.columns = [format_label(c) for c in group_data.columns]

        # A single tall figure per category; height scales with the number of levels.
        fig_h = max(8.0, 0.48 * len(group_data) + 3.0)
        fig, ax = plt.subplots(figsize=(10.5, fig_h), dpi=FIGURE_DPI)
        sns.heatmap(
            group_data, ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
            annot=True, fmt=".2f",
            annot_kws={"size": 16, "weight": "semibold"},
            linewidths=0.75, linecolor="white", square=False,
            cbar_kws={"label": "Pearson correlation coefficient", "shrink": 0.9, "pad": 0.035}
        )
        ax.set_title(
            f"One-Hot Encoding Pearson Correlation: {group_name}",
            fontsize=TITLE_FONT, fontweight="bold", pad=20
        )
        ax.set_xlabel("Target variables", fontsize=AXIS_FONT, labelpad=12)
        ax.set_ylabel("Encoded categories", fontsize=AXIS_FONT, labelpad=12)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=19, fontweight="bold")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=15)
        ax.tick_params(length=0, pad=7)
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=16)
        cbar.set_label("Pearson correlation coefficient", fontsize=17, labelpad=12)
        fig.tight_layout(pad=2.0)
        safe_group = re.sub(r"[^A-Za-z0-9]+", "_", group_name).strip("_")
        save_figure(fig, f"Figure_b{group_index}_{safe_group}_OneHot_Pearson")
else:
    onehot_heatmap = pd.DataFrame()
    print("No non-constant one-hot columns available for one-hot heatmaps.")


# ============================================================
# 15. LEARNING CURVES: ONE FIGURE PER MODEL (6 FIGURES TOTAL)
#
# Each figure contains four curves:
#   H2 - Training RMSE       (blue, solid, circle)
#   H2 - Validation RMSE     (blue, dashed, x)
#   CO2 - Training RMSE      (orange, solid, circle)
#   CO2 - Validation RMSE    (orange, dashed, x)
#
# The model is fitted only on progressively larger subsets of
# X_train. RMSE is calculated on that fitting subset and on X_val.
# X_val is never used for fitting. X_test is never used to construct
# learning curves. The six algorithms retain their independently
# optimized H2 and CO2 estimators.
# ============================================================

learning_curve_records = []

learning_curve_colors = {
    "H2": "#0072B2",
    "CO2": "#D55E00"
}

# Use one reproducible nested subset sequence for every model and target.
learning_curve_rng = np.random.RandomState(SEED)
learning_curve_order = learning_curve_rng.permutation(len(X_train))

for model_name in best_models["H2"].keys():

    h2_train_rmse = []
    h2_val_rmse = []
    co2_train_rmse = []
    co2_val_rmse = []

    for pct in TRAINING_PERCENTAGES:
        n_samples = max(
            2,
            int(np.ceil(len(X_train) * pct / 100))
        )
        idx = learning_curve_order[:n_samples]
        X_subset = X_train.iloc[idx]

        # H2 model: fit only on the selected training subset.
        h2_model = clone(best_models["H2"][model_name])
        y_h2_subset = Y_train["H2"].to_numpy()[idx]
        h2_model.fit(X_subset, y_h2_subset)

        h2_pred_train = h2_model.predict(X_subset)
        h2_pred_val = h2_model.predict(X_val)

        h2_train_score = np.sqrt(
            mean_squared_error(y_h2_subset, h2_pred_train)
        )
        h2_val_score = np.sqrt(
            mean_squared_error(Y_val["H2"].to_numpy(), h2_pred_val)
        )

        # CO2 model: independently fit on the same selected rows.
        co2_model = clone(best_models["CO2"][model_name])
        y_co2_subset = Y_train["CO2"].to_numpy()[idx]
        co2_model.fit(X_subset, y_co2_subset)

        co2_pred_train = co2_model.predict(X_subset)
        co2_pred_val = co2_model.predict(X_val)

        co2_train_score = np.sqrt(
            mean_squared_error(y_co2_subset, co2_pred_train)
        )
        co2_val_score = np.sqrt(
            mean_squared_error(Y_val["CO2"].to_numpy(), co2_pred_val)
        )

        h2_train_rmse.append(h2_train_score)
        h2_val_rmse.append(h2_val_score)
        co2_train_rmse.append(co2_train_score)
        co2_val_rmse.append(co2_val_score)

        learning_curve_records.extend([
            {
                "Model": model_name,
                "Target": "H2",
                "Training_Percentage": pct,
                "Training_RMSE": h2_train_score,
                "Validation_RMSE": h2_val_score
            },
            {
                "Model": model_name,
                "Target": "CO2",
                "Training_Percentage": pct,
                "Training_RMSE": co2_train_score,
                "Validation_RMSE": co2_val_score
            }
        ])

    # One combined figure per algorithm, matching the supplied example.
    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=FIGURE_DPI,
        constrained_layout=True
    )

    ax.plot(
        TRAINING_PERCENTAGES,
        h2_train_rmse,
        color=learning_curve_colors["H2"],
        marker="o",
        linestyle="-",
        linewidth=2.8,
        markersize=8,
        label="H$_2$ - Training"
    )
    ax.plot(
        TRAINING_PERCENTAGES,
        h2_val_rmse,
        color=learning_curve_colors["H2"],
        marker="x",
        linestyle="--",
        linewidth=2.8,
        markersize=9,
        markeredgewidth=2.2,
        label="H$_2$ - Validation"
    )
    ax.plot(
        TRAINING_PERCENTAGES,
        co2_train_rmse,
        color=learning_curve_colors["CO2"],
        marker="o",
        linestyle="-",
        linewidth=2.8,
        markersize=8,
        label="CO$_2$ - Training"
    )
    ax.plot(
        TRAINING_PERCENTAGES,
        co2_val_rmse,
        color=learning_curve_colors["CO2"],
        marker="x",
        linestyle="--",
        linewidth=2.8,
        markersize=9,
        markeredgewidth=2.2,
        label="CO$_2$ - Validation"
    )

    style_axes(ax)

    ax.set_xlabel(
        "Training Set Size (%)",
        fontsize=22,
        fontweight="semibold",
        labelpad=12
    )
    ax.set_ylabel(
        "RMSE",
        fontsize=22,
        fontweight="semibold",
        labelpad=12
    )
    ax.set_xticks(TRAINING_PERCENTAGES)
    ax.set_xticklabels(
        [f"{v}%" for v in TRAINING_PERCENTAGES],
        fontsize=19
    )
    ax.tick_params(axis="y", labelsize=19, pad=8)

    ax.set_title(
        f"Learning Curve - {model_name}",
        fontsize=24,
        fontweight="semibold",
        pad=16
    )

    # Matplotlib selects the least-obstructive location from the plotted data.
    ax.legend(
        loc="best",
        frameon=False,
        fontsize=17,
        handlelength=2.4,
        labelspacing=0.7,
        borderaxespad=0.7
    )

    # Explicit axis rule was applied above: black spines, no gridlines.
    save_figure(fig, f"LearningCurve_RMSE_{model_name.replace(' ', '_')}")

learning_curve_df = pd.DataFrame(learning_curve_records)


# ============================================================
# 16. SHAP ANALYSIS FOR ALL SIX MODELS AND BOTH TARGETS
# SHAP explanations are based only on the training dataset.
# A deterministic subset is used to keep model-agnostic explainers
# computationally practical. Tree models use TreeExplainer.
# ============================================================

shap_summary_records = []
SHAP_MAX_EXPLAIN = 200
SHAP_BACKGROUND_SIZE = 80
TREE_MODEL_NAMES = {"XGBoost", "Random Forest", "LightGBM", "CatBoost"}

for target in targets:
    print("\n" + "#" * 76)
    print(f"SHAP ANALYSIS FOR TARGET: {target}")
    print("#" * 76)

    for model_name, model in best_models[target].items():
        print(f"\nSHAP: {target} | {model_name}")

        # Deterministic, representative subset from training data only.
        n_explain = min(SHAP_MAX_EXPLAIN, len(X_train))
        X_shap = X_train.sample(
            n=n_explain,
            random_state=SEED
        ).copy()
        X_background = X_train.sample(
            n=min(SHAP_BACKGROUND_SIZE, len(X_train)),
            random_state=SEED
        ).copy()

        try:
            if model_name in TREE_MODEL_NAMES:
                explainer = shap.TreeExplainer(model)
                shap_values_obj = explainer(X_shap)
            else:
                explainer = shap.Explainer(model.predict, X_background)
                shap_values_obj = explainer(
                    X_shap,
                    max_evals=10 * X_train.shape[1] + 1
                )
        except Exception as exc:
            print(f"Primary SHAP explainer failed for {target}/{model_name}: {exc}")
            # General model-agnostic fallback for compatibility across SHAP versions.
            explainer = shap.Explainer(model.predict, X_background)
            shap_values_obj = explainer(
                X_shap,
                max_evals=10 * X_train.shape[1] + 1
            )

        shap_values = np.asarray(shap_values_obj.values)
        if shap_values.ndim == 3:
            # Single-target estimators should return 2-D values; handle
            # compatibility output dimensions defensively.
            if shap_values.shape[-1] == 1:
                shap_values = shap_values[:, :, 0]
            else:
                raise ValueError(
                    f"Unexpected multi-output SHAP shape for {target}/{model_name}: "
                    f"{shap_values.shape}"
                )
        if shap_values.ndim != 2:
            raise ValueError(
                f"Unexpected SHAP array shape for {target}/{model_name}: "
                f"{shap_values.shape}"
            )

        shap_df = pd.DataFrame(
            shap_values,
            columns=feature_names,
            index=X_shap.index
        )
        mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False)
        shap_importance_df = mean_abs_shap.rename(
            "Mean_Absolute_SHAP"
        ).reset_index()
        shap_importance_df.columns = ["Feature", "Mean_Absolute_SHAP"]
        shap_importance_df["Target"] = target
        shap_importance_df["Model"] = model_name
        shap_summary_records.append(shap_importance_df)

        safe_model = model_name.replace(" ", "_")
        prefix = f"SHAP_{target}_{safe_model}"

        # 1. Waterfall plot for the first explained training observation.
        fig = plt.figure(figsize=(11, 9), dpi=FIGURE_DPI)
        shap.plots.waterfall(
            shap_values_obj[0],
            max_display=min(15, len(feature_names)),
            show=False
        )
        plt.title(
            f"SHAP Waterfall - {target} ({model_name})",
            fontsize=TITLE_FONT,
            fontweight="bold"
        )
        enlarge_shap_plot_fonts(fig, tick_size=17, axis_size=22, title_size=25)
        plt.tight_layout(pad=2.0)
        save_figure(fig, f"{prefix}_Waterfall")

        # 2. Beeswarm summary plot.
        plt.figure(figsize=(10.5, 9), dpi=FIGURE_DPI)
        shap.summary_plot(
            shap_values,
            X_shap,
            show=False,
            plot_size=(10.5, 9),
            max_display=min(15, len(feature_names))
        )
        fig = plt.gcf()
        plt.title(
            f"SHAP Beeswarm - {target} ({model_name})",
            fontsize=TITLE_FONT,
            fontweight="bold"
        )
        plt.xlabel("SHAP value (impact on model output)", fontsize=AXIS_FONT, labelpad=10)
        enlarge_shap_plot_fonts(fig, tick_size=18, axis_size=23, title_size=26)
        plt.tight_layout(pad=2.0)
        save_figure(fig, f"{prefix}_Beeswarm")

        # 3. Global SHAP feature-importance bar plot.
        plt.figure(figsize=(10.5, 9), dpi=FIGURE_DPI)
        shap.summary_plot(
            shap_values,
            X_shap,
            plot_type="bar",
            show=False,
            plot_size=(10.5, 9),
            max_display=min(15, len(feature_names))
        )
        fig = plt.gcf()
        plt.title(
            f"SHAP Feature Importance - {target} ({model_name})",
            fontsize=TITLE_FONT,
            fontweight="bold"
        )
        plt.xlabel("Mean |SHAP value|", fontsize=AXIS_FONT, labelpad=10)
        enlarge_shap_plot_fonts(fig, tick_size=18, axis_size=23, title_size=26)
        plt.tight_layout(pad=2.0)
        save_figure(fig, f"{prefix}_FeatureImportance")

        # 4. Standard SHAP violin summary plot.
        plt.figure(figsize=(10.5, 9), dpi=FIGURE_DPI)
        shap.summary_plot(
            shap_values,
            X_shap,
            plot_type="violin",
            show=False,
            plot_size=(10.5, 9),
            max_display=min(15, len(feature_names))
        )
        fig = plt.gcf()
        plt.title(
            f"SHAP Violin Summary - {target} ({model_name})",
            fontsize=TITLE_FONT,
            fontweight="bold"
        )
        plt.xlabel("SHAP value (impact on model output)", fontsize=AXIS_FONT, labelpad=10)
        enlarge_shap_plot_fonts(fig, tick_size=18, axis_size=23, title_size=26)
        plt.tight_layout(pad=2.0)
        save_figure(fig, f"{prefix}_ViolinSummary")

        # 5. Hierarchical clustering of standardized SHAP profiles.
        cluster_features = mean_abs_shap.index.tolist()
        cluster_matrix = shap_df[cluster_features].to_numpy(dtype=float).T
        row_means = cluster_matrix.mean(axis=1, keepdims=True)
        row_stds = cluster_matrix.std(axis=1, keepdims=True)
        row_stds[row_stds == 0] = 1.0
        cluster_scaled = (cluster_matrix - row_means) / row_stds

        if cluster_scaled.shape[0] >= 2:
            distances = pdist(cluster_scaled, metric="euclidean")
            linkage_matrix = linkage(
                distances,
                method="average",
                optimal_ordering=True
            )
            fig, ax = plt.subplots(
                figsize=(11, max(7.5, 0.52 * len(cluster_features) + 2.5)),
                dpi=FIGURE_DPI
            )
            dendrogram(
                linkage_matrix,
                labels=cluster_features,
                orientation="right",
                leaf_font_size=15,
                ax=ax
            )
            ax.set_xlabel(
                "Euclidean distance (standardized SHAP profiles)",
                fontsize=12
            )
            ax.set_ylabel("Features", fontsize=15)
            ax.set_title(
                f"SHAP Feature Clustering - {target} ({model_name})",
                fontsize=TITLE_FONT,
                fontweight="bold"
            )
            style_axes(ax, "x")
            ax.tick_params(axis="y", labelsize=16, pad=7)
            ax.set_xlabel("Euclidean distance (standardized SHAP profiles)", fontsize=22, labelpad=10)
            ax.set_ylabel("Features", fontsize=22, labelpad=10)
            fig.tight_layout(pad=2.0)
            save_figure(fig, f"{prefix}_Clustering")

        # 6. Comparative violin distributions for the top 15 features.
        top_features = mean_abs_shap.head(15).index.tolist()
        shap_long = shap_df[top_features].melt(
            var_name="Feature",
            value_name="SHAP_Value"
        )
        violin_order = mean_abs_shap.loc[top_features].sort_values().index.tolist()
        fig, ax = plt.subplots(
            figsize=(11, max(8.5, 0.58 * len(violin_order) + 2.5)),
            dpi=FIGURE_DPI
        )
        sns.violinplot(
            data=shap_long,
            x="SHAP_Value",
            y="Feature",
            order=violin_order,
            inner="quartile",
            cut=0,
            linewidth=1,
            color="skyblue",
            ax=ax
        )
        ax.axvline(0, color="black", linestyle="--", linewidth=1.2)
        ax.set_xlabel("SHAP value", fontsize=AXIS_FONT)
        ax.set_ylabel("Feature", fontsize=AXIS_FONT)
        ax.set_title(
            f"SHAP Violin Distributions - {target} ({model_name})",
            fontsize=TITLE_FONT,
            fontweight="bold"
        )
        ax.tick_params(axis="both", labelsize=18, pad=7)
        style_axes(ax, "x")
        ax.tick_params(axis="y", labelsize=18, pad=8)
        fig.tight_layout(pad=2.0)
        save_figure(fig, f"{prefix}_ViolinDistributions")

        # 7. Dependence plot for the most influential feature.
        top_feature = mean_abs_shap.index[0]
        plt.figure(figsize=(7, 6), dpi=FIGURE_DPI)
        shap.dependence_plot(
            top_feature,
            shap_values,
            X_shap,
            show=False,
            interaction_index="auto"
        )
        fig = plt.gcf()
        ax = plt.gca()
        ax.set_title(
            f"SHAP Dependence - {top_feature} ({target}, {model_name})",
            fontsize=TITLE_FONT,
            fontweight="bold"
        )
        ax.set_xlabel(str(top_feature), fontsize=AXIS_FONT)
        ax.set_ylabel("SHAP value", fontsize=AXIS_FONT)
        ax.tick_params(axis="both", labelsize=19, pad=7)
        enlarge_shap_plot_fonts(fig, tick_size=19, axis_size=23, title_size=25)
        fig.tight_layout(pad=2.0)
        save_figure(fig, f"{prefix}_Dependence")

shap_importance_all = pd.concat(shap_summary_records, ignore_index=True)


# ============================================================
# 17. EXPORT ALL ANALYSIS DATA TO EXCEL
# ============================================================

final_excel = os.path.join(OUTPUT_DIR, "ML_Complete_Analysis_Results.xlsx")

with pd.ExcelWriter(final_excel, engine="openpyxl") as writer:
    performance_df.to_excel(writer, sheet_name="Model_Metrics", index=False)
    optimization_df.to_excel(writer, sheet_name="Bayesian_Tuning", index=False)
    fit_df.to_excel(writer, sheet_name="Train_Test_Fit", index=False)
    taylor_df.to_excel(writer, sheet_name="Taylor_Diagram_Data", index=False)
    learning_curve_df.to_excel(writer, sheet_name="Learning_Curves", index=False)
    shap_importance_all.to_excel(writer, sheet_name="SHAP_Importance", index=False)

    normal_corr.to_excel(writer, sheet_name="Pearson_Numeric")

    if not onehot_heatmap.empty:
        onehot_heatmap.to_excel(writer, sheet_name="Pearson_OneHot")

    for target in targets:
        feature_importance_frames[target].to_excel(
            writer,
            sheet_name=f"Feature_Importance_{target}",
            index=False
        )

    for sheet_name, frame in prediction_sheets.items():
        safe_sheet = re.sub(r"[\[\]\*:/\\?]", "_", sheet_name)[:31]
        frame.to_excel(writer, sheet_name=safe_sheet, index=False)


# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 76)
print("ANALYSIS COMPLETED")
print("=" * 76)

for target in targets:
    selected_row = performance_df[
        (performance_df["Target"] == target)
        & (performance_df["Model"] == best_model_names[target])
    ].iloc[0]
    print(
        f"{target}: selected model = {best_model_names[target]} "
        f"(validation RMSE = {selected_row['Validation_RMSE']:.6f})"
    )

print("\nMain Excel:", main_excel)
print("Complete analysis Excel:", final_excel)
print("Figures and workbooks saved in:", OUTPUT_DIR)
print("Optimization design: independent H2 and CO2 optimization")
print("Optimization runs:", len(targets) * 6)
print("Figure format: TIFF + PNG")
print("TIFF resolution:", SAVE_DPI, "dpi")
print("\nAll requested analysis sections have finished.")
