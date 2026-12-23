# ============================================================
# INTEGRATED MACHINE-LEARNING ANALYSIS
# Dark fermentation of C. vulgaris hydrolysate
#
# Targets are optimized and evaluated independently:
# H2 and CO2.
#
# Methods covered:
# - Approx. 70:15:15 group-disjoint train/validation/test split
# - Group IDs: Conc CVH + Treatment + Chemical additives (all times kept together)
# - Bayesian optimization: 20 iterations, 3-fold GroupKFold CV
# - XGBoost, Random Forest, SVR, k-NN, LightGBM, CatBoost
# - Parity plots with 1:1 line, regression line, 95% prediction interval
# - Residual histograms with KDE
# - Signed test-set error distributions for all six models (violin + boxplots)
# - Group-based RMSE and R² learning curves (20-100% of training groups)
# - Train/test R2 and RMSE
# - Test-set Taylor diagrams
# - Test-set R2, MSE, MAE, RMSE comparisons
# - Model-derived feature importance
# - Pearson correlation heatmaps (numeric and one-hot)
# - SHAP waterfall, beeswarm, violin, clustering and dependence plots
#   for ALL six models and BOTH targets
# - Consistent black axis spines; no gridlines on Cartesian figures
# - Visible outward major tick marks on every plotted axis and colorbar
#
# IMPORTANT:
# H2 and CO2 are optimized independently (12 optimization runs).
# Model selection uses VALIDATION RMSE only, separately per target.
# The TEST set is reserved for final evaluation on held-out conditions.
# Group IDs and test-only categories are never model predictors.
# ============================================================

import os
import argparse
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
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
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

# Full model-training libraries are imported after the split-only exit.


# ============================================================
# 0. GLOBAL SETTINGS
# ============================================================

SEED = 1
N_ITER = 20
CV_FOLDS = 3
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15
# Primary experimental recipe defines a conservative group.
# Do not include Time, H2, or CO2: all profiles and times under the
# same nominal recipe must stay together, even when TS or VS differ.
GROUP_COLUMNS = ["Conc CVH", "Treatment", "Chemical additives"]
# To group distinct static-input profiles instead, include VS and TS
# explicitly ONLY when experimental design supports independent runs.
TRAINING_PERCENTAGES = [20, 40, 60, 80, 100]

OUTPUT_DIR = (
    r"E:\Document 2025\Yuan Ze University Taiwan S2"
    r"\Prepare publication\9th ML-Biohydrogen\Coding\Plots\Group_Testing"
)

DEFAULT_DATA_PATH = (
    r"e:\Document 2025\Yuan Ze University Taiwan S2"
    r"\Prepare publication\9th ML-Biohydrogen"
    r"\biohydrogen_ml_github\biohydrogen_ml_github"
    r"\data\Rawdata.xlsx"
)

# Prefer original, ungrouped Rawdata.xlsx next to this script or in the
# working directory. Otherwise use the original Windows data folder.
if "__file__" in globals():
    local_raw_data = Path(__file__).resolve().parent / "Rawdata.xlsx"
else:
    local_raw_data = Path.cwd() / "Rawdata.xlsx"
DATA_PATH = next(
    (candidate for candidate in [local_raw_data,
      Path.cwd() / "Rawdata.xlsx", Path(DEFAULT_DATA_PATH)] if candidate.is_file()),
    Path(DEFAULT_DATA_PATH)
)

# Optional CLI settings for reproducible splitting without running all models.
# Example: python this_script.py --split-only --data Rawdata.xlsx --output-dir Plots/Group_Testing
parser = argparse.ArgumentParser(description="Group-based machine learning for H2 and CO2")
parser.add_argument("--data", type=Path, default=DATA_PATH, help="Original Rawdata.xlsx")
parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_DIR), help="Output directory")
parser.add_argument("--split-only", action="store_true", help="Export group splitting results and stop before training")
args, _ = parser.parse_known_args() if __name__ == "__main__" else parser.parse_known_args([])
DATA_PATH = args.data
OUTPUT_DIR = args.output_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

FIGURE_DPI = 170
SAVE_DPI = 600
FIGURE_SIZE = (7, 6)

AXIS_FONT = 23
TICK_FONT = 20
TITLE_FONT = 26
LEGEND_FONT = 18
TICK_MARK_LENGTH = 7     # points
TICK_MARK_WIDTH = 1.3    # points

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
    "axes.labelweight": "bold",
    "mathtext.default": "bf",
    "xtick.labelsize": TICK_FONT,
    "ytick.labelsize": TICK_FONT
})

sns.set_style("white")

# Apply AFTER the seaborn theme (white can suppress tick marks).
plt.rcParams.update({
    "xtick.bottom": True,
    "ytick.left": True,
    "xtick.top": False,
    "ytick.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": TICK_MARK_LENGTH,
    "ytick.major.size": TICK_MARK_LENGTH,
    "xtick.major.width": TICK_MARK_WIDTH,
    "ytick.major.width": TICK_MARK_WIDTH,
    "xtick.color": "black",
    "ytick.color": "black",
})


def ensure_tick_marks(fig):
    """Restore visible major tick marks on every meaningful axis.

    Third-party plots (seaborn, SHAP, scipy dendrograms) can suppress
    tick marks or set their length to zero. Apply this at figure level
    after the plotting library has finished. Preserve tick locations,
    tick labels and their sides, including polar axes, colorbars and
    secondary/twin axes. Do not invent ticks on unused colorbar axes.
    """
    for ax in fig.axes:
        if not ax.get_visible() or not ax.axison:
            continue
        for name, axis, first_side, second_side in (
            ("x", ax.xaxis, "bottom", "top"),
            ("y", ax.yaxis, "left", "right"),
        ):
            if not axis.get_visible() or len(axis.get_majorticklocs()) == 0:
                continue
            ticks = axis.get_major_ticks()
            if not ticks:
                continue

            # Follow labeled sides, including SHAP's top twin axes and
            # the scale side of vertical/horizontal colorbars. When no
            # labels are drawn, preserve the existing tick side or fall
            # back to the axis label position.
            first = any(tick.label1.get_visible() for tick in ticks)
            second = any(tick.label2.get_visible() for tick in ticks)
            if not (first or second):
                first = any(tick.tick1line.get_visible() for tick in ticks)
                second = any(tick.tick2line.get_visible() for tick in ticks)
            if not (first or second):
                second = axis.get_label_position() == second_side
                first = not second

            # In polar coordinates, the angular tick1 marks are at
            # the inner radius (the origin), while tick2 marks lie on
            # the outer arc next to the correlation labels.
            if ax.name == "polar" and name == "x":
                first, second = False, True

            ax.tick_params(
                axis=name, which="major",
                direction="out",
                length=TICK_MARK_LENGTH, width=TICK_MARK_WIDTH,
                color="black",
                **{first_side: first, second_side: second},
            )


def bold_axis_text(fig):
    """Make every x/y-axis label, tick label and colorbar label bold."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_fontweight("bold")
            axis.get_offset_text().set_fontweight("bold")
            # Cover both sides of each axis, including secondary axes,
            # polar axes, scientific notation and SHAP colorbars.
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                tick.label1.set_fontweight("bold")
                tick.label2.set_fontweight("bold")


def prepare_figure_layout(fig, **kwargs):
    """Apply tick marks and bold typography before calculating the layout."""
    ensure_tick_marks(fig)
    bold_axis_text(fig)
    fig.tight_layout(**kwargs)


def save_figure(fig, filename):
    """Save publication-quality TIFF and convenient PNG copies."""
    # Final figure-wide guard before BOTH exports, including figures
    # using constrained layout and plots created by third-party libraries.
    ensure_tick_marks(fig)
    bold_axis_text(fig)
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
        length=TICK_MARK_LENGTH,
        width=TICK_MARK_WIDTH,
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

# Always use only the original six predictors and two measured responses.
# Group_ID, Split and fold membership are constructed below, not read as inputs.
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

# Convert numeric predictors. The supplied dataset is complete.
# Reject missing/non-finite values below rather than impute before GroupKFold;
# any future imputation must be fitted inside each CV training fold.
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

# Prevent leakage from an imputer fitted outside a CV training fold.
# This dataset contains no missing numeric predictors. Stop explicitly if a
# future input file does, instead of silently deleting/imputing observations.
finite_numeric = np.isfinite(X_raw[numeric_predictors].to_numpy(dtype=float))
if not finite_numeric.all():
    bad_rows = (np.flatnonzero(~finite_numeric.all(axis=1)) + 2).tolist()
    raise ValueError(
        "Missing/non-finite numeric predictors at Excel row(s): "
        f"{bad_rows}. Check the data or fit an imputation pipeline inside each CV fold."
    )


# ============================================================
# 3. GROUP-DISJOINT TRAIN / VALIDATION / TEST SPLIT
# ============================================================

# Derive reproducible condition IDs from predictors only. Group all rows
# with the same nominal fermentation recipe, regardless of fermentation time.
# Use stable first-occurrence numbering; IDs are metadata, not features.
group_number = X_raw.groupby(GROUP_COLUMNS, sort=False, dropna=False).ngroup()
group_ids = np.array([f"G{int(n) + 1:03d}" for n in group_number])
n_total_groups = len(np.unique(group_ids))
if not 0 < TEST_SIZE < 1 or not 0 < VALIDATION_SIZE < 1:
    raise ValueError("TEST_SIZE and VALIDATION_SIZE must be between 0 and 1.")

# Round to whole groups based on the TOTAL number of conditions. Actual row
# proportions can differ because some conditions contain multiple profiles.
n_test_groups = max(1, int(round(n_total_groups * TEST_SIZE)))
n_val_groups = max(1, int(round(n_total_groups * VALIDATION_SIZE)))
if n_total_groups - n_test_groups - n_val_groups < CV_FOLDS:
    raise ValueError("Not enough independent training groups for GroupKFold.")

# Stage 1: hold out entire test conditions.
outer_split = GroupShuffleSplit(
    n_splits=1, test_size=n_test_groups, random_state=SEED
)
train_val_idx, test_idx = next(outer_split.split(X_raw, groups=group_ids))

# Stage 2: hold out validation conditions from the remaining groups.
inner_split = GroupShuffleSplit(
    n_splits=1, test_size=n_val_groups, random_state=SEED
)
train_local, val_local = next(
    inner_split.split(X_raw.iloc[train_val_idx], groups=group_ids[train_val_idx])
)
train_idx = train_val_idx[train_local]
val_idx = train_val_idx[val_local]


# Retain the original Excel row IDs for auditable predictions and splits.
train_excel_rows = train_idx + 2
val_excel_rows = val_idx + 2
test_excel_rows = test_idx + 2
groups_train = group_ids[train_idx]
groups_val = group_ids[val_idx]
groups_test = group_ids[test_idx]

split_group_sets = [set(groups_train), set(groups_val), set(groups_test)]
assert not (split_group_sets[0] & split_group_sets[1]), "Train-validation group leakage."
assert not (split_group_sets[0] & split_group_sets[2]), "Train-test group leakage."
assert not (split_group_sets[1] & split_group_sets[2]), "Validation-test group leakage."
assert len(np.unique(np.concatenate([train_idx, val_idx, test_idx]))) == len(X_raw)
assert sum(map(len, [train_idx, val_idx, test_idx])) == len(X_raw)

raw_train = X_raw.iloc[train_idx].reset_index(drop=True)
raw_val = X_raw.iloc[val_idx].reset_index(drop=True)
raw_test = X_raw.iloc[test_idx].reset_index(drop=True)
Y_train = Y.iloc[train_idx].reset_index(drop=True)
Y_val = Y.iloc[val_idx].reset_index(drop=True)
Y_test = Y.iloc[test_idx].reset_index(drop=True)

# Learn the model's one-hot schema from training data only. Unseen categories
# in holdout groups are encoded as all-zero for that categorical variable,
# not as an invented category or as a feature learned from the test set.
categorical_predictors = ["Treatment", "Chemical additives"]
X_train = pd.get_dummies(raw_train, columns=categorical_predictors, dtype=int)
feature_names = X_train.columns.tolist()

def encode_holdout(frame):
    return pd.get_dummies(
        frame, columns=categorical_predictors, dtype=int
    ).reindex(columns=feature_names, fill_value=0)

X_val = encode_holdout(raw_val)
X_test = encode_holdout(raw_test)

# A separate FULL-data one-hot matrix is only for descriptive Pearson
# correlation heatmaps, never for model fitting/selection or SHAP.
X_descriptive = pd.get_dummies(
    X_raw, columns=categorical_predictors, dtype=int
)
onehot_columns = [
    c for c in X_descriptive.columns
    if c.startswith("Treatment_") or c.startswith("Chemical additives_")
]

# Audit any categories absent from the training set. A model cannot learn a
# separate effect for a level that has never appeared in training.
unseen_records = []
for split_name, frame in [("Validation", raw_val), ("Testing", raw_test)]:
    for col in categorical_predictors:
        unseen = sorted(set(frame[col]) - set(raw_train[col]))
        for level in unseen:
            unseen_records.append({
                "Split": split_name,
                "Predictor": col,
                "Unseen_Level": level,
                "Observations": int(frame[col].eq(level).sum())
            })
        if unseen:
            print(f"Unseen {split_name} {col} levels (all-zero encoding): {unseen}")
unseen_categories_df = pd.DataFrame(
    unseen_records, columns=["Split", "Predictor", "Unseen_Level", "Observations"]
)

# Precompute exactly the same group-disjoint CV folds for every algorithm
# and both targets. These indices refer ONLY to X_train / Y_train.
group_cv = GroupKFold(n_splits=CV_FOLDS)
group_cv_splits = list(group_cv.split(X_train, groups=groups_train))
cv_fold_by_row = np.full(len(X_train), -1, dtype=int)
for fold, (fit_idx, check_idx) in enumerate(group_cv_splits, start=1):
    assert not set(groups_train[fit_idx]) & set(groups_train[check_idx])
    assert np.all(cv_fold_by_row[check_idx] == -1)
    cv_fold_by_row[check_idx] = fold
    print(f"GroupKFold {fold}: "
          f"{len(set(groups_train[fit_idx]))} fitting groups, "
          f"{len(set(groups_train[check_idx]))} held-out groups")
assert np.all(cv_fold_by_row > 0)

# Split and CV metadata for reproducibility. Do not add group or fold IDs
# to X_train/X_val/X_test.
split_labels = np.full(len(X_raw), "", dtype=object)
split_labels[train_idx] = "Training"
split_labels[val_idx] = "Validation"
split_labels[test_idx] = "Testing"
split_assignments = X_raw.copy()
split_assignments.insert(0, "Excel_Row", np.arange(2, len(X_raw) + 2))
split_assignments.insert(1, "Group_ID", group_ids)
split_assignments.insert(2, "Split", split_labels)

group_summary = (
    split_assignments.groupby(
        ["Group_ID", "Split"] + GROUP_COLUMNS, sort=False, dropna=False
    )
    .agg(Observations=("Time", "size"),
         Unique_Timepoints=("Time", "nunique"))
    .reset_index()
)
cv_assignments = pd.DataFrame({
    "Excel_Row": train_excel_rows,
    "Group_ID": groups_train,
    "CV_Validation_Fold": cv_fold_by_row
})
assert cv_assignments.groupby("Group_ID")["CV_Validation_Fold"].nunique().eq(1).all()

split_summary = pd.DataFrame([
    {"Split": name, "Groups": len(set(group_arr)), "Observations": len(group_arr),
     "Group_Percentage": 100 * len(set(group_arr)) / n_total_groups,
     "Observation_Percentage": 100 * len(group_arr) / len(X_raw)}
    for name, group_arr in [
        ("Training", groups_train), ("Validation", groups_val), ("Testing", groups_test)
    ]
])

def write_group_audit(writer):
    """Export the held-out split and CV membership without modifying features."""
    split_summary.to_excel(writer, sheet_name="Group_Split_Summary", index=False)
    group_summary.to_excel(writer, sheet_name="Experimental_Groups", index=False)
    split_assignments.to_excel(writer, sheet_name="Group_Split_Assignments", index=False)
    cv_assignments.to_excel(writer, sheet_name="Group_CV_Folds", index=False)
    unseen_categories_df.to_excel(writer, sheet_name="Unseen_Categories", index=False)

print("\n" + "=" * 72)
print("GROUP-DISJOINT DATA SPLITTING")
print("=" * 72)
print("Group columns:", GROUP_COLUMNS)
print("Unique conditions:", n_total_groups)
print("Complete observations:", len(X_raw))
print("Rows excluded during cleaning:", original_observation_count - len(X_raw))
print("Training-encoded feature count:", len(feature_names))
print(split_summary.to_string(index=False))
print("All train/validation/test group intersections are empty.")
print("All GroupKFold fitting/validation group intersections are empty.")


# ============================================================
# 3b. EXPORT GROUP SPLITTING RESULTS BEFORE ANY MODEL TRAINING
# ============================================================

# All original measurements (including BOTH targets) are preserved in
# source-row order; group and CV membership are derived by Python.
grouped_data = data.copy()
grouped_data.insert(0, "Excel_Row", np.arange(2, len(data) + 2))
grouped_data["Group_ID"] = group_ids
grouped_data["Split"] = split_labels
fold_column = pd.array([pd.NA] * len(data), dtype="Int64")
fold_column[train_idx] = cv_fold_by_row
grouped_data["CV_Validation_Fold"] = fold_column

split_protocol = pd.DataFrame({
    "Setting": ["Source filename", "Group columns", "Split method", "Random seed",
                "Requested test fraction", "Requested validation fraction",
                "CV method", "CV folds", "Group ID policy",
                "Target handling", "CV fold convention", "Observation policy"],
    "Value": [Path(DATA_PATH).name, " + ".join(GROUP_COLUMNS),
              "Two-stage GroupShuffleSplit", SEED, TEST_SIZE, VALIDATION_SIZE,
              "GroupKFold on training groups only", CV_FOLDS,
              "First occurrence of each experimental recipe",
              "Identical partitions for H2 and CO2; separate target models",
              "Fold number identifies held-out CV fold; blank for validation/testing",
              "All original observations retained"]
})

group_split_excel = os.path.join(OUTPUT_DIR, "Group_Splitting_Results.xlsx")

def export_group_splitting_results():
    """Write the actual Python-generated split before training or optimization."""
    from openpyxl.styles import Alignment, Font, PatternFill
    with pd.ExcelWriter(group_split_excel, engine="openpyxl") as writer:
        split_summary.to_excel(writer, sheet_name="Group_Split_Summary", index=False)
        grouped_data.to_excel(writer, sheet_name="Grouped_Data", index=False)
        for split_name, indices in [("Training", train_idx), ("Validation", val_idx), ("Testing", test_idx)]:
            grouped_data.iloc[indices].to_excel(writer, sheet_name=split_name, index=False)
        group_summary.to_excel(writer, sheet_name="Experimental_Groups", index=False)
        cv_assignments.to_excel(writer, sheet_name="Group_CV_Folds", index=False)
        unseen_categories_df.to_excel(writer, sheet_name="Unseen_Categories", index=False)
        split_protocol.to_excel(writer, sheet_name="Split_Protocol", index=False)
        # Flat, machine-readable tables: keep one observation per row.
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            sheet.sheet_view.showGridLines = False
            for cell in sheet[1]:
                cell.font = Font(name="Calibri", bold=True, color="FFFFFF", size=10)
                cell.fill = PatternFill("solid", fgColor="233B50")
                cell.alignment = Alignment(horizontal="center", vertical="center")
            for col in sheet.columns:
                header = str(col[0].value)
                width = max(len(header)+3, min(76, max(len(str(c.value or "")) for c in col)+2))
                sheet.column_dimensions[col[0].column_letter].width = width
            sheet.row_dimensions[1].height = 20
            if sheet.title == "Group_Split_Summary":
                for row in sheet.iter_rows(min_row=2, min_col=4, max_col=5):
                    for cell in row:
                        cell.number_format = "0.00"
        # All cells are fixed snapshots of the grouping computed by Python.
        writer.book.calculation.calcMode = "autoNoTable"
        writer.book.calculation.iterate = True
        writer.book.calculation.iterateCount = 100
        writer.book.calculation.iterateDelta = 0.001

export_group_splitting_results()
print(f"Group splitting results saved: {group_split_excel}")

if args.split_only:
    print("Split-only run complete; no models trained.")
    raise SystemExit(0)


from skopt import BayesSearchCV
from skopt.space import Integer, Real, Categorical

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

import shap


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
            cv=group_cv_splits,  # Precomputed GroupKFold indices; identical for every model.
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

        train_predictions[(target, model_name)] = pred_train
        validation_predictions[(target, model_name)] = pred_val

        train_m = calculate_metrics(y_train, pred_train)
        val_m = calculate_metrics(y_val, pred_val)

        performance_records.append({
            "Target": target,
            "Model": model_name,
            **{f"Train_{k}": v for k, v in train_m.items()},
            **{f"Validation_{k}": v for k, v in val_m.items()}
        })

        optimization_records.append({
            "Target": target,
            "Model": model_name,
            "CV_Folds": CV_FOLDS,
            "CV_Scheme": "GroupKFold",
            "Training_Groups": len(set(groups_train)),
            "Bayesian_Iterations": N_ITER,
            "CV_Fits": N_ITER * CV_FOLDS,
            "Optimization_Time_s": elapsed,
            "Best_CV_RMSE": -optimizer.best_score_,
            "Best_Parameters": str(optimizer.best_params_)
        })

        print(f"Best CV RMSE: {-optimizer.best_score_:.6f}")
        print(f"Validation RMSE: {val_m['RMSE']:.6f}")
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
         "Validation_MSE", "Validation_RMSE"]
    ].to_string(index=False))


# ============================================================
# 6b. FINAL GROUP-HELD-OUT TEST EVALUATION (AFTER MODEL SELECTION)
# ============================================================

# Neither hyperparameter tuning nor selection above accessed test outcomes.
# Evaluate all locked models for comparative reporting, not to reselect one.
test_records = []
for target in targets:
    y_test = Y_test[target].to_numpy()
    print(f"\nFINAL GROUP TEST RESULTS - {target}")
    for model_name, fitted_model in best_models[target].items():
        pred_test = fitted_model.predict(X_test)
        test_predictions[(target, model_name)] = pred_test
        test_m = calculate_metrics(y_test, pred_test)
        test_records.append({
            "Target": target,
            "Model": model_name,
            **{f"Test_{k}": v for k, v in test_m.items()}
        })
        print(f"{model_name}: Test RMSE = {test_m['RMSE']:.6f}")

performance_df = performance_df.merge(
    pd.DataFrame(test_records), on=["Target", "Model"],
    how="left", validate="one_to_one"
)


# ============================================================
# 7. EXPORT PREDICTIONS AND MODEL PERFORMANCE
# ============================================================

prediction_sheets = {}

for target in targets:
    for model_name in best_models[target]:
        pred = test_predictions[(target, model_name)]
        prediction_sheets[f"{target}_{model_name}"] = pd.DataFrame({
            "Excel_Row": test_excel_rows,
            "Group_ID": groups_test,
            "Experimental": Y_test[target].to_numpy(),
            "Predicted": pred,
            "Residual_Experimental_minus_Predicted":
                Y_test[target].to_numpy() - pred
        })

    selected_name = best_model_names[target]
    pred = test_predictions[(target, selected_name)]
    prediction_sheets[f"Best_{target}"] = pd.DataFrame({
        "Excel_Row": test_excel_rows,
        "Group_ID": groups_test,
        "Experimental": Y_test[target].to_numpy(),
        "Predicted": pred,
        "Residual_Experimental_minus_Predicted":
            Y_test[target].to_numpy() - pred
    })

main_excel = os.path.join(OUTPUT_DIR, "ML_Final_Result.xlsx")

with pd.ExcelWriter(main_excel, engine="openpyxl") as writer:
    write_group_audit(writer)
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
        prepare_figure_layout(fig)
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
        # Larger markers for publication-quality parity plots (area in pt²).
        ax.scatter(y_true, y_true, s=120, marker='o', color='royalblue',
                   edgecolor='black', linewidth=0.5, alpha=0.9,
                   zorder=3, label='Experimental')
        points = ax.scatter(y_true, y_pred, c=residuals, cmap='jet', s=160,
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
                       direction='out', length=TICK_MARK_LENGTH, width=TICK_MARK_WIDTH, pad=6)
        ax.minorticks_off()
        ax.grid(False, which='both', axis='both')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
            spine.set_linewidth(1.35)

        metric_text = (f"R² = {metrics['R2']:.4f}\n"
                       f"MAE = {metrics['MAE']:.4f}\n"
                       f"MSE = {metrics['MSE']:.4f}\n"
                       f"RMSE = {metrics['RMSE']:.4f}")
        ax.text(0.97, 0.045, metric_text, transform=ax.transAxes,
                ha='right', va='bottom', fontsize=PARITY_ANNOTATION_FONT,
                linespacing=1.35, fontweight='normal', color='black',
                zorder=6)
        ax.legend(loc='upper left', fontsize=PARITY_LEGEND_FONT,
                  frameon=False, borderaxespad=0.5,
                  handlelength=2.2, labelspacing=0.45, markerscale=1.0)
        cbar = fig.colorbar(points, ax=ax, fraction=0.047, pad=0.045)
        cbar.set_label('Residual', fontsize=22, labelpad=12)
        cbar.ax.tick_params(labelsize=18, length=TICK_MARK_LENGTH, width=TICK_MARK_WIDTH, pad=5)
        prepare_figure_layout(fig, pad=2.2)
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
    prepare_figure_layout(fig)
    save_figure(fig, f"Residual_Distribution_{target}")


# ============================================================
# 10b. ERROR DISTRIBUTIONS FOR ALL MODELS: TEST SET
# Signed error = predicted value - experimental value.
# Positive: overprediction; negative: underprediction.
# Separate figures for H2 and CO2; identical test observations
# are used for all six models within each target.
# ============================================================

def plot_test_error_distributions(target):
    """Compare signed prediction errors for every model on the test set."""
    y_actual = np.asarray(Y_test[target].to_numpy(), dtype=float).ravel()
    model_names = list(best_models[target].keys())
    colors = sns.color_palette("Set2", n_colors=len(model_names))
    rng = np.random.default_rng(SEED)
    error_frames = []

    fig, ax = plt.subplots(figsize=(11.5, 7.5), dpi=FIGURE_DPI)

    # The zero-error reference is not a gridline.
    ax.axhline(0, color="red", linestyle="--", linewidth=1.6,
               label="Zero error", zorder=2)

    for position, (model_name, color) in enumerate(zip(model_names, colors), start=1):
        y_predicted = np.asarray(
            test_predictions[(target, model_name)], dtype=float
        ).ravel()
        if y_predicted.shape != y_actual.shape:
            raise ValueError(f"Test prediction length mismatch: {target}/{model_name}")

        errors = y_predicted - y_actual

        error_frames.append(pd.DataFrame({
            "Target": target,
            "Model": model_name,
            "Test_Observation": np.arange(1, len(y_actual) + 1),
            "Excel_Row": test_excel_rows,
            "Group_ID": groups_test,
            "Experimental": y_actual,
            "Predicted": y_predicted,
            "Error_Predicted_minus_Experimental": errors
        }))

        # Violin width shows relative density within each model.
        # A constant-error distribution has no estimable density;
        # its boxplot and individual observations are still shown.
        if len(errors) > 1 and np.ptp(errors) > 0:
            violin = ax.violinplot(
                [errors], positions=[position], widths=0.78,
                showmeans=False, showmedians=False, showextrema=False
            )
            for body in violin["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor("black")
                body.set_linewidth(0.9)
                body.set_alpha(0.68)
                body.set_zorder(1)

        # Display every individual test observation, including outliers.
        jitter = rng.uniform(-0.25, 0.25, size=len(errors))
        ax.scatter(
            position + jitter, errors, s=23, color="dimgray",
            alpha=0.48, edgecolors="none", zorder=3
        )

        # White box: interquartile range. Solid line: median.
        # Whiskers extend to observations within 1.5 times the IQR.
        # Outliers are already included in the scatter above.
        ax.boxplot(
            [errors], positions=[position], widths=0.18,
            whis=1.5, showfliers=False, patch_artist=True,
            manage_ticks=False,
            boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 1.3},
            medianprops={"color": "black", "linewidth": 2.0},
            whiskerprops={"color": "black", "linewidth": 1.3},
            capprops={"color": "black", "linewidth": 1.3},
            zorder=4
        )

    ax.set_xlim(0.45, len(model_names) + 0.55)
    ax.margins(y=0.10)
    ax.set_xlabel("Machine learning models", fontsize=AXIS_FONT, labelpad=12)
    ax.set_ylabel("Error (predicted − experimental)",
                  fontsize=AXIS_FONT, labelpad=12)
    ax.set_title(f"Test-set Error Distributions - {format_label(target)}",
                 fontsize=TITLE_FONT, fontweight="bold", pad=16)

    style_axes(ax)
    ax.set_xticks(np.arange(1, len(model_names) + 1))
    ax.set_xticklabels(model_names, rotation=20, ha="right",
                       fontsize=18, fontweight="bold")
    ax.tick_params(axis="y", labelsize=TICK_FONT)
    ax.legend(loc="best", frameon=False, fontsize=15)
    prepare_figure_layout(fig, pad=1.6)
    save_figure(fig, f"Error_Distributions_All_Models_{target}")

    return pd.concat(error_frames, ignore_index=True)


# Reuse the already computed independent test predictions; no refitting.
test_error_df = pd.concat(
    [plot_test_error_distributions(target) for target in targets],
    ignore_index=True
)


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
        prepare_figure_layout(fig)
        save_figure(fig, f"Train_Test_{target}_{metric}")


# ============================================================
# 12. IMPROVED TAYLOR DIAGRAMS FOR TEST DATA
# Publication-quality layout
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


def plot_taylor_diagram(target):

    # --------------------------------------------------------
    # 1. Reference observations
    # --------------------------------------------------------
    reference = Y_test[target].to_numpy(dtype=float)

    ref_mean = np.mean(reference)
    ref_std = np.std(reference, ddof=1)

    if ref_std == 0:
        print(f"Skipping Taylor diagram for {target}: zero reference SD.")
        return

    # --------------------------------------------------------
    # 2. Calculate normalized statistics
    # --------------------------------------------------------
    records = []

    for model_name in best_models[target]:

        pred = np.asarray(
            test_predictions[(target, model_name)],
            dtype=float
        )

        corr = np.corrcoef(reference, pred)[0, 1]
        pred_std = np.std(pred, ddof=1)

        normalized_std = pred_std / ref_std
        normalized_bias = (np.mean(pred) - ref_mean) / ref_std

        records.append({
            "Model": model_name,
            "Correlation": corr,
            "Normalized_SD": normalized_std,
            "Normalized_Bias": normalized_bias
        })

    # --------------------------------------------------------
    # 3. Figure and polar axes
    # --------------------------------------------------------
    fig = plt.figure(figsize=(14, 11), dpi=600)

    ax = fig.add_subplot(111, projection="polar")

    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_thetamin(0)
    ax.set_thetamax(90)

    max_std = max(
        1.5,
        max(r["Normalized_SD"] for r in records) * 1.20
    )

    ax.set_ylim(0, max_std)

    # --------------------------------------------------------
    # 4. Correlation axis
    # --------------------------------------------------------
    corr_ticks = np.array([
        0.0, 0.1, 0.2, 0.3, 0.4,
        0.5, 0.6, 0.7, 0.8, 0.9,
        0.95, 0.99, 1.0
    ])

    ax.set_thetagrids(
        np.degrees(np.arccos(corr_ticks)),
        labels=[f"{v:g}" for v in corr_ticks],
        fontsize=15,
        fontweight="bold"
    )

    # --------------------------------------------------------
    # 5. Normalized standard deviation axis
    # Manual labels to prevent overlap
    # --------------------------------------------------------
    std_ticks = np.arange(0, max_std + 0.01, 0.2)

    ax.set_yticks(std_ticks)

    # Hide automatic radial tick labels
    ax.set_yticklabels([])

    # Radial grid lines
    ax.yaxis.grid(
        True,
        color="lightgray",
        linewidth=0.9,
        alpha=0.85
    )

    # Manually position radial tick labels
    for value in std_ticks:

        if value == 0:
            continue

        ax.annotate(
            f"{value:.1f}",
            xy=(np.pi / 2, value),
            xytext=(-14, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=13,
            fontweight="bold",
            annotation_clip=False,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.95,
                pad=2
            ),
            zorder=20
        )

    ax.set_rlabel_position(90)

    ax.tick_params(
        axis="y",
        length=0,
        pad=0
    )

    # --------------------------------------------------------
    # 6. Centered RMSE contours
    # --------------------------------------------------------
    theta_grid = np.linspace(0, np.pi / 2, 400)
    radius_grid = np.linspace(0, max_std, 400)

    THETA, RADIUS = np.meshgrid(
        theta_grid,
        radius_grid
    )

    CRMSE = np.sqrt(
        1 + RADIUS**2 - 2 * RADIUS * np.cos(THETA)
    )

    crmse_levels = [
        0.25, 0.50, 0.75,
        1.00, 1.25, 1.50
    ]

    contours = ax.contour(
        THETA,
        RADIUS,
        CRMSE,
        levels=crmse_levels,
        colors="gray",
        linestyles="dotted",
        linewidths=1.4,
        alpha=0.9
    )

    ax.clabel(
        contours,
        inline=True,
        fontsize=11,
        fmt="%.2f",
        colors="gray"
    )

    # --------------------------------------------------------
    # 7. Normalized bias color scale
    # --------------------------------------------------------
    bias_values = np.array([
        r["Normalized_Bias"] for r in records
        if np.isfinite(r["Normalized_Bias"])
    ])

    bias_limit = max(
        0.30,
        np.max(np.abs(bias_values)) if len(bias_values) else 0.30
    )

    norm = Normalize(
        vmin=-bias_limit,
        vmax=bias_limit
    )

    cmap = plt.get_cmap("turbo")

    # --------------------------------------------------------
    # 8. Experimental reference
    # --------------------------------------------------------
    ax.scatter(
        0,
        1,
        marker="*",
        s=350,
        color="black",
        edgecolor="black",
        linewidth=1.2,
        label="Experimental reference",
        zorder=10
    )

    # --------------------------------------------------------
    # 9. Model points
    # --------------------------------------------------------
    for r in records:

        corr = r["Correlation"]

        if not np.isfinite(corr):
            continue

        if corr < 0:
            print(
                f"Negative correlation for {target}/"
                f"{r['Model']}: {corr:.4f}. "
                "Not displayed in the 0-90 degree quadrant."
            )
            continue

        theta = np.arccos(
            np.clip(corr, 0, 1)
        )

        radius = r["Normalized_SD"]

        marker = model_markers.get(
            r["Model"], "o"
        )

        ax.scatter(
            theta,
            radius,
            s=230,
            marker=marker,
            c=[r["Normalized_Bias"]],
            cmap=cmap,
            norm=norm,
            edgecolors="black",
            linewidths=1.2,
            label=r["Model"],
            zorder=8
        )

    # --------------------------------------------------------
    # 10. Axis titles
    # --------------------------------------------------------

    # Correlation title
    ax.text(
        np.radians(48),
        max_std * 1.13,
        "Correlation",
        fontsize=17,
        fontweight="bold",
        ha="center",
        rotation=-42
    )

    # Y-axis title outside polar axes
    fig.text(
        0.055,
        0.48,
        "Normalized Standard Deviation",
        fontsize=16,
        fontweight="bold",
        rotation=90,
        ha="center",
        va="center"
    )

    # --------------------------------------------------------
    # 11. Figure title
    # --------------------------------------------------------
    ax.set_title(
        f"Taylor Diagram - {format_label(target)}",
        fontsize=23,
        fontweight="bold",
        pad=35
    )

    # --------------------------------------------------------
    # 12. Normalized bias colorbar
    # --------------------------------------------------------
    sm = ScalarMappable(
        norm=norm,
        cmap=cmap
    )

    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=ax,
        orientation="horizontal",
        pad=0.12,
        fraction=0.045,
        aspect=35
    )

    cbar.set_label(
        "Normalized Bias",
        fontsize=15,
        fontweight="bold",
        labelpad=8
    )

    cbar.ax.tick_params(labelsize=12)

    # --------------------------------------------------------
    # 13. Legend
    # --------------------------------------------------------
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.12, 1.05),
        fontsize=13,
        frameon=True,
        edgecolor="black",
        markerscale=0.85
    )

    # --------------------------------------------------------
    # 14. Final layout
    # --------------------------------------------------------
    fig.subplots_adjust(
        left=0.15,
        right=0.78,
        top=0.88,
        bottom=0.18
    )

    # --------------------------------------------------------
    # 15. Save figure
    # --------------------------------------------------------
    save_figure(
        fig,
        f"Taylor_Diagram_{target}"
    )

    plt.show()
    plt.close(fig)


# ============================================================
# 16. GENERATE TAYLOR DIAGRAMS FOR H2 AND CO2
# ============================================================

taylor_records = []

for target in targets:

    reference = Y_test[target].to_numpy(dtype=float)

    for model_name in best_models[target]:

        pred = np.asarray(
            test_predictions[(target, model_name)],
            dtype=float
        )

        ref_std = np.std(reference, ddof=1)

        taylor_records.append({
            "Target": target,
            "Model": model_name,
            "Experimental_SD": ref_std,
            "Predicted_SD": np.std(pred, ddof=1),
            "Normalized_SD": (
                np.std(pred, ddof=1) / ref_std
            ),
            "Pearson_Correlation": np.corrcoef(
                reference, pred
            )[0, 1],
            "Normalized_Bias": (
                np.mean(pred) - np.mean(reference)
            ) / ref_std
        })

    plot_taylor_diagram(target)


# ============================================================
# 17. EXPORT TAYLOR DIAGRAM STATISTICS
# ============================================================

taylor_df = pd.DataFrame(taylor_records)

taylor_df.to_excel(
    OUTPUT_DIR / "Taylor_Diagram_Statistics.xlsx",
    index=False
)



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
    prepare_figure_layout(fig)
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
    annot_kws={"size": 16, "weight": "bold"},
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
ensure_tick_marks(fig)
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=15)
cbar.set_label("Pearson correlation coefficient", fontsize=16)
prepare_figure_layout(fig)
save_figure(fig, "Figure_a_Normal_Pearson_Heatmap")

# One-hot encoded features are displayed in exactly TWO figures:
# one for Treatment and one for Chemical additives. All levels are retained.
onehot_corr_data = pd.concat(
    [X_descriptive[onehot_columns].reset_index(drop=True), Y.reset_index(drop=True)],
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
            annot_kws={"size": 16, "weight": "bold"},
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
        ax.tick_params(axis="both", which="major", pad=7)
        ensure_tick_marks(fig)
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=16)
        cbar.set_label("Pearson correlation coefficient", fontsize=17, labelpad=12)
        prepare_figure_layout(fig, pad=2.0)
        safe_group = re.sub(r"[^A-Za-z0-9]+", "_", group_name).strip("_")
        save_figure(fig, f"Figure_b{group_index}_{safe_group}_OneHot_Pearson")
else:
    onehot_heatmap = pd.DataFrame()
    print("No non-constant one-hot columns available for one-hot heatmaps.")


# ============================================================
# 15. LEARNING CURVES: RMSE AND R² (12 FIGURES TOTAL)
#
# Each metric figure contains four curves (RMSE or R²):
#   H2 - Training RMSE       (blue, solid, circle)
#   H2 - Validation RMSE     (blue, dashed, x)
#   CO2 - Training RMSE      (orange, solid, circle)
#   CO2 - Validation RMSE    (orange, dashed, x)
#
# The model is fitted only on progressively larger, nested sets of COMPLETE
# TRAINING groups. RMSE and R² are computed on each fitting subset and X_val.
# X_val is never used for fitting. X_test is never used to construct
# learning curves. The six algorithms retain their independently
# optimized H2 and CO2 estimators.
# ============================================================

learning_curve_records = []

learning_curve_colors = {
    "H2": "#0072B2",
    "CO2": "#D55E00"
}

# Use one reproducible nested sequence of COMPLETE training groups for
# all models and both targets. Actual group percentages reflect rounding.
learning_curve_rng = np.random.RandomState(SEED)
learning_group_order = learning_curve_rng.permutation(np.unique(groups_train))
n_learning_groups = len(learning_group_order)
learning_subsets = {}
learning_group_percentages = []
for pct in TRAINING_PERCENTAGES:
    n_groups = min(n_learning_groups, max(1, int(np.ceil(n_learning_groups * pct / 100))))
    selected_groups = learning_group_order[:n_groups]
    idx = np.flatnonzero(np.isin(groups_train, selected_groups))
    # No partial fermentation condition can enter a learning subset.
    assert set(groups_train[idx]) == set(selected_groups)
    assert len(idx) == np.isin(groups_train, selected_groups).sum()
    learning_subsets[pct] = (idx, n_groups)
    learning_group_percentages.append(100 * n_groups / n_learning_groups)

def plot_group_learning_curve(model_name, metric, curve_df):
    """Save four learning curves, with legend in reserved space below axes."""
    fig, ax = plt.subplots(figsize=(9.5, 7.6), dpi=FIGURE_DPI,
                           constrained_layout=True)
    for target in ("H2", "CO2"):
        rows = curve_df[curve_df["Target"] == target].sort_values("Training_Percentage")
        for split, marker, line_style in (("Training", "o", "-"), ("Validation", "x", "--")):
            ax.plot(
                rows["Actual_Training_Group_Percentage"], rows[f"{split}_{metric}"],
                color=learning_curve_colors[target], marker=marker,
                linestyle=line_style, linewidth=2.8, markersize=9,
                markeredgewidth=2.0,
                label=f"{format_label(target)} - {split}"
            )

    style_axes(ax)
    ax.set_xlabel("Training Groups (%)", fontsize=22, fontweight="bold", labelpad=12)
    metric_label = "R²" if metric == "R2" else metric
    ax.set_ylabel(metric_label, fontsize=22, fontweight="bold", labelpad=12)
    ax.set_xticks(learning_group_percentages)
    ax.set_xticklabels(
        [f"{v:.1f}".rstrip("0").rstrip(".") + "%" for v in learning_group_percentages],
        fontsize=19
    )
    ax.tick_params(axis="y", labelsize=19, pad=8)
    ax.set_title(f"Learning Curve ({metric_label}) - {model_name}",
                 fontsize=24, fontweight="bold", pad=16)

    # A dedicated blank band under the x-axis keeps the legend from
    # obstructing ANY data point, regardless of curve shape or metric.
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.21),
        ncol=2, frameon=False, fontsize=16, handlelength=2.4,
        columnspacing=1.3, labelspacing=0.55, borderaxespad=0.0
    )
    # Keep the full data-driven R² range; do not truncate negative values.
    ax.margins(y=0.10)
    save_figure(fig, f"LearningCurve_{metric}_{model_name.replace(' ', '_')}")


for model_name in best_models["H2"].keys():
    model_records = []
    for pct in TRAINING_PERCENTAGES:
        idx, n_groups = learning_subsets[pct]
        X_subset = X_train.iloc[idx]
        # Fit the independently optimized estimator for each target once per
        # subset. Compute RMSE and R² from the SAME predictions, no extra fits.
        for target in ("H2", "CO2"):
            model = clone(best_models[target][model_name])
            y_subset = Y_train[target].to_numpy()[idx]
            y_validation = Y_val[target].to_numpy()
            model.fit(X_subset, y_subset)
            pred_train = model.predict(X_subset)
            pred_val = model.predict(X_val)
            train_metrics = calculate_metrics(y_subset, pred_train)
            val_metrics = calculate_metrics(y_validation, pred_val)
            model_records.append({
                "Model": model_name,
                "Target": target,
                "Training_Percentage": pct,
                "Actual_Training_Group_Percentage": 100 * n_groups / n_learning_groups,
                "Training_Groups": n_groups,
                "Training_Observations": len(idx),
                "Training_RMSE": train_metrics["RMSE"],
                "Validation_RMSE": val_metrics["RMSE"],
                "Training_R2": train_metrics["R2"],
                "Validation_R2": val_metrics["R2"]
            })

    learning_curve_records.extend(model_records)
    model_curve_df = pd.DataFrame(model_records)
    for metric in ("RMSE", "R2"):
        plot_group_learning_curve(model_name, metric, model_curve_df)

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
        prepare_figure_layout(fig, pad=2.0)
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
        prepare_figure_layout(fig, pad=2.0)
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
        prepare_figure_layout(fig, pad=2.0)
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
        prepare_figure_layout(fig, pad=2.0)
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
            prepare_figure_layout(fig, pad=2.0)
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
        prepare_figure_layout(fig, pad=2.0)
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
        prepare_figure_layout(fig, pad=2.0)
        save_figure(fig, f"{prefix}_Dependence")

shap_importance_all = pd.concat(shap_summary_records, ignore_index=True)


# ============================================================
# 17. EXPORT ALL ANALYSIS DATA TO EXCEL
# ============================================================

final_excel = os.path.join(OUTPUT_DIR, "ML_Complete_Analysis_Results.xlsx")

with pd.ExcelWriter(final_excel, engine="openpyxl") as writer:
    write_group_audit(writer)
    performance_df.to_excel(writer, sheet_name="Model_Metrics", index=False)
    optimization_df.to_excel(writer, sheet_name="Bayesian_Tuning", index=False)
    fit_df.to_excel(writer, sheet_name="Train_Test_Fit", index=False)
    test_error_df.to_excel(writer, sheet_name="Prediction_Errors", index=False)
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

print("\nGroup splitting Excel:", group_split_excel)
print("Main Excel:", main_excel)
print("Complete analysis Excel:", final_excel)
print("Figures and workbooks saved in:", OUTPUT_DIR)
print("Optimization design: independent H2 and CO2 optimization")
print("Evaluation design: GroupShuffleSplit + GroupKFold")
print("Grouping columns:", GROUP_COLUMNS)
print("No experimental group overlaps between train, validation, or test.")
print("Optimization runs:", len(targets) * 6)
print("Figure format: TIFF + PNG")
print("TIFF resolution:", SAVE_DPI, "dpi")
print("\nAll requested analysis sections have finished.")
