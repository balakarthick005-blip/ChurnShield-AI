from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.base import clone


# ============================================================
# CHURNSHIELD AI - TEMPORAL MODEL EXPERIMENT
#
# Experimental only:
# - Does not overwrite the dashboard model.
# - Does not modify the feature dataset.
# - Uses validation data for model and threshold selection.
# - Evaluates the selected model on the proposed test period.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "churn_features.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "models"
    / "temporal_experiment"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_churn"

# Outcome windows are based on signup month + 3 through +5.
TRAIN_CUTOFF = pd.Period("2025-06", freq="M")
VALIDATION_CUTOFF = pd.Period("2025-09", freq="M")
TEST_CUTOFF = pd.Period("2026-01", freq="M")

DROP_COLUMNS = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

print("=" * 70)
print("CHURNSHIELD AI - TEMPORAL MODEL EXPERIMENT")
print("=" * 70)

df = pd.read_csv(DATA_PATH, parse_dates=["signup_date"])

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' was not found.")

if df["signup_date"].isna().any():
    raise ValueError("Missing signup dates found. Investigate before training.")

if df[TARGET].isna().any():
    raise ValueError("Missing target labels found.")

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

if df["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs found.")

# Reconstruct outcome-window end month.
signup_month = df["signup_date"].dt.to_period("M")
outcome_end_month = signup_month + 5

print(f"\nTotal customers: {len(df)}")
print(f"Total churners: {int(df[TARGET].sum())}")
print(f"Overall churn rate: {df[TARGET].mean():.2%}")


# ------------------------------------------------------------
# 2. CREATE TEMPORAL SPLITS
# ------------------------------------------------------------

train_mask = outcome_end_month < TRAIN_CUTOFF

validation_mask = (
    (outcome_end_month >= TRAIN_CUTOFF)
    & (outcome_end_month < VALIDATION_CUTOFF)
)

test_mask = (
    (outcome_end_month >= VALIDATION_CUTOFF)
    & (outcome_end_month < TEST_CUTOFF)
)

if not (train_mask | validation_mask | test_mask).all():
    raise ValueError(
        "Some rows are not covered by the proposed temporal splits."
    )

if (
    (train_mask.astype(int)
     + validation_mask.astype(int)
     + test_mask.astype(int)) > 1
).any():
    raise ValueError("Temporal splits overlap.")

train_df = df.loc[train_mask].copy()
validation_df = df.loc[validation_mask].copy()
test_df = df.loc[test_mask].copy()

if min(len(train_df), len(validation_df), len(test_df)) == 0:
    raise ValueError("At least one temporal split is empty.")

print("\n--- TEMPORAL SPLIT SUMMARY ---")

for name, subset in [
    ("TRAIN", train_df),
    ("VALIDATION", validation_df),
    ("TEST", test_df),
]:
    churners = int(subset[TARGET].sum())
    non_churners = int((subset[TARGET] == 0).sum())

    print(f"\n{name}")
    print(f"Customers: {len(subset)}")
    print(f"Churners: {churners}")
    print(f"Non-churners: {non_churners}")
    print(f"Churn rate: {subset[TARGET].mean():.2%}")

    if subset[TARGET].nunique() < 2:
        raise ValueError(
            f"{name} contains only one target class. "
            "Classification metrics would be unreliable."
        )


# ------------------------------------------------------------
# 3. BUILD FEATURES
# ------------------------------------------------------------

def make_features(frame):
    """Match the dashboard's existing feature preparation."""

    X = frame.drop(columns=DROP_COLUMNS).copy()

    # Match the dashboard's signup-month transformation.
    X["signup_month"] = frame["signup_date"].dt.month

    return X


X_train = make_features(train_df)
X_validation = make_features(validation_df)
X_test = make_features(test_df)

y_train = train_df[TARGET].astype(int)
y_validation = validation_df[TARGET].astype(int)
y_test = test_df[TARGET].astype(int)

# Ensure identical feature columns and order across splits.
if not (
    list(X_train.columns)
    == list(X_validation.columns)
    == list(X_test.columns)
):
    raise ValueError("Feature columns or their order differ between splits.")

if X_train.columns.duplicated().any():
    raise ValueError("Duplicate feature column names detected.")

print("\n--- FEATURE CHECK ---")
print(f"Number of features: {X_train.shape[1]}")
print("Feature columns:")
print(list(X_train.columns))

print("\nExcluded columns:")
print(DROP_COLUMNS)


# ------------------------------------------------------------
# 4. BUILD PREPROCESSING PIPELINE
# ------------------------------------------------------------

numeric_columns = X_train.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_columns = [
    col for col in X_train.columns
    if col not in numeric_columns
]

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ],
    remainder="drop",
)


# ------------------------------------------------------------
# 5. DEFINE CANDIDATE MODELS
# ------------------------------------------------------------

candidate_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
    ),
}


# ------------------------------------------------------------
# 6. TRAIN AND EVALUATE ON VALIDATION DATA
# ------------------------------------------------------------

fitted_models = {}
validation_probabilities = {}
validation_results = []

print("\n--- VALIDATION RESULTS ---")

for model_name, classifier in candidate_models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", clone(classifier)),
        ]
    )

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_validation)[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"Non-finite validation probabilities from {model_name}."
        )

    fitted_models[model_name] = pipeline
    validation_probabilities[model_name] = probabilities

    result = {
        "model": model_name,
        "validation_customers": len(y_validation),
        "validation_churn_rate": float(y_validation.mean()),
        "roc_auc": float(
            roc_auc_score(y_validation, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(y_validation, probabilities)
        ),
        "brier_score": float(
            brier_score_loss(y_validation, probabilities)
        ),
    }

    validation_results.append(result)

    print(f"\n{model_name}")
    print(f"  ROC-AUC: {result['roc_auc']:.4f}")
    print(f"  PR-AUC: {result['pr_auc']:.4f}")
    print(f"  Brier score: {result['brier_score']:.4f}")


validation_results_df = pd.DataFrame(validation_results)

validation_results_df.to_csv(
    OUTPUT_DIR / "validation_model_comparison.csv",
    index=False,
)


# ------------------------------------------------------------
# 7. SELECT MODEL USING VALIDATION PR-AUC
# ------------------------------------------------------------

# PR-AUC is the predefined primary selection metric because
# churn is the minority class in this dataset.
# Test data is not used for model selection.

best_row = validation_results_df.sort_values(
    by=["pr_auc", "roc_auc", "brier_score"],
    ascending=[False, False, True],
).iloc[0]

selected_model_name = best_row["model"]
selected_model = fitted_models[selected_model_name]

selected_validation_probabilities = validation_probabilities[
    selected_model_name
]


# ------------------------------------------------------------
# 8. SELECT THRESHOLD USING VALIDATION F1
# ------------------------------------------------------------

threshold_results = []

for threshold in np.round(np.arange(0.10, 0.901, 0.05), 2):

    predictions = (
        selected_validation_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "threshold": float(threshold),
        "precision": float(
            precision_score(
                y_validation,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_validation,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_validation,
                predictions,
                zero_division=0,
            )
        ),
        "flagged_customers": int(predictions.sum()),
    })

threshold_df = pd.DataFrame(threshold_results)

# Resolve equal F1 scores by choosing the threshold closest to 0.50.
threshold_df["distance_from_050"] = (
    threshold_df["threshold"] - 0.50
).abs()

best_threshold_row = threshold_df.sort_values(
    by=["f1", "distance_from_050"],
    ascending=[False, True],
).iloc[0]

selected_threshold = float(best_threshold_row["threshold"])

threshold_df.drop(
    columns=["distance_from_050"]
).to_csv(
    OUTPUT_DIR / "validation_threshold_analysis.csv",
    index=False,
)

print("\n--- MODEL SELECTION ---")
print(f"Selected model: {selected_model_name}")
print(f"Selection metric: Validation PR-AUC")
print(f"Validation PR-AUC: {best_row['pr_auc']:.4f}")
print(f"Selected threshold: {selected_threshold:.2f}")
print(f"Validation F1: {best_threshold_row['f1']:.4f}")
print(f"Validation precision: {best_threshold_row['precision']:.4f}")
print(f"Validation recall: {best_threshold_row['recall']:.4f}")


# ------------------------------------------------------------
# 9. FINAL EVALUATION ON THE PROPOSED TEST PERIOD
# ------------------------------------------------------------

# The selected model and threshold are already fixed.
# Do not change them based on test results.

test_probabilities = selected_model.predict_proba(X_test)[:, 1]
test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

if not np.isfinite(test_probabilities).all():
    raise ValueError("Non-finite test probabilities detected.")

test_metrics = {
    "model": selected_model_name,
    "threshold": selected_threshold,
    "test_customers": int(len(y_test)),
    "test_churn_rate": float(y_test.mean()),
    "accuracy": float(
        accuracy_score(y_test, test_predictions)
    ),
    "precision": float(
        precision_score(
            y_test,
            test_predictions,
            zero_division=0,
        )
    ),
    "recall": float(
        recall_score(
            y_test,
            test_predictions,
            zero_division=0,
        )
    ),
    "f1": float(
        f1_score(
            y_test,
            test_predictions,
            zero_division=0,
        )
    ),
    "roc_auc": float(
        roc_auc_score(y_test, test_probabilities)
    ),
    "pr_auc": float(
        average_precision_score(y_test, test_probabilities)
    ),
    "brier_score": float(
        brier_score_loss(y_test, test_probabilities)
    ),
}

print("\n--- EXPLORATORY TEST RESULTS ---")
print(f"Selected model: {test_metrics['model']}")
print(f"Test customers: {test_metrics['test_customers']}")
print(f"Actual test churn rate: {test_metrics['test_churn_rate']:.2%}")
print(f"Decision threshold: {test_metrics['threshold']:.2f}")
print(f"Accuracy: {test_metrics['accuracy']:.4f}")
print(f"Precision: {test_metrics['precision']:.4f}")
print(f"Recall: {test_metrics['recall']:.4f}")
print(f"F1 score: {test_metrics['f1']:.4f}")
print(f"ROC-AUC: {test_metrics['roc_auc']:.4f}")
print(f"PR-AUC: {test_metrics['pr_auc']:.4f}")
print(f"Brier score: {test_metrics['brier_score']:.4f}")


# ------------------------------------------------------------
# 10. SAVE EXPERIMENT OUTPUTS SEPARATELY
# ------------------------------------------------------------

with open(
    OUTPUT_DIR / "temporal_experiment_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        {
            "status": "exploratory_temporal_experiment",
            "training_outcome_end_before": str(TRAIN_CUTOFF),
            "validation_outcome_end_from": str(TRAIN_CUTOFF),
            "validation_outcome_end_before": str(VALIDATION_CUTOFF),
            "test_outcome_end_from": str(VALIDATION_CUTOFF),
            "test_outcome_end_before": str(TEST_CUTOFF),
            "selection_metric": "validation_pr_auc",
            "selected_model": selected_model_name,
            "selected_threshold": selected_threshold,
            "validation_model_comparison": validation_results,
            "test_metrics": test_metrics,
            "test_caveat": (
                "Exploratory evaluation: these cohorts were examined "
                "previously. This is not an untouched benchmark."
            ),
        },
        file,
        indent=4,
    )

# Save predictions for analysis. Do not overwrite dashboard predictions.
prediction_output = pd.DataFrame({
    "customer_id": test_df["customer_id"].values,
    "signup_date": test_df["signup_date"].values,
    "actual_churn": y_test.values,
    "predicted_probability": test_probabilities,
    "predicted_churn": test_predictions,
})

prediction_output.to_csv(
    OUTPUT_DIR / "exploratory_test_predictions.csv",
    index=False,
)

print("\n--- OUTPUT FILES ---")
print(f"Folder: {OUTPUT_DIR}")
print("  validation_model_comparison.csv")
print("  validation_threshold_analysis.csv")
print("  temporal_experiment_summary.json")
print("  exploratory_test_predictions.csv")

print("\nExisting dashboard model was not modified.")
print("Feature dataset was not modified.")
print("\nTemporal experiment completed.")