
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.base import clone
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
    confusion_matrix,
)


# ============================================================
# CHURNSHIELD AI - FAIR MODEL COMPARISON
#
# Both models use identical training, validation, and test rows.
# Validation data selects the threshold.
# Test data is used only for final evaluation in this experiment.
#
# This script does NOT modify the existing dashboard model.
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
    / "fair_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_churn"

# These cutoffs are based on the previous label-availability audit.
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
# 1. LOAD AND VALIDATE DATA
# ------------------------------------------------------------

print("=" * 72)
print("CHURNSHIELD AI - FAIR MODEL COMPARISON")
print("=" * 72)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, parse_dates=["signup_date"])

required_columns = set(
    DROP_COLUMNS + ["signup_date"]
)

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Required columns missing: {sorted(missing_columns)}"
    )

if df["signup_date"].isna().any():
    raise ValueError("Missing signup dates detected.")

if df[TARGET].isna().any():
    raise ValueError("Missing target labels detected.")

if df["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs detected.")

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

print(f"\nCustomers: {len(df)}")
print(f"Churners: {int(df[TARGET].sum())}")
print(f"Overall churn rate: {df[TARGET].mean():.2%}")


# ------------------------------------------------------------
# 2. CREATE IDENTICAL TEMPORAL SPLITS
# ------------------------------------------------------------

signup_month = df["signup_date"].dt.to_period("M")
outcome_end_month = signup_month + 5

train_mask = outcome_end_month < TRAIN_CUTOFF

validation_mask = (
    (outcome_end_month >= TRAIN_CUTOFF)
    & (outcome_end_month < VALIDATION_CUTOFF)
)

test_mask = (
    (outcome_end_month >= VALIDATION_CUTOFF)
    & (outcome_end_month < TEST_CUTOFF)
)

split_count = (
    train_mask.astype(int)
    + validation_mask.astype(int)
    + test_mask.astype(int)
)

if not (split_count == 1).all():
    raise ValueError(
        "The splits do not partition the dataset exactly once."
    )

train_df = df.loc[train_mask].copy()
validation_df = df.loc[validation_mask].copy()
test_df = df.loc[test_mask].copy()

for name, subset in [
    ("TRAIN", train_df),
    ("VALIDATION", validation_df),
    ("TEST", test_df),
]:
    if subset.empty or subset[TARGET].nunique() != 2:
        raise ValueError(
            f"{name} must contain customers from both target classes."
        )

    print(
        f"\n{name}: {len(subset)} customers | "
        f"{int(subset[TARGET].sum())} churners | "
        f"Churn rate: {subset[TARGET].mean():.2%}"
    )


# ------------------------------------------------------------
# 3. PREPARE FEATURES
# ------------------------------------------------------------

def make_features(frame):
    X = frame.drop(columns=DROP_COLUMNS).copy()

    # Match the existing dashboard feature transformation.
    X["signup_month"] = frame["signup_date"].dt.month

    return X


X_train = make_features(train_df)
X_validation = make_features(validation_df)
X_test = make_features(test_df)

y_train = train_df[TARGET].astype(int)
y_validation = validation_df[TARGET].astype(int)
y_test = test_df[TARGET].astype(int)

if not (
    list(X_train.columns)
    == list(X_validation.columns)
    == list(X_test.columns)
):
    raise ValueError("Feature columns differ between datasets.")

if X_train.columns.duplicated().any():
    raise ValueError("Duplicate feature names detected.")

print(f"\nFeatures used: {len(X_train.columns)}")
print(list(X_train.columns))


# ------------------------------------------------------------
# 4. BUILD PREPROCESSING PIPELINE
# ------------------------------------------------------------

numeric_columns = X_train.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_columns = [
    column
    for column in X_train.columns
    if column not in numeric_columns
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
# 5. DEFINE MODELS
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
# 6. TRAIN AND EVALUATE BOTH MODELS ON VALIDATION
# ------------------------------------------------------------

fitted_models = {}
validation_probabilities = {}
validation_results = []

print("\n" + "=" * 72)
print("VALIDATION MODEL COMPARISON")
print("=" * 72)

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
            f"Invalid probabilities from {model_name}."
        )

    fitted_models[model_name] = pipeline
    validation_probabilities[model_name] = probabilities

    validation_results.append({
        "model": model_name,
        "customers": len(y_validation),
        "roc_auc": roc_auc_score(
            y_validation, probabilities
        ),
        "pr_auc": average_precision_score(
            y_validation, probabilities
        ),
        "brier_score": brier_score_loss(
            y_validation, probabilities
        ),
    })


validation_df_results = pd.DataFrame(validation_results)

print(
    validation_df_results.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

validation_df_results.to_csv(
    OUTPUT_DIR / "validation_comparison.csv",
    index=False,
)


# ------------------------------------------------------------
# 7. SELECT A THRESHOLD FOR EACH MODEL USING VALIDATION ONLY
# ------------------------------------------------------------

def choose_threshold(y_true, probabilities):

    results = []

    for threshold in np.round(
        np.arange(0.10, 0.901, 0.05), 2
    ):
        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "threshold": float(threshold),
            "precision": precision_score(
                y_true,
                predictions,
                zero_division=0,
            ),
            "recall": recall_score(
                y_true,
                predictions,
                zero_division=0,
            ),
            "f1": f1_score(
                y_true,
                predictions,
                zero_division=0,
            ),
            "flagged_customers": int(predictions.sum()),
        })

    results_df = pd.DataFrame(results)

    results_df["distance_from_050"] = (
        results_df["threshold"] - 0.50
    ).abs()

    best = results_df.sort_values(
        by=["f1", "distance_from_050"],
        ascending=[False, True],
    ).iloc[0]

    return float(best["threshold"]), results_df.drop(
        columns=["distance_from_050"]
    )


thresholds = {}
threshold_tables = []

print("\n" + "=" * 72)
print("VALIDATION THRESHOLD SELECTION")
print("=" * 72)

for model_name in candidate_models:

    threshold, threshold_table = choose_threshold(
        y_validation,
        validation_probabilities[model_name],
    )

    thresholds[model_name] = threshold

    threshold_table.insert(0, "model", model_name)
    threshold_tables.append(threshold_table)

    best_row = threshold_table.loc[
        threshold_table["threshold"] == threshold
    ].iloc[0]

    print(f"\n{model_name}")
    print(f"Selected threshold: {threshold:.2f}")
    print(f"Validation F1: {best_row['f1']:.4f}")
    print(f"Validation precision: {best_row['precision']:.4f}")
    print(f"Validation recall: {best_row['recall']:.4f}")
    print(
        f"Validation flagged customers: "
        f"{int(best_row['flagged_customers'])}"
    )

pd.concat(
    threshold_tables,
    ignore_index=True,
).to_csv(
    OUTPUT_DIR / "validation_threshold_analysis.csv",
    index=False,
)


# ------------------------------------------------------------
# 8. EVALUATE BOTH MODELS ON THE SAME TEST CUSTOMERS
# ------------------------------------------------------------

test_results = []
test_predictions_output = pd.DataFrame({
    "customer_id": test_df["customer_id"].to_numpy(),
    "signup_date": test_df["signup_date"].to_numpy(),
    "actual_churn": y_test.to_numpy(),
})

print("\n" + "=" * 72)
print("FINAL EXPLORATORY TEST COMPARISON")
print("=" * 72)

for model_name in candidate_models:

    model = fitted_models[model_name]
    threshold = thresholds[model_name]

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"Invalid test probabilities from {model_name}."
        )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    result = {
        "model": model_name,
        "threshold": threshold,
        "test_customers": len(y_test),
        "actual_churn_rate": float(y_test.mean()),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),
        "pr_auc": average_precision_score(
            y_test, probabilities
        ),
        "brier_score": brier_score_loss(
            y_test, probabilities
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "flagged_customers": int(predictions.sum()),
    }

    test_results.append(result)

    test_predictions_output[
        f"{model_name.lower().replace(' ', '_')}_probability"
    ] = probabilities

    test_predictions_output[
        f"{model_name.lower().replace(' ', '_')}_prediction"
    ] = predictions

    print(f"\n{model_name}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"Precision: {result['precision']:.4f}")
    print(f"Recall: {result['recall']:.4f}")
    print(f"F1 score: {result['f1']:.4f}")
    print(f"ROC-AUC: {result['roc_auc']:.4f}")
    print(f"PR-AUC: {result['pr_auc']:.4f}")
    print(f"Brier score: {result['brier_score']:.4f}")
    print(f"Flagged customers: {result['flagged_customers']}")
    print(
        f"TP={tp}, FP={fp}, TN={tn}, FN={fn}"
    )


# ------------------------------------------------------------
# 9. SAVE RESULTS SEPARATELY
# ------------------------------------------------------------

test_results_df = pd.DataFrame(test_results)

test_results_df.to_csv(
    OUTPUT_DIR / "test_model_comparison.csv",
    index=False,
)

test_predictions_output.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False,
)

summary = {
    "status": "exploratory_fair_model_comparison",
    "training_outcome_end_before": str(TRAIN_CUTOFF),
    "validation_outcome_end_from": str(TRAIN_CUTOFF),
    "validation_outcome_end_before": str(VALIDATION_CUTOFF),
    "test_outcome_end_from": str(VALIDATION_CUTOFF),
    "test_outcome_end_before": str(TEST_CUTOFF),
    "training_customers": int(len(y_train)),
    "validation_customers": int(len(y_validation)),
    "test_customers": int(len(y_test)),
    "selection_rule": (
        "Each model's threshold was selected independently by "
        "validation F1. Both models were evaluated on the same test rows."
    ),
    "validation_results": validation_results,
    "selected_thresholds": thresholds,
    "test_results": test_results,
    "caveat": (
        "Exploratory comparison: the cohorts have been examined before. "
        "This is not an untouched final benchmark. Feature availability "
        "at the intended prediction date must also be verified."
    ),
}

with open(
    OUTPUT_DIR / "fair_comparison_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 72)
print("EXPERIMENT COMPLETED")
print("=" * 72)
print(f"\nResults folder: {OUTPUT_DIR}")
print("  validation_comparison.csv")
print("  validation_threshold_analysis.csv")
print("  test_model_comparison.csv")
print("  test_predictions.csv")
print("  fair_comparison_summary.json")

print("\nExisting dashboard model was not modified.")
print("Feature dataset was not modified.")
