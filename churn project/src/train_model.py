
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["signup_date"] = pd.to_datetime(df["signup_date"], errors="raise")

TARGET = "target_churn"

# Exclude IDs, target, exact date, and constant usage-month count.
DROP_COLUMNS = [
    "customer_id",
    TARGET,
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

X = df.drop(columns=DROP_COLUMNS).copy()
y = df[TARGET].astype(int)

# Retain a general calendar feature, not the exact signup date.
X["signup_month"] = df["signup_date"].dt.month

# --------------------------------------------------
# CHRONOLOGICAL COHORT SPLIT
# --------------------------------------------------

signup_month = df["signup_date"].dt.to_period("M")

# Outcome window ends five months after signup month.
outcome_end_month = signup_month + 5

# Label is available after the outcome month has ended.
label_available_date = (
    outcome_end_month + 1
).dt.to_timestamp()

# Training: July–September 2024 cohorts.
train_mask = (
    (signup_month >= "2024-07")
    & (signup_month < "2024-10")
    & (label_available_date <= pd.Timestamp("2025-03-01"))
)

# Validation: October–November 2024 cohorts.
validation_mask = (
    (signup_month >= "2024-10")
    & (signup_month < "2024-12")
    & (label_available_date <= pd.Timestamp("2025-06-01"))
)

# Test: April–July 2025 cohorts.
# These feature windows finish after model selection on June 1, 2025.
test_mask = (
    (signup_month >= "2025-04")
    & (signup_month < "2025-08")
    & (label_available_date <= pd.Timestamp("2026-01-01"))
)

# Confirm that cohorts do not overlap.
assert not (train_mask & validation_mask).any()
assert not (train_mask & test_mask).any()
assert not (validation_mask & test_mask).any()

X_train, y_train = X.loc[train_mask], y.loc[train_mask]
X_val, y_val = X.loc[validation_mask], y.loc[validation_mask]
X_test, y_test = X.loc[test_mask], y.loc[test_mask]

print("\n--- Chronological split ---")

for name, X_part, y_part in [
    ("Train", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Test", X_test, y_test),
]:
    print(
        f"{name}: rows={len(X_part)}, "
        f"churners={int(y_part.sum())}, "
        f"non_churners={int((1 - y_part).sum())}"
    )

    if len(X_part) == 0 or y_part.nunique() < 2:
        raise ValueError(
            f"{name} split is empty or has only one target class."
        )

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()


def make_pipeline(classifier):
    # Every model gets its own preprocessing pipeline.
    preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_features,
        ),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


models = {
    "Logistic Regression": make_pipeline(
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )
    ),
    "Random Forest": make_pipeline(
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    ),
}

# Threshold candidates are selected using validation data only.
thresholds = [i / 100 for i in range(10, 91, 5)]

validation_results = []
fitted_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    fitted_models[name] = model

    val_probabilities = model.predict_proba(X_val)[:, 1]

    for threshold in thresholds:
        val_predictions = (val_probabilities >= threshold).astype(int)

        validation_results.append({
            "model": name,
            "threshold": threshold,
            "precision": precision_score(
                y_val, val_predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, val_predictions, zero_division=0
            ),
            "f1": f1_score(
                y_val, val_predictions, zero_division=0
            ),
        })

validation_df = pd.DataFrame(validation_results)

# Maximize validation F1. If tied, prefer the threshold closest to 0.50.
validation_df["distance_from_050"] = (
    validation_df["threshold"] - 0.50
).abs()

validation_df = validation_df.sort_values(
    ["f1", "distance_from_050"],
    ascending=[False, True],
)

validation_df.to_csv(
    REPORT_DIR / "validation_threshold_results_candidate.csv",
    index=False,
)

best = validation_df.iloc[0]
best_name = best["model"]
best_threshold = float(best["threshold"])
best_model = fitted_models[best_name]

print("\n--- Validation model/threshold selection ---")
print(validation_df.head(10).round(4).to_string(index=False))
print("\nSelected model:", best_name)
print("Selected threshold:", best_threshold)
print("Validation F1:", round(float(best["f1"]), 4))

# Test is used only after model and threshold have been selected.
test_probabilities = best_model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= best_threshold).astype(int)

test_metrics = {
    "model": best_name,
    "threshold": best_threshold,
    "accuracy": accuracy_score(y_test, test_predictions),
    "precision": precision_score(
        y_test, test_predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, test_predictions, zero_division=0
    ),
    "f1": f1_score(y_test, test_predictions, zero_division=0),
    "roc_auc": roc_auc_score(y_test, test_probabilities),
    "pr_auc": average_precision_score(y_test, test_probabilities),
}

print("\n--- Final test evaluation ---")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["No churn", "Churn"],
    zero_division=0,
))
print("Confusion matrix:")
print(confusion_matrix(y_test, test_predictions))
print(pd.DataFrame([test_metrics]).round(4).to_string(index=False))

pd.DataFrame([test_metrics]).to_csv(
    REPORT_DIR / "final_test_metrics_candidate.csv",
    index=False,
)

# Save as a candidate model.
# Do not overwrite the existing production model.
joblib.dump(
    best_model,
    MODEL_DIR / "churn_model_candidate.joblib"
)

print(
    "Candidate model saved:",
    MODEL_DIR / "churn_model_candidate.joblib"
)

summary = {
    "selected_model": best_name,
    "decision_threshold": best_threshold,
    "selection_metric": "validation_f1",
    "split_method": "chronological",
    "train_signup_start": "2024-07-01",
    "train_signup_end_exclusive": "2024-10-01",
    "training_labels_available_by": "2025-03-01",

    "validation_signup_start": "2024-10-01",
    "validation_signup_end_exclusive": "2024-12-01",
    "validation_labels_available_by": "2025-06-01",

    "model_selection_date": "2025-06-01",

    "test_signup_start": "2025-04-01",
    "test_signup_end_exclusive": "2025-08-01",
    "test_labels_available_by": "2026-01-01",
    "positive_class": 1,
    "test_metrics": {
        key: float(value)
        for key, value in test_metrics.items()
        if key not in ["model"]
    },
    "evaluation_note": (
        "The March 2025 onward cohort was evaluated in earlier "
        "experiments. Treat these results as exploratory, not as "
        "an untouched final benchmark."
        "Chronological cohort evaluation. The test cohort uses "
        "April-July 2025 signups, with feature windows available "
        "after model selection on June 1, 2025. Results are "
        "exploratory and should not be described as an untouched "
        "benchmark if these cohorts have been evaluated previously."
    ),
}

candidate_summary_path = (
    REPORT_DIR / "training_summary_candidate.json"
)

with open(candidate_summary_path, "w") as file:
    json.dump(summary, file, indent=2)

print("Candidate summary saved:", candidate_summary_path)

print("\nSaved candidate model:",
      MODEL_DIR / "churn_model_candidate.joblib")

print("Saved candidate validation results:",
      REPORT_DIR / "validation_threshold_results_candidate.csv")

print("Saved candidate test metrics:",
      REPORT_DIR / "final_test_metrics_candidate.csv")

print("Saved candidate summary:",
      REPORT_DIR / "training_summary_candidate.json")
