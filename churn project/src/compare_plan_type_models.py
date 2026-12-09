
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_DIR / "data" / "processed" / "churn_features.csv"
)

REPORT_DIR = PROJECT_DIR / "reports" / "models"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [i / 100 for i in range(10, 91, 5)]
RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
df["signup_date"] = pd.to_datetime(
    df["signup_date"], errors="raise"
)

TARGET = "target_churn"

DROP_COLUMNS = [
    "customer_id",
    TARGET,
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

X = df.drop(columns=DROP_COLUMNS).copy()
y = df[TARGET].astype(int)

X["signup_month"] = df["signup_date"].dt.month


# --------------------------------------------------
# CHRONOLOGICAL TRAIN / VALIDATION SPLIT
# --------------------------------------------------

signup_month = df["signup_date"].dt.to_period("M")
outcome_end_month = signup_month + 5

label_available_date = (
    outcome_end_month + 1
).dt.to_timestamp()

train_mask = (
    (signup_month >= "2024-07")
    & (signup_month < "2024-10")
    & (label_available_date <= pd.Timestamp("2025-03-01"))
)

validation_mask = (
    (signup_month >= "2024-10")
    & (signup_month < "2024-12")
    & (label_available_date <= pd.Timestamp("2025-06-01"))
)

X_train = X.loc[train_mask].copy()
y_train = y.loc[train_mask].copy()

X_val = X.loc[validation_mask].copy()
y_val = y.loc[validation_mask].copy()

if X_train.empty or X_val.empty:
    raise ValueError("Training or validation split is empty.")

if y_train.nunique() != 2 or y_val.nunique() != 2:
    raise ValueError("Both splits must contain both target classes.")

print("\n--- Dataset sizes ---")
print(f"Training: {len(X_train)}")
print(f"Validation: {len(X_val)}")


# --------------------------------------------------
# FOUR CONTROLLED EXPERIMENTS
# --------------------------------------------------

experiments = [
    ("Random Forest", True),
    ("Random Forest", False),
    ("Logistic Regression", True),
    ("Logistic Regression", False),
]

results = []
fitted_models = {}


for model_name, use_plan_type in experiments:

    experiment_name = (
        f"{model_name} - "
        f"{'All features' if use_plan_type else 'Without plan_type'}"
    )

    print(f"\nRunning: {experiment_name}")

    # Keep every feature except plan_type in the ablation experiment.
    if use_plan_type:
        train_features = X_train.copy()
        val_features = X_val.copy()
    else:
        train_features = X_train.drop(
            columns=["plan_type"]
        ).copy()

        val_features = X_val.drop(
            columns=["plan_type"]
        ).copy()

    numeric_features = train_features.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = train_features.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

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
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ]),
            categorical_features,
        ),
    ])

    if model_name == "Random Forest":
        classifier = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        classifier = LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

    model.fit(train_features, y_train)

    probabilities = model.predict_proba(val_features)[:, 1]

    # Rank metrics do not depend on the decision threshold.
    validation_roc_auc = roc_auc_score(y_val, probabilities)
    validation_pr_auc = average_precision_score(
        y_val, probabilities
    )

    best_result = None

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        current = {
            "experiment": experiment_name,
            "model": model_name,
            "plan_type_included": use_plan_type,
            "threshold": threshold,
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "roc_auc": validation_roc_auc,
            "pr_auc": validation_pr_auc,
        }

        results.append(current)

        # Highest F1 wins; ties prefer threshold closest to 0.50.
        if best_result is None:
            best_result = current
        elif (
            current["f1"] > best_result["f1"]
            or (
                current["f1"] == best_result["f1"]
                and abs(current["threshold"] - 0.50)
                < abs(best_result["threshold"] - 0.50)
            )
        ):
            best_result = current

    fitted_models[experiment_name] = model

    print(
        f"Best threshold: {best_result['threshold']:.2f} | "
        f"Precision: {best_result['precision']:.4f} | "
        f"Recall: {best_result['recall']:.4f} | "
        f"F1: {best_result['f1']:.4f} | "
        f"ROC-AUC: {best_result['roc_auc']:.4f} | "
        f"PR-AUC: {best_result['pr_auc']:.4f}"
    )


# --------------------------------------------------
# SAVE VALIDATION RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

all_results_path = (
    REPORT_DIR / "plan_type_ablation_all_thresholds.csv"
)

results_df.to_csv(all_results_path, index=False)

best_by_experiment = (
    results_df
    .sort_values(
        ["f1", "threshold"],
        ascending=[False, True],
    )
    .assign(
        distance_from_050=lambda data:
        (data["threshold"] - 0.50).abs()
    )
    .sort_values(
        ["experiment", "f1", "distance_from_050"],
        ascending=[True, False, True],
    )
    .groupby("experiment", sort=False)
    .head(1)
    .reset_index(drop=True)
)

best_results_path = (
    REPORT_DIR / "plan_type_ablation_best_results.csv"
)

best_by_experiment.to_csv(
    best_results_path, index=False
)

print("\n--- Best validation results by experiment ---")

print(
    best_by_experiment[
        [
            "experiment",
            "threshold",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
        ]
    ].round(4).to_string(index=False)
)

print("\nReports saved:")
print(all_results_path)
print(best_results_path)

print("\nExperiment completed.")
