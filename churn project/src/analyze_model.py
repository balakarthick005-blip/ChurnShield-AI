from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_DIR / "data" / "processed" / "churn_features.csv"
)

REPORT_DIR = PROJECT_DIR / "reports" / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Compare the same thresholds used in train_model.py.
THRESHOLDS = [i / 100 for i in range(10, 91, 5)]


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
# RECREATE CHRONOLOGICAL SPLIT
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

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_val = X.loc[validation_mask]
y_val = y.loc[validation_mask]

if X_train.empty or X_val.empty:
    raise ValueError("Training or validation dataset is empty.")

if y_train.nunique() < 2 or y_val.nunique() < 2:
    raise ValueError(
        "Training and validation must contain both target classes."
    )

print("\n--- Dataset verification ---")
print(f"Training rows: {len(X_train)}")
print(f"Validation rows: {len(X_val)}")


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

numeric_features = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()


def make_pipeline(classifier):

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

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


# --------------------------------------------------
# DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": make_pipeline(
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    ),
    "Random Forest": make_pipeline(
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    ),
}


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

comparison_results = []
fitted_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)
    fitted_models[name] = model

    probabilities = model.predict_proba(X_val)[:, 1]

    best_result = None

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        result = {
            "model": name,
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
            "accuracy": accuracy_score(
                y_val, predictions
            ),
            "roc_auc": roc_auc_score(
                y_val, probabilities
            ),
            "pr_auc": average_precision_score(
                y_val, probabilities
            ),
        }

        comparison_results.append(result)

        # Select each model's best threshold using validation F1.
        if best_result is None:
            best_result = result

        elif (
            result["f1"] > best_result["f1"]
            or (
                result["f1"] == best_result["f1"]
                and abs(result["threshold"] - 0.50)
                < abs(best_result["threshold"] - 0.50)
            )
        ):
            best_result = result

    print(
        f"{name}: best threshold={best_result['threshold']:.2f}, "
        f"F1={best_result['f1']:.4f}"
    )


comparison_df = pd.DataFrame(comparison_results)

comparison_path = (
    REPORT_DIR / "model_comparison_validation.csv"
)

comparison_df.to_csv(comparison_path, index=False)

# One best-threshold result per model.
best_by_model = (
    comparison_df
    .sort_values(
        ["f1"],
        ascending=False
    )
    .groupby("model", sort=False)
    .head(1)
    .sort_values("f1", ascending=False)
    .reset_index(drop=True)
)

print("\n--- Best validation result for each model ---")
print(best_by_model.round(4).to_string(index=False))

print("\nComparison saved to:")
print(comparison_path)


# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

# Use the best model selected from validation results.
selected_name = best_by_model.iloc[0]["model"]
selected_model = fitted_models[selected_name]

print(f"\nCalculating feature importance for {selected_name}...")

# Permutation importance measures how much validation PR-AUC
# decreases when each original input feature is shuffled.
importance = permutation_importance(
    estimator=selected_model,
    X=X_val,
    y=y_val,
    scoring="average_precision",
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

importance_df = pd.DataFrame({
    "feature": X_val.columns,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std,
})

importance_df = importance_df.sort_values(
    "importance_mean",
    ascending=False,
).reset_index(drop=True)

importance_path = (
    REPORT_DIR / "feature_importance_validation.csv"
)

importance_df.to_csv(importance_path, index=False)

print("\n--- Top 10 features ---")
print(
    importance_df.head(10).round(5).to_string(index=False)
)

print("\nFeature importance saved to:")
print(importance_path)

print("\nAnalysis completed successfully.")