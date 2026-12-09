from pathlib import Path

import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "churn_features.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

TARGET = "target_churn"

DROP_COLUMNS = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]


def prepare_features(df):
    df = df.copy()

    df["signup_date"] = pd.to_datetime(df["signup_date"])
    df["signup_month"] = df["signup_date"].dt.month

    X = df.drop(columns=DROP_COLUMNS, errors="ignore")
    y = df[TARGET].astype(int)

    return X, y


def build_pipeline(X, random_forest_params):
    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    return Pipeline([
        ("preprocessor", preprocessing),
        ("model", RandomForestClassifier(**random_forest_params)),
    ])


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["signup_date"])

    # Match the existing temporal split.
    train = df[df["signup_date"] < "2025-01-01"].copy()

    validation = df[
        (df["signup_date"] >= "2025-01-01")
        & (df["signup_date"] < "2025-03-01")
    ].copy()

    X_train, y_train = prepare_features(train)
    X_validation, y_validation = prepare_features(validation)

    # Load the saved model to retrieve its Random Forest settings.
    original_model = joblib.load(MODEL_PATH)
    original_rf = original_model.named_steps["classifier"]

    # Evaluate the existing model with all features.
    original_probabilities = original_model.predict_proba(
        X_validation
    )[:, 1]

    # Remove plan_type from both datasets.
    X_train_without_plan = X_train.drop(
        columns=["plan_type"]
    )

    X_validation_without_plan = X_validation.drop(
        columns=["plan_type"]
    )

    # Build a new pipeline with preprocessing fitted only on training data.
    params = original_rf.get_params()

    model_without_plan = build_pipeline(
        X_train_without_plan,
        params,
    )

    model_without_plan.fit(
        X_train_without_plan,
        y_train,
    )

    without_plan_probabilities = model_without_plan.predict_proba(
        X_validation_without_plan
    )[:, 1]

    results = pd.DataFrame([
        {
            "model": "Random Forest - all features",
            "roc_auc": roc_auc_score(
                y_validation,
                original_probabilities,
            ),
            "pr_auc": average_precision_score(
                y_validation,
                original_probabilities,
            ),
        },
        {
            "model": "Random Forest - without plan_type",
            "roc_auc": roc_auc_score(
                y_validation,
                without_plan_probabilities,
            ),
            "pr_auc": average_precision_score(
                y_validation,
                without_plan_probabilities,
            ),
        },
    ])

    print("\n--- Plan Type Ablation Experiment ---")
    print(results.round(4).to_string(index=False))

    print("\nTraining customers:", len(train))
    print("Validation customers:", len(validation))
    print(f"Validation churn rate: {y_validation.mean():.1%}")

    print(
        "\nNote: This is a diagnostic experiment. "
        "The saved model was not modified."
    )


if __name__ == "__main__":
    main()
