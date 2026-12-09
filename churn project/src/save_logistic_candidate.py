
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


# ============================================================
# CHURNSHIELD AI - SAVE SEPARATE LOGISTIC REGRESSION CANDIDATE
# Does not overwrite the existing dashboard model.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"
OUTPUT_MODEL = PROJECT_DIR / "models" / "churn_model_logistic_candidate.joblib"
SUMMARY_PATH = (
    PROJECT_DIR
    / "reports"
    / "models"
    / "fair_comparison"
    / "fair_comparison_summary.json"
)

TARGET = "target_churn"
THRESHOLD = 0.15

DROP_COLUMNS = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]


def main():
    print("=" * 72)
    print("CHURNSHIELD AI - SAVE LOGISTIC REGRESSION CANDIDATE")
    print("=" * 72)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Feature dataset not found: {DATA_PATH}")

    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Fair comparison summary not found: {SUMMARY_PATH}")

    df = pd.read_csv(DATA_PATH, parse_dates=["signup_date"])

    with open(SUMMARY_PATH, "r", encoding="utf-8") as file:
        comparison_summary = json.load(file)

    if comparison_summary.get("status") != "exploratory_fair_model_comparison":
        raise ValueError("Unexpected fair-comparison summary status.")

    expected_threshold = comparison_summary["selected_thresholds"]["Logistic Regression"]
    if not np.isclose(expected_threshold, THRESHOLD):
        raise ValueError(
            f"Expected threshold {expected_threshold}, but script uses {THRESHOLD}."
        )

    required = set(DROP_COLUMNS + ["signup_date"])
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Required columns missing: {sorted(missing)}")

    if df["signup_date"].isna().any():
        raise ValueError("Missing signup dates detected.")

    if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only binary 0/1 labels.")

    if df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs detected.")

    # Match the temporal training cohort in fair_model_comparison.py.
    signup_month = df["signup_date"].dt.to_period("M")
    outcome_end_month = signup_month + 5
    train_mask = outcome_end_month < pd.Period("2025-06", freq="M")

    train_df = df.loc[train_mask].copy()

    if train_df.empty or train_df[TARGET].nunique() != 2:
        raise ValueError("Training cohort must contain both target classes.")

    X_train = train_df.drop(columns=DROP_COLUMNS).copy()
    X_train["signup_month"] = train_df["signup_date"].dt.month
    y_train = train_df[TARGET].astype(int)

    numeric_columns = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_columns = [
        column for column in X_train.columns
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

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=2000, random_state=42),
            ),
        ]
    )

    model.fit(X_train, y_train)

    # Reproduce the validation and test cohorts for a consistency check.
    validation_mask = (
        (outcome_end_month >= pd.Period("2025-06", freq="M"))
        & (outcome_end_month < pd.Period("2025-09", freq="M"))
    )

    test_mask = (
        (outcome_end_month >= pd.Period("2025-09", freq="M"))
        & (outcome_end_month < pd.Period("2026-01", freq="M"))
    )

    validation_df = df.loc[validation_mask].copy()
    test_df = df.loc[test_mask].copy()

    def prepare_features(frame):
        features = frame.drop(columns=DROP_COLUMNS).copy()
        features["signup_month"] = frame["signup_date"].dt.month
        return features

    X_validation = prepare_features(validation_df)
    X_test = prepare_features(test_df)

    validation_probability = model.predict_proba(X_validation)[:, 1]
    test_probability = model.predict_proba(X_test)[:, 1]

    validation_prediction = (validation_probability >= THRESHOLD).astype(int)
    test_prediction = (test_probability >= THRESHOLD).astype(int)

    validation_f1 = float(
        2
        * (
            (validation_prediction * validation_df[TARGET].to_numpy()).sum()
        )
        / max(
            validation_prediction.sum() + validation_df[TARGET].sum(),
            1,
        )
    )

    metrics = {
        "model": "Logistic Regression",
        "status": "candidate_not_production",
        "threshold": THRESHOLD,
        "training_customers": int(len(train_df)),
        "validation_customers": int(len(validation_df)),
        "test_customers": int(len(test_df)),
        "validation_f1_at_threshold": validation_f1,
        "validation_roc_auc": float(
            roc_auc_score(validation_df[TARGET], validation_probability)
        ),
        "validation_pr_auc": float(
            average_precision_score(validation_df[TARGET], validation_probability)
        ),
        "validation_brier_score": float(
            brier_score_loss(validation_df[TARGET], validation_probability)
        ),
        "test_roc_auc": float(
            roc_auc_score(test_df[TARGET], test_probability)
        ),
        "test_pr_auc": float(
            average_precision_score(test_df[TARGET], test_probability)
        ),
        "test_brier_score": float(
            brier_score_loss(test_df[TARGET], test_probability)
        ),
        "features": list(X_train.columns),
        "caveat": (
            "Exploratory candidate. The cohorts have been examined before; "
            "not an untouched final benchmark. Verify feature availability "
            "at the intended prediction time before deployment."
        ),
    }

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT_MODEL)

    output_summary = OUTPUT_MODEL.with_suffix(".json")
    with open(output_summary, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Load the saved artifact and verify that it can score the same features.
    reloaded_model = joblib.load(OUTPUT_MODEL)
    reloaded_probability = reloaded_model.predict_proba(X_test)[:, 1]

    if not np.allclose(test_probability, reloaded_probability):
        raise RuntimeError("Saved model predictions differ after reloading.")

    print(f"\nTraining customers: {len(train_df)}")
    print(f"Validation customers: {len(validation_df)}")
    print(f"Test customers: {len(test_df)}")
    print(f"Selected threshold: {THRESHOLD:.2f}")

    print("\nValidation metrics:")
    print(f"  ROC-AUC: {metrics['validation_roc_auc']:.4f}")
    print(f"  PR-AUC: {metrics['validation_pr_auc']:.4f}")
    print(f"  Brier score: {metrics['validation_brier_score']:.4f}")

    print("\nExploratory test metrics:")
    print(f"  ROC-AUC: {metrics['test_roc_auc']:.4f}")
    print(f"  PR-AUC: {metrics['test_pr_auc']:.4f}")
    print(f"  Brier score: {metrics['test_brier_score']:.4f}")

    print("\nSaved candidate model:")
    print(OUTPUT_MODEL)
    print("\nSaved candidate metadata:")
    print(output_summary)

    print("\nReload verification: PASSED")
    print("Existing dashboard model was not modified.")


if __name__ == "__main__":
    main()
