from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "churn_features.csv"
MODEL_PATH = ROOT / "models" / "churn_model_logistic_candidate.joblib"
METADATA_PATH = ROOT / "models" / "churn_model_logistic_candidate.json"

DROP_COLUMNS = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

EXPECTED_FEATURES = [
    "plan_type",
    "plan_tier",
    "monthly_price",
    "acquisition_channel",
    "primary_device",
    "age_group",
    "total_workouts",
    "avg_workouts",
    "total_minutes",
    "avg_minutes",
    "total_classes",
    "total_support_tickets",
    "avg_support_tickets",
    "has_missing_minutes",
    "signup_month",
]


def main():
    print("=" * 65)
    print("CHURNSHIELD AI - LOGISTIC CANDIDATE VERIFICATION")
    print("=" * 65)

    for path in [DATA_PATH, MODEL_PATH, METADATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")
        print(f"FOUND: {path.name}")

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("status") != "candidate_not_production":
        raise ValueError("Unexpected model status.")

    if metadata.get("threshold") != 0.15:
        raise ValueError("Unexpected decision threshold.")

    if metadata.get("features") != EXPECTED_FEATURES:
        raise ValueError(
            "Metadata feature list does not match the expected feature list."
        )

    df = pd.read_csv(DATA_PATH)

    if "target_churn" not in df.columns:
        raise ValueError("target_churn is missing from the feature dataset.")

    if "signup_date" not in df.columns:
        raise ValueError("signup_date is missing from the feature dataset.")

    X = df.drop(columns=DROP_COLUMNS, errors="ignore").copy()
    X["signup_month"] = pd.to_datetime(
        df["signup_date"], errors="raise"
    ).dt.month

    missing_features = sorted(set(EXPECTED_FEATURES) - set(X.columns))
    unexpected_features = sorted(set(X.columns) - set(EXPECTED_FEATURES))

    if missing_features or unexpected_features:
        raise ValueError(
            f"Feature mismatch.\n"
            f"Missing: {missing_features}\n"
            f"Unexpected: {unexpected_features}"
        )

    X = X[EXPECTED_FEATURES]

    model = joblib.load(MODEL_PATH)

    probabilities = model.predict_proba(X)[:, 1]

    if len(probabilities) != len(df):
        raise ValueError("Prediction count does not match dataset row count.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Predictions contain non-finite values.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted probabilities are outside [0, 1].")

    predictions = (probabilities >= metadata["threshold"]).astype(int)

    print("\nVERIFICATION RESULTS")
    print("-" * 65)
    print(f"Metadata status:       {metadata['status']}")
    print(f"Decision threshold:    {metadata['threshold']:.2f}")
    print(f"Feature count:         {len(EXPECTED_FEATURES)}")
    print(f"Dataset rows checked:  {len(df)}")
    print(f"Predictions generated: {len(probabilities)}")
    print(f"Flagged customers:     {predictions.sum()}")
    print(f"Minimum risk score:    {probabilities.min():.4f}")
    print(f"Maximum risk score:    {probabilities.max():.4f}")
    print(f"Average risk score:    {probabilities.mean():.4f}")

    print("\nPASS: Candidate loaded and produced valid probabilities.")
    print("NOTE: This verifies technical compatibility, not production readiness.")


if __name__ == "__main__":
    main()
