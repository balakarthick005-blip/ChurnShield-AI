from pathlib import Path

import joblib
import pandas as pd

DATA_PATH = Path("data/processed/churn_features.csv")

MODEL_PATHS = [
    Path("models/churn_model_candidate.joblib"),
    Path("models/churn_model_logistic_candidate.joblib"),
]

DROP_COLUMNS = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]


def main():
    df = pd.read_csv(DATA_PATH).head(5)

    if "signup_date" in df.columns:
        df["signup_month"] = pd.to_datetime(df["signup_date"]).dt.month

    X = df.drop(columns=DROP_COLUMNS, errors="ignore")

    for model_path in MODEL_PATHS:
        if not model_path.is_file():
            raise FileNotFoundError(f"Model not found: {model_path}")

        model = joblib.load(model_path)
        probabilities = model.predict_proba(X)

        assert probabilities.shape == (len(X), 2), (
            f"Unexpected prediction shape for {model_path}: "
            f"{probabilities.shape}"
        )
        assert ((probabilities >= 0) & (probabilities <= 1)).all(), (
            f"Probabilities outside [0, 1] for {model_path}"
        )

        print(f"PASS: {model_path}")
        print(f"  Prediction shape: {probabilities.shape}")
        print(f"  First churn probability: {probabilities[0, 1]:.4f}")


if __name__ == "__main__":
    main()