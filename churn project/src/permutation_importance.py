from pathlib import Path

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "churn_features.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
OUTPUT_PATH = ROOT / "reports" / "models" / "permutation_importance.csv"

TARGET = "target_churn"

DROP_COLUMNS = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["signup_date"])

    # Match the temporal validation period used in the earlier
    # reliability evaluation: January and February 2025.
    signup_date = pd.to_datetime(df["signup_date"])

    validation_mask = (
        (signup_date >= "2025-01-01")
        & (signup_date < "2025-03-01")
    )

    validation = df.loc[validation_mask].copy()

    if validation.empty:
        raise ValueError("No validation customers found for Jan-Feb 2025.")

    y = validation[TARGET].astype(int)

    # Recreate the feature expected by the trained model.
    validation["signup_month"] = (
        pd.to_datetime(validation["signup_date"]).dt.month
    )

    X = validation.drop(columns=DROP_COLUMNS, errors="ignore")


    if y.nunique() < 2:
        raise ValueError("Validation data must contain both target classes.")

    model = joblib.load(MODEL_PATH)

    predictions = model.predict_proba(X)[:, 1]
    baseline_auc = roc_auc_score(y, predictions)

    print(f"Validation customers: {len(validation)}")
    print(f"Observed churn rate: {y.mean():.1%}")
    print(f"Baseline ROC-AUC: {baseline_auc:.4f}")

    result = permutation_importance(
        model,
        X,
        y,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(OUTPUT_PATH, index=False)

    print("\n--- Permutation Importance ---")
    print(importance_df.to_string(index=False))

    print(f"\nSaved report to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
