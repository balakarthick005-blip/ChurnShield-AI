from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "churn_features.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
OUTPUT_PATH = ROOT / "reports" / "models" / "temporal_performance.csv"

TARGET = "target_churn"

DROP_COLUMNS = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]


def evaluate_cohort(model, cohort):
    y = cohort[TARGET].astype(int)

    # Skip cohorts with no target variation.
    if y.nunique() < 2:
        return {
            "customers": len(cohort),
            "churn_rate": y.mean(),
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "brier_score": np.nan,
            "note": "Only one target class",
        }

    X = cohort.drop(columns=DROP_COLUMNS, errors="ignore")

    probabilities = model.predict_proba(X)[:, 1]

    return {
        "customers": len(cohort),
        "churn_rate": y.mean(),
        "roc_auc": roc_auc_score(y, probabilities),
        "pr_auc": average_precision_score(y, probabilities),
        "brier_score": brier_score_loss(y, probabilities),
        "note": "",
    }


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["signup_date"])

    # Recreate signup_month exactly as a calendar month number,
    # matching the transformation used in the previous scripts.
    df["signup_month"] = df["signup_date"].dt.month

    model = joblib.load(MODEL_PATH)

    # Group customers into calendar quarters.
    df["signup_quarter"] = df["signup_date"].dt.to_period("Q").astype(str)

    results = []

    for quarter, cohort in df.groupby("signup_quarter", sort=True):
        metrics = evaluate_cohort(model, cohort)
        metrics["signup_quarter"] = quarter
        results.append(metrics)

    report = pd.DataFrame(results)

    column_order = [
        "signup_quarter",
        "customers",
        "churn_rate",
        "roc_auc",
        "pr_auc",
        "brier_score",
        "note",
    ]

    report = report[column_order]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_PATH, index=False)

    print("\n--- Temporal Model Evaluation ---")
    print(report.round(4).to_string(index=False))

    print(f"\nSaved report to: {OUTPUT_PATH}")

    print(
        "\nIMPORTANT: This is a diagnostic cohort analysis. "
        "It does not replace a final untouched temporal test."
    )


if __name__ == "__main__":
    main()
