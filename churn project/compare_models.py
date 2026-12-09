import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

# --------------------------------------------------
# 1. Load the dataset
# --------------------------------------------------
DATA_PATH = "data/processed/churn_features.csv"

df = pd.read_csv(DATA_PATH)
df["signup_date"] = pd.to_datetime(df["signup_date"])

# --------------------------------------------------
# 2. Prepare model features
# --------------------------------------------------
drop_columns = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

X = df.drop(columns=drop_columns).copy()
X["signup_month"] = df["signup_date"].dt.month

y = df["target_churn"].astype(int)

# --------------------------------------------------
# 3. Load saved models
# --------------------------------------------------
models = {
    "Random Forest": {
        "path": "models/churn_model_candidate.joblib",
        "threshold": 0.40,
    },
    "Logistic Regression": {
        "path": "models/churn_model_logistic_candidate.joblib",
        "threshold": 0.15,
    },
}

results = []

# --------------------------------------------------
# 4. Evaluate both models on the same rows
# --------------------------------------------------
for model_name, config in models.items():
    print(f"\nEvaluating {model_name}...")

    model = joblib.load(config["path"])
    threshold = config["threshold"]

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "Model": model_name,
        "Threshold": threshold,
        "Customers": len(y),
        "Accuracy": round(accuracy_score(y, predictions), 4),
        "Precision": round(
            precision_score(y, predictions, zero_division=0), 4
        ),
        "Recall": round(
            recall_score(y, predictions, zero_division=0), 4
        ),
        "F1": round(f1_score(y, predictions, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y, probabilities), 4),
        "PR-AUC": round(average_precision_score(y, probabilities), 4),
        "Brier Score": round(brier_score_loss(y, probabilities), 4),
        "Flagged Customers": int(predictions.sum()),
    })

# --------------------------------------------------
# 5. Display and save the comparison
# --------------------------------------------------
comparison = pd.DataFrame(results)

print("\n" + "=" * 90)
print("CHURNSHIELD AI — MODEL COMPARISON")
print("=" * 90)
print(comparison.to_string(index=False))

output_path = "reports/models/model_comparison_diagnostic.csv"
comparison.to_csv(output_path, index=False)

print(f"\nReport saved to: {output_path}")
print(
    "\nWARNING: These are full-dataset diagnostic metrics, "
    "not unbiased estimates of future performance."
)
print(
    "The models use different decision thresholds, so precision, "
    "recall, and F1 are not a same-threshold comparison."
)
