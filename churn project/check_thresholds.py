import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

# Load dataset
df = pd.read_csv("data/processed/churn_features.csv")
df["signup_date"] = pd.to_datetime(df["signup_date"])

# Prepare model features
drop_columns = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

X = df.drop(columns=drop_columns).copy()
X["signup_month"] = df["signup_date"].dt.month

# Actual labels and saved model
y = df["target_churn"].astype(int)
model = joblib.load("models/churn_model_candidate.joblib")

# Calculate churn probabilities once
probabilities = model.predict_proba(X)[:, 1]

# Compare thresholds
results = []

for threshold in [0.30, 0.40, 0.50, 0.60, 0.70]:
    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "threshold": threshold,
        "flagged_customers": int(predictions.sum()),
        "precision": round(
            precision_score(y, predictions, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y, predictions, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y, predictions, zero_division=0), 3
        ),
    })

results_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print(results_df.to_string(index=False))

print(
    "\nWARNING: These are full-dataset diagnostics, "
    "not unbiased performance estimates."
)
