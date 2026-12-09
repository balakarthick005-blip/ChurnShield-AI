
from pathlib import Path
import json

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "churn_model.joblib"
SUMMARY_PATH = (
    PROJECT_DIR / "reports" / "models" / "training_summary.json"
)
DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"

# 1. Check that the required files exist.
for path in [MODEL_PATH, SUMMARY_PATH, DATA_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

# 2. Load the trained model and selected threshold.
model = joblib.load(MODEL_PATH)

with open(SUMMARY_PATH, "r", encoding="utf-8") as file:
    summary = json.load(file)

threshold = float(summary["decision_threshold"])

if not 0 <= threshold <= 1:
    raise ValueError(f"Invalid probability threshold: {threshold}")

# 3. Load a few feature rows for a smoke test.
df = pd.read_csv(DATA_PATH)

drop_columns = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

X = df.drop(columns=drop_columns).copy()
X["signup_month"] = pd.to_datetime(
    df["signup_date"], errors="raise"
).dt.month

# 4. Generate probabilities and apply the saved threshold.
sample_size = min(10, len(X))
sample_X = X.head(sample_size)

probabilities = model.predict_proba(sample_X)[:, 1]
predictions = (probabilities >= threshold).astype(int)

results = pd.DataFrame({
    "customer_id": df.loc[sample_X.index, "customer_id"].values,
    "churn_probability": probabilities,
    "risk_prediction": predictions,
})

results["risk_level"] = results["churn_probability"].apply(
    lambda probability: (
        "High risk" if probability >= threshold else "Lower risk"
    )
)

# 5. Display the smoke-test results.
print("--- ChurnShield AI Prediction Smoke Test ---")
print("Selected model:", summary["selected_model"])
print("Decision threshold:", threshold)
print("Sample rows scored:", sample_size)

print("\n--- Predictions ---")
print(
    results.assign(
        churn_probability=results["churn_probability"].round(4)
    ).to_string(index=False)
)

print("\n--- Checks ---")
assert len(probabilities) == sample_size
assert ((probabilities >= 0) & (probabilities <= 1)).all()
assert (predictions == (probabilities >= threshold).astype(int)).all()

print("PASS: Model loaded successfully.")
print("PASS: Probabilities are within [0, 1].")
print("PASS: Predictions use the saved threshold.")
