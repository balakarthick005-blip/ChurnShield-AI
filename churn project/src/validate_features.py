
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"

df = pd.read_csv(DATA_PATH)

print("--- Feature validation ---")
print("Shape:", df.shape)
print("Duplicate customer IDs:", df["customer_id"].duplicated().sum())
print("Missing targets:", df["target_churn"].isna().sum())
print("Unexpected target values:", sorted(set(df["target_churn"]) - {0, 1}))

forbidden_columns = {
    "churn_date",
    "cancel_reason",
    "churned",
    "churn_month",
    "outcome_start_month",
    "outcome_end_month",
}

present_forbidden = forbidden_columns.intersection(df.columns)
print("Potential leakage columns present:", sorted(present_forbidden))

print("\n--- Missing numeric features ---")
numeric_columns = df.select_dtypes(include="number").columns
print(df[numeric_columns].isna().sum().to_string())

print("\n--- Target balance ---")
print(df["target_churn"].value_counts())
print((df["target_churn"].value_counts(normalize=True) * 100).round(2))

print("\n--- Validation checks ---")
assert not df["customer_id"].duplicated().any()
assert df["target_churn"].notna().all()
assert set(df["target_churn"].unique()).issubset({0, 1})
assert not present_forbidden

print("Basic validation passed.")
