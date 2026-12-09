
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"

df = pd.read_csv(DATA_PATH)

print("--- Usage-month distribution ---")
print(df["usage_months"].value_counts(dropna=False).sort_index())

print("\n--- Numeric feature summary ---")
numeric_columns = [
    "monthly_price",
    "usage_months",
    "total_workouts",
    "avg_workouts",
    "total_minutes",
    "avg_minutes",
    "total_classes",
    "total_support_tickets",
    "avg_support_tickets",
]

print(df[numeric_columns].describe().round(2).to_string())

print("\n--- Category values ---")
for column in [
    "plan_type",
    "plan_tier",
    "acquisition_channel",
    "primary_device",
    "age_group",
]:
    if column in df.columns:
        print(f"\n{column}:")
        print(df[column].value_counts(dropna=False).to_string())

