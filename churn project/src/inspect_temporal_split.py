
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"

df = pd.read_csv(DATA_PATH)
df["signup_date"] = pd.to_datetime(df["signup_date"])

print("\n--- Churn rate by usage-month count ---")
usage_report = (
    df.groupby("usage_months")["target_churn"]
    .agg(customers="size", churners="sum", churn_rate="mean")
)
usage_report["churn_rate_pct"] = usage_report["churn_rate"] * 100
print(usage_report.round(3).to_string())

print("\n--- Signup cohort counts and churn rates ---")
df["signup_cohort"] = df["signup_date"].dt.to_period("M").astype(str)

cohort_report = (
    df.groupby("signup_cohort")["target_churn"]
    .agg(customers="size", churners="sum", churn_rate="mean")
)
cohort_report["churn_rate_pct"] = cohort_report["churn_rate"] * 100
print(cohort_report.round(3).to_string())

print("\n--- Customers with only one usage month ---")
one_month = df[df["usage_months"] == 1]

columns = [
    "customer_id",
    "signup_date",
    "target_churn",
    "plan_type",
    "plan_tier",
    "total_workouts",
    "total_minutes",
    "total_classes",
    "total_support_tickets",
]
print(one_month[columns].head(15).to_string(index=False))

print("\n--- Suggested chronological split candidates ---")
for cutoff in ["2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01"]:
    cutoff_date = pd.Timestamp(cutoff)
    train = df[df["signup_date"] < cutoff_date]
    test = df[df["signup_date"] >= cutoff_date]

    print(f"\nCutoff: {cutoff}")
    for name, part in [("Earlier/train", train), ("Later/test", test)]:
        if part.empty:
            print(f"{name}: no customers")
            continue

        print(
            f"{name}: n={len(part)}, "
            f"churners={int(part['target_churn'].sum())}, "
            f"churn_rate={part['target_churn'].mean():.1%}, "
            f"signup_range={part['signup_date'].min().date()} "
            f"to {part['signup_date'].max().date()}"
        )
