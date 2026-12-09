
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw" / "customer-churn-analysis"

subscriptions = pd.read_csv(RAW_DIR / "subscriptions.csv")
usage = pd.read_csv(RAW_DIR / "usage.csv")

print("\n========== SUBSCRIPTION CHECKS ==========")

print("Unique customer IDs:",
      subscriptions["customer_id"].nunique())

print("Duplicate customer IDs:",
      subscriptions["customer_id"].duplicated().sum())

print("\nChurn label counts:")
print(subscriptions["churned"].value_counts(dropna=False))

print("\nChurn label proportions:")
print(
    subscriptions["churned"]
    .value_counts(normalize=True, dropna=False)
    .round(4)
)

print("\nChurn date present by label:")
print(
    pd.crosstab(
        subscriptions["churned"],
        subscriptions["churn_date"].notna(),
        margins=True
    )
)

print("\nCancellation reason present by label:")
print(
    pd.crosstab(
        subscriptions["churned"],
        subscriptions["cancel_reason"].notna(),
        margins=True
    )
)

print("\nSignup date range:")
print(
    pd.to_datetime(
        subscriptions["signup_date"], errors="coerce"
    ).agg(["min", "max"])
)

print("\nChurn date range:")
print(
    pd.to_datetime(
        subscriptions["churn_date"], errors="coerce"
    ).agg(["min", "max"])
)

print("\n========== USAGE CHECKS ==========")

print("Unique customer IDs:", usage["customer_id"].nunique())

print("Duplicate customer-month pairs:",
      usage.duplicated(["customer_id", "month"]).sum())

print("Fully duplicated rows:", usage.duplicated().sum())

print("\nMonth range:")
print(usage["month"].sort_values().agg(["min", "max"]))

print("\nMissing activity minutes by month:")
print(
    usage.assign(
        month_parsed=pd.to_datetime(
            usage["month"], errors="coerce"
        )
    )
    .groupby("month_parsed")["minutes_active"]
    .agg(total_rows="size", missing="count")
    .assign(
        missing=lambda x: x["total_rows"] - x["missing"]
    )
    .tail(12)
)

print("\n========== CUSTOMER COVERAGE ==========")

subscription_ids = set(subscriptions["customer_id"])
usage_ids = set(usage["customer_id"])

print("Subscription customers without usage:",
      len(subscription_ids - usage_ids))

print("Usage customers absent from subscriptions:",
      len(usage_ids - subscription_ids))

print("\n========== CHECK COMPLETE ==========")
