
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

subscriptions = pd.read_csv(
    DATA_DIR / "subscriptions_clean.csv",
    parse_dates=["signup_date", "churn_date"]
)

usage = pd.read_csv(
    DATA_DIR / "usage_clean.csv",
    parse_dates=["month"]
)

DATA_END = pd.Timestamp("2025-12-31")

# Month when each customer signed up
subscriptions["signup_month"] = (
    subscriptions["signup_date"].dt.to_period("M")
)

# Months between signup and churn
subscriptions["months_to_churn"] = (
    (subscriptions["churn_date"].dt.year
     - subscriptions["signup_date"].dt.year) * 12
    + subscriptions["churn_date"].dt.month
    - subscriptions["signup_date"].dt.month
)

print("--- Observation period ---")
print("Earliest signup:", subscriptions["signup_date"].min())
print("Latest signup:", subscriptions["signup_date"].max())
print("Latest usage month:", usage["month"].max())
print("Latest churn date:", subscriptions["churn_date"].max())

print("\n--- Churn timing ---")
print(
    subscriptions.loc[
        subscriptions["churned"].eq("yes"),
        "months_to_churn"
    ].describe().round(2)
)

print("\n--- Churn within first 3 calendar months ---")
early_churn = (
    subscriptions["churned"].eq("yes")
    & subscriptions["months_to_churn"].lt(3)
)

print("Customers:", int(early_churn.sum()))

print("\n--- Potential eligibility for 3-month prediction design ---")
subscriptions["snapshot_date"] = (
    subscriptions["signup_date"] + pd.DateOffset(months=3)
)

subscriptions["outcome_end"] = (
    subscriptions["snapshot_date"] + pd.DateOffset(months=3)
)

eligible_followup = subscriptions["outcome_end"].le(
    DATA_END + pd.Timedelta(days=1)
)

print(
    "Customers with a complete potential follow-up window:",
    int(eligible_followup.sum())
)

print(
    "Customers without a complete potential follow-up window:",
    int((~eligible_followup).sum())
)

print("\n--- Missing activity minutes ---")
print(
    usage.groupby(usage["month"].dt.to_period("M"))["minutes_active"]
    .agg(total_records="size", available_values="count")
    .assign(
        missing=lambda x: x["total_records"] - x["available_values"]
    )
    .to_string()
)

print("\nTemporal audit completed.")
