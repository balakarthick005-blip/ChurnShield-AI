
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports" / "eda"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned data
subscriptions = pd.read_csv(
    DATA_DIR / "subscriptions_clean.csv",
    parse_dates=["signup_date", "churn_date"]
)

usage = pd.read_csv(
    DATA_DIR / "usage_clean.csv",
    parse_dates=["month"]
)

sns.set_theme(style="whitegrid")

# 1. Dataset overview
print("=" * 55)
print("CHURNSHIELD AI - EDA REPORT")
print("=" * 55)

print("\nSubscription shape:", subscriptions.shape)
print("Usage shape:", usage.shape)

# 2. Churn distribution
print("\n--- Churn distribution ---")
churn_counts = subscriptions["churned"].value_counts()
print(churn_counts)

print("\nChurn percentage:")
print(
    (subscriptions["churned"].value_counts(normalize=True) * 100)
    .round(2)
)

plt.figure(figsize=(7, 5))
sns.countplot(
    data=subscriptions,
    x="churned",
    hue="churned",
    order=["no", "yes"],
    legend=False
)
plt.title("Customer Churn Distribution")
plt.xlabel("Churned")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(REPORT_DIR / "churn_distribution.png", dpi=150)
plt.close()

# 3. Churn by plan type
print("\n--- Churn by plan type ---")
plan_churn = pd.crosstab(
    subscriptions["plan_type"],
    subscriptions["churned"],
    normalize="index"
) * 100

print(plan_churn.round(2))

plan_churn.plot(kind="bar", figsize=(9, 5))
plt.title("Churn Rate by Plan Type")
plt.xlabel("Plan Type")
plt.ylabel("Percentage of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(REPORT_DIR / "churn_by_plan.png", dpi=150)
plt.close()

# 4. Churn by acquisition channel
print("\n--- Churn by acquisition channel ---")
channel_churn = pd.crosstab(
    subscriptions["acquisition_channel"],
    subscriptions["churned"],
    normalize="index"
) * 100

print(channel_churn.round(2))

# 5. Monthly price comparison
print("\n--- Monthly price by churn status ---")
print(
    subscriptions.groupby("churned")["monthly_price"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(2)
)

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=subscriptions,
    x="churned",
    y="monthly_price",
    hue="churned",
    order=["no", "yes"],
    legend=False
)
plt.title("Monthly Price by Churn Status")
plt.xlabel("Churned")
plt.ylabel("Monthly Price")
plt.tight_layout()
plt.savefig(REPORT_DIR / "price_by_churn.png", dpi=150)
plt.close()

# 6. Missing values
print("\n--- Missing values in usage ---")
print(usage.isna().sum())

print("\n--- Missing activity minutes by churn status ---")
usage_with_target = usage.merge(
    subscriptions[["customer_id", "churned"]],
    on="customer_id",
    how="left",
    validate="many_to_one"
)

print("\n--- Activity-minute missingness by churn status ---")

missing_report = (
    usage_with_target.groupby("churned")["minutes_active"]
    .agg(
        total_records="size",
        available_values="count"
    )
)

missing_report["missing_values"] = (
    missing_report["total_records"]
    - missing_report["available_values"]
)

missing_report["missing_percentage"] = (
    missing_report["missing_values"]
    / missing_report["total_records"]
    * 100
).round(2)

print(missing_report)


print("\n--- Monthly usage records ---")
print(
    usage.groupby("month")
    .size()
    .sort_index()
    .to_string()
)

print("\n--- Usage summary ---")
print(
    usage[
        [
            "workouts_completed",
            "minutes_active",
            "classes_booked",
            "support_tickets"
        ]
    ].describe().round(2)
)

print("\n--- Churn date availability ---")
print(
    subscriptions.groupby("churned")["churn_date"]
    .apply(lambda values: values.notna().sum())
)

print("\n--- Leakage warning ---")
print(
    "Do not use churn_date or cancel_reason as model features. "
    "They reveal information about the churn outcome."
)

print("\nCharts saved to:", REPORT_DIR)
print("EDA completed.")
