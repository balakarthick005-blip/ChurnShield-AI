
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw" / "customer-churn-analysis"

subscriptions = pd.read_csv(RAW_DIR / "subscriptions.csv")
usage = pd.read_csv(RAW_DIR / "usage.csv")

# Parse dates into proper datetime values.
subscriptions["signup_date"] = pd.to_datetime(
    subscriptions["signup_date"], errors="coerce"
)
subscriptions["churn_date"] = pd.to_datetime(
    subscriptions["churn_date"], errors="coerce"
)
usage["usage_month"] = pd.to_datetime(
    usage["month"] + "-01", errors="coerce"
)

print("\n========== DUPLICATE INVESTIGATION ==========")

duplicate_mask = usage.duplicated(
    subset=["customer_id", "month"], keep=False
)

print("Rows involved in repeated customer-month pairs:",
      duplicate_mask.sum())

print("\nSample repeated records:")
print(
    usage.loc[duplicate_mask]
    .sort_values(["customer_id", "month"])
    .head(20)
    .to_string(index=False)
)

print("\nAre all repeated customer-month rows identical?")
duplicate_groups = usage.loc[duplicate_mask].groupby(
    ["customer_id", "month"], dropna=False
)
print(
    duplicate_groups.nunique(dropna=False)
    .drop(columns=[], errors="ignore")
    .head(10)
)

print("\n========== TIMING INVESTIGATION ==========")

merged = usage.merge(
    subscriptions[
        ["customer_id", "churned", "signup_date", "churn_date"]
    ],
    on="customer_id",
    how="left",
    validate="many_to_one"
)

print("Usage rows with invalid month:",
      merged["usage_month"].isna().sum())

print("Usage rows before signup month:",
      (
          merged["usage_month"].dt.to_period("M")
          < merged["signup_date"].dt.to_period("M")
      ).sum())

churned_rows = merged[merged["churned"] == "yes"].copy()

churn_month = churned_rows["churn_date"].dt.to_period("M")
usage_month = churned_rows["usage_month"].dt.to_period("M")

print("\nUsage records for churned customers:", len(churned_rows))

print("Usage rows in churn month:",
      (usage_month == churn_month).sum())

print("Usage rows after churn month:",
      (usage_month > churn_month).sum())

print("Usage rows before churn month:",
      (usage_month < churn_month).sum())

print("\n========== CHURN REASON CHECK ==========")

print(
    subscriptions.groupby("churned")["cancel_reason"]
    .apply(lambda s: s.isna().sum())
    .rename("missing_cancel_reason")
)

print("\n========== INVESTIGATION COMPLETE ==========")
