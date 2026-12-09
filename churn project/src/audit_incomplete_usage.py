from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

subscriptions = pd.read_csv(
    DATA_DIR / "subscriptions_clean.csv",
    parse_dates=["signup_date", "churn_date"],
)

usage = pd.read_csv(
    DATA_DIR / "usage_clean.csv",
    parse_dates=["month"],
)

features = pd.read_csv(
    DATA_DIR / "churn_features.csv",
)

# Convert dates to calendar months.
subscriptions["signup_month"] = (
    subscriptions["signup_date"].dt.to_period("M")
)

usage["usage_month"] = (
    usage["month"].dt.to_period("M")
)

# Determine how many distinct usage months each customer has
# inside their first three calendar months.
usage_counts = (
    usage.groupby("customer_id")["usage_month"]
    .nunique()
    .rename("total_recorded_months")
)

usage_counts = usage_counts.reindex(
    subscriptions["customer_id"]
).fillna(0).astype(int)

audit = subscriptions[
    [
        "customer_id",
        "signup_date",
        "signup_month",
        "churned",
        "churn_date",
    ]
].copy()

audit = audit.merge(
    usage_counts,
    left_on="customer_id",
    right_index=True,
    how="left",
)

audit["feature_end_month"] = audit["signup_month"] + 2

# Count usage months inside each customer's feature window.
usage_with_signup = usage.merge(
    audit[["customer_id", "signup_month", "feature_end_month"]],
    on="customer_id",
    how="inner",
)

usage_with_signup["inside_feature_window"] = (
    (usage_with_signup["usage_month"]
     >= usage_with_signup["signup_month"])
    &
    (usage_with_signup["usage_month"]
     <= usage_with_signup["feature_end_month"])
)

inside_counts = (
    usage_with_signup.loc[
        usage_with_signup["inside_feature_window"]
    ]
    .groupby("customer_id")["usage_month"]
    .nunique()
    .rename("months_inside_feature_window")
)

audit = audit.merge(
    inside_counts,
    left_on="customer_id",
    right_index=True,
    how="left",
)

audit["months_inside_feature_window"] = (
    audit["months_inside_feature_window"]
    .fillna(0)
    .astype(int)
)

# Only evaluate customers whose three-month outcome window
# ends by December 2025.
audit["outcome_end_month"] = audit["signup_month"] + 5

eligible = audit.loc[
    audit["outcome_end_month"]
    <= pd.Period("2025-12", freq="M")
].copy()

# Exclude customers who churned during or before the feature window.
churn_month = eligible["churn_date"].dt.to_period("M")

eligible = eligible.loc[
    churn_month.isna()
    | (churn_month > eligible["feature_end_month"])
].copy()

# Identify customers currently excluded by the three-month filter.
incomplete = eligible.loc[
    eligible["months_inside_feature_window"] < 3
].copy()

print("=" * 70)
print("CHURNSHIELD AI - INCOMPLETE USAGE AUDIT")
print("=" * 70)

print("\nEligible customers before usage-month filtering:",
      len(eligible))

print("\nUsage-month coverage inside the feature window:")
print(
    eligible["months_inside_feature_window"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nIncomplete customers by recorded usage months:")
print(
    incomplete["months_inside_feature_window"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nIncomplete customers by churn status:")
print(
    pd.crosstab(
        incomplete["months_inside_feature_window"],
        incomplete["churned"],
    ).to_string()
)

print("\nSample of incomplete customers:")
print(
    incomplete[
        [
            "customer_id",
            "signup_date",
            "churned",
            "churn_date",
            "total_recorded_months",
            "months_inside_feature_window",
        ]
    ]
    .head(20)
    .to_string(index=False)
)

print("\nCurrent model feature rows:", len(features))
print("\nAudit completed.")