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

# Customers identified in the incomplete-usage investigation.
customer_ids = [3, 37, 45, 57, 144, 159, 178, 179, 181, 208]

# Prepare month-level fields.
subscriptions["signup_month"] = (
    subscriptions["signup_date"].dt.to_period("M")
)

usage["usage_month"] = usage["month"].dt.to_period("M")

# Select the customers we want to inspect.
selected_subscriptions = subscriptions.loc[
    subscriptions["customer_id"].isin(customer_ids)
].copy()

selected_subscriptions["feature_end_month"] = (
    selected_subscriptions["signup_month"] + 2
)

print("=" * 65)
print("CHURNSHIELD AI - RAW USAGE INVESTIGATION")
print("=" * 65)

print("\n--- Subscription Details ---")

print(
    selected_subscriptions[
        [
            "customer_id",
            "signup_date",
            "churn_date",
            "churned",
            "signup_month",
            "feature_end_month",
        ]
    ].to_string(index=False)
)

# Select usage records for the customers being investigated.
selected_usage = usage.loc[
    usage["customer_id"].isin(customer_ids)
].copy()

# Match each customer's usage records with their subscription details.
audit = selected_usage.merge(
    selected_subscriptions[
        ["customer_id", "signup_month", "feature_end_month"]
    ],
    on="customer_id",
    how="left",
)

# Identify where each usage month falls relative to the feature window.
audit["inside_feature_window"] = (
    (audit["usage_month"] >= audit["signup_month"])
    & (audit["usage_month"] <= audit["feature_end_month"])
)

audit["before_signup"] = (
    audit["usage_month"] < audit["signup_month"]
)

audit["after_feature_window"] = (
    audit["usage_month"] > audit["feature_end_month"]
)

print("\n--- Usage Record Counts ---")

# Count actual distinct usage months for each customer.
all_usage_counts = (
    usage.groupby("customer_id")["usage_month"]
    .nunique()
    .rename("total_recorded_months")
)

# Count usage months inside each customer's feature window.
inside_window = audit.loc[
    audit["inside_feature_window"]
].groupby("customer_id")["usage_month"].nunique()

inside_window = inside_window.rename(
    "months_inside_feature_window"
)

# Count usage months before signup.
before_signup = audit.loc[
    audit["before_signup"]
].groupby("customer_id")["usage_month"].nunique()

before_signup = before_signup.rename(
    "months_before_signup"
)

# Count usage months after the feature window.
after_window = audit.loc[
    audit["after_feature_window"]
].groupby("customer_id")["usage_month"].nunique()

after_window = after_window.rename(
    "months_after_feature_window"
)

usage_audit = pd.concat(
    [
        all_usage_counts,
        inside_window,
        before_signup,
        after_window,
    ],
    axis=1,
).fillna(0).astype(int)

usage_audit = usage_audit.reindex(customer_ids)

print(usage_audit.to_string())

print("\nInvestigation completed.")
