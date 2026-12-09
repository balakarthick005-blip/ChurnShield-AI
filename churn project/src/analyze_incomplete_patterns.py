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

subscriptions["signup_month"] = (
    subscriptions["signup_date"].dt.to_period("M")
)

usage["usage_month"] = usage["month"].dt.to_period("M")

subscriptions["feature_end_month"] = (
    subscriptions["signup_month"] + 2
)

subscriptions["outcome_end_month"] = (
    subscriptions["signup_month"] + 5
)

usage_with_windows = usage.merge(
    subscriptions[
        [
            "customer_id",
            "signup_month",
            "feature_end_month",
        ]
    ],
    on="customer_id",
    how="inner",
)

usage_with_windows["inside_feature_window"] = (
    (usage_with_windows["usage_month"]
     >= usage_with_windows["signup_month"])
    &
    (usage_with_windows["usage_month"]
     <= usage_with_windows["feature_end_month"])
)

inside_counts = (
    usage_with_windows.loc[
        usage_with_windows["inside_feature_window"]
    ]
    .groupby("customer_id")["usage_month"]
    .nunique()
)

subscriptions["usage_months_in_window"] = (
    subscriptions["customer_id"]
    .map(inside_counts)
    .fillna(0)
    .astype(int)
)

# Apply the same eligibility and feature-window churn rules.
eligible = subscriptions.loc[
    subscriptions["outcome_end_month"]
    <= pd.Period("2025-12", freq="M")
].copy()

churn_month = eligible["churn_date"].dt.to_period("M")

eligible = eligible.loc[
    churn_month.isna()
    | (churn_month > eligible["feature_end_month"])
].copy()

incomplete = eligible.loc[
    eligible["usage_months_in_window"] < 3
].copy()

complete = eligible.loc[
    eligible["usage_months_in_window"] == 3
].copy()

categorical_columns = [
    "plan_type",
    "plan_tier",
    "acquisition_channel",
    "primary_device",
    "age_group",
]

print("=" * 70)
print("CHURNSHIELD AI - INCOMPLETE USAGE PATTERN ANALYSIS")
print("=" * 70)

print(f"\nIncomplete customers: {len(incomplete)}")
print(f"Complete customers:   {len(complete)}")

for column in categorical_columns:
    if column not in eligible.columns:
        continue

    print(f"\n--- {column}: Incomplete vs Complete ---")

    comparison = pd.concat(
        [
            incomplete[column]
            .value_counts(normalize=True)
            .rename("incomplete_share"),

            complete[column]
            .value_counts(normalize=True)
            .rename("complete_share"),
        ],
        axis=1,
    ).fillna(0)

    comparison["difference_percentage_points"] = (
        comparison["incomplete_share"]
        - comparison["complete_share"]
    ) * 100

comparison["incomplete_share"] *= 100
comparison["complete_share"] *= 100

print(comparison.round(2).to_string())

print("\n--- Signup Month: Incomplete Customers ---")

print(
    incomplete["signup_month"]
    .astype(str)
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n--- Signup Month: Complete Customers ---")

print(
    complete["signup_month"]
    .astype(str)
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n--- Monthly Price Comparison ---")

print(
    pd.DataFrame(
        {
            "incomplete": incomplete["monthly_price"].describe(),
            "complete": complete["monthly_price"].describe(),
        }
    ).round(2).to_string()
)

print("\n--- Usage Coverage by Subscription Type ---")

coverage_by_plan = pd.crosstab(
    eligible["plan_type"].astype(str).str.strip().str.lower(),
    eligible["usage_months_in_window"],
    margins=True,
)

print(coverage_by_plan.to_string())

print("\n--- Percentage of Customers With Incomplete Usage by Plan ---")

plan_summary = (
    eligible.assign(
        plan_type=(
            eligible["plan_type"]
            .astype(str)
            .str.strip()
            .str.lower()
        ),
        incomplete_usage=(
            eligible["usage_months_in_window"] < 3
        ),
    )
    .groupby("plan_type")
    .agg(
        total_customers=("customer_id", "count"),
        incomplete_customers=("incomplete_usage", "sum"),
    )
)

plan_summary["incomplete_percentage"] = (
    plan_summary["incomplete_customers"]
    / plan_summary["total_customers"]
    * 100
)

print(plan_summary.round(2).to_string())

print("\n--- Recorded Usage Month Position ---")

incomplete_ids = set(
    incomplete["customer_id"]
)

incomplete_usage = usage.loc[
    usage["customer_id"].isin(incomplete_ids)
].copy()

incomplete_usage = incomplete_usage.merge(
    incomplete[
        ["customer_id", "signup_month", "feature_end_month"]
    ],
    on="customer_id",
    how="inner",
)

incomplete_usage["months_after_signup"] = (
    incomplete_usage["usage_month"]
    - incomplete_usage["signup_month"]
).apply(lambda month_difference: month_difference.n)

print(
    incomplete_usage["months_after_signup"]
    .value_counts()
    .sort_index()
    .rename_axis("months_after_signup")
    .to_string()
)

print("\nInterpretation:")
print("0 = signup month")
print("1 = one calendar month after signup")
print("2 = two calendar months after signup")

print("\nAnalysis completed.")

