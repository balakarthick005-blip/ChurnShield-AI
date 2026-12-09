from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = DATA_DIR

DATA_END = pd.Timestamp("2025-12-31")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

subscriptions = pd.read_csv(
    DATA_DIR / "subscriptions_clean.csv",
    parse_dates=["signup_date", "churn_date"],
)

usage = pd.read_csv(
    DATA_DIR / "usage_clean.csv",
    parse_dates=["month"],
)

print("=" * 60)
print("CHURNSHIELD AI - FEATURE ENGINEERING")
print("=" * 60)

print("\n--- Input Data ---")
print("Subscriptions:", subscriptions.shape)
print("Usage:", usage.shape)


# ============================================================
# 3. NORMALIZE CATEGORICAL DATA
# ============================================================

categorical_columns = [
    "plan_type",
    "plan_tier",
    "acquisition_channel",
    "primary_device",
    "age_group",
]

for column in categorical_columns:
    subscriptions[column] = (
        subscriptions[column]
        .astype("string")
        .str.strip()
        .str.lower()
    )


# ============================================================
# 4. PREPARE MONTH FIELDS
# ============================================================

subscriptions["signup_month"] = (
    subscriptions["signup_date"].dt.to_period("M")
)

subscriptions["churn_month"] = (
    subscriptions["churn_date"].dt.to_period("M")
)

usage["usage_month"] = usage["month"].dt.to_period("M")


# ============================================================
# 5. DEFINE FEATURE AND OUTCOME WINDOWS
# ============================================================

# Feature window:
# Signup month + the following two calendar months.

subscriptions["feature_end_month"] = (
    subscriptions["signup_month"] + 2
)

# Outcome window:
# The three calendar months after the feature window.

subscriptions["outcome_start_month"] = (
    subscriptions["signup_month"] + 3
)

subscriptions["outcome_end_month"] = (
    subscriptions["signup_month"] + 5
)


# ============================================================
# 6. SELECT CUSTOMERS WITH COMPLETE OUTCOME FOLLOW-UP
# ============================================================

last_observed_month = DATA_END.to_period("M")

eligible = subscriptions.loc[
    subscriptions["outcome_end_month"] <= last_observed_month
].copy()

# Exclude customers who churned on or before the end
# of the feature window.

eligible = eligible.loc[
    eligible["churn_month"].isna()
    | (
        eligible["churn_month"]
        > eligible["feature_end_month"]
    )
].copy()


# ============================================================
# 7. CREATE THE TARGET
# ============================================================

# target_churn = 1 if churn occurred during the outcome window.
# Otherwise target_churn = 0.

eligible["target_churn"] = (
    eligible["churn_month"].notna()
    & (
        eligible["churn_month"]
        >= eligible["outcome_start_month"]
    )
    & (
        eligible["churn_month"]
        <= eligible["outcome_end_month"]
    )
).astype(int)

print("\n--- Eligibility Audit ---")
print("Original subscription records:", len(subscriptions))
print("Eligible customers:", len(eligible))

print("\nTarget distribution before usage aggregation:")
print(eligible["target_churn"].value_counts(dropna=False))


# ============================================================
# 8. SELECT USAGE WITHIN THE FEATURE WINDOW
# ============================================================

feature_usage = usage.merge(
    eligible[
        [
            "customer_id",
            "signup_month",
            "feature_end_month",
        ]
    ],
    on="customer_id",
    how="inner",
    validate="many_to_one",
)

feature_usage = feature_usage.loc[
    (
        feature_usage["usage_month"]
        >= feature_usage["signup_month"]
    )
    & (
        feature_usage["usage_month"]
        <= feature_usage["feature_end_month"]
    )
].copy()

print("\nUsage records within feature windows:", len(feature_usage))


# ============================================================
# 9. AGGREGATE CUSTOMER USAGE
# ============================================================

usage_features = (
    feature_usage.groupby("customer_id")
    .agg(
        usage_months=("usage_month", "nunique"),
        total_workouts=("workouts_completed", "sum"),
        avg_workouts=("workouts_completed", "mean"),
        total_minutes=(
            "minutes_active",
            lambda values: values.sum(min_count=1),
        ),
        avg_minutes=("minutes_active", "mean"),
        total_classes=("classes_booked", "sum"),
        total_support_tickets=("support_tickets", "sum"),
        avg_support_tickets=("support_tickets", "mean"),
    )
    .reset_index()
)


# ============================================================
# 10. PRESERVE MISSING-MINUTES INFORMATION
# ============================================================

minute_missing = (
    feature_usage.groupby("customer_id")["minutes_active"]
    .apply(lambda values: int(values.isna().any()))
    .rename("has_missing_minutes")
    .reset_index()
)

usage_features = usage_features.merge(
    minute_missing,
    on="customer_id",
    how="left",
    validate="one_to_one",
)


# ============================================================
# 11. CREATE CUSTOMER FEATURE TABLE
# ============================================================

# Do not include churn_date, churn_month, churned,
# cancel_reason, or other direct outcome information
# in the model feature table.

feature_columns = [
    "customer_id",
    "signup_date",
    "plan_type",
    "plan_tier",
    "monthly_price",
    "acquisition_channel",
    "primary_device",
    "age_group",
    "target_churn",
]

features = eligible[feature_columns].merge(
    usage_features,
    on="customer_id",
    how="left",
    validate="one_to_one",
)

# No usage rows means usage_months is missing.
# Preserve this information for auditing before filtering.

features["no_usage_in_window"] = (
    features["usage_months"].isna().astype(int)
)


# ============================================================
# 12. INVESTIGATE INCOMPLETE USAGE HISTORIES
# ============================================================

before_filter = len(features)

print("\n" + "=" * 60)
print("USAGE COMPLETENESS INVESTIGATION")
print("=" * 60)

print("\nCustomers before completeness filter:", before_filter)

print("\nCustomers by number of recorded usage months:")

print(
    features["usage_months"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\nTarget churn rate by number of usage months:")

print(
    features.groupby(
        "usage_months",
        dropna=False,
    )["target_churn"]
    .agg(["count", "mean"])
    .rename(columns={"mean": "churn_rate"})
)


# Identify customers without exactly three usage months.
# This investigation takes place BEFORE filtering.

incomplete_customers = features.loc[
    features["usage_months"] != 3
].copy()

# Add churn information for auditing only.
# These fields are never added to the final model features.

churn_details = subscriptions[
    [
        "customer_id",
        "churn_date",
        "churned",
    ]
].copy()

incomplete_customers = incomplete_customers.merge(
    churn_details,
    on="customer_id",
    how="left",
    validate="one_to_one",
)

print("\n--- Incomplete Usage Investigation ---")
print("Incomplete customers:", len(incomplete_customers))

print("\nFirst 20 incomplete customers:")

if not incomplete_customers.empty:
    print(
        incomplete_customers[
            [
                "customer_id",
                "signup_date",
                "churn_date",
                "churned",
                "target_churn",
                "usage_months",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )

    print("\nChurn status among incomplete customers:")

    print(
        incomplete_customers["churned"]
        .value_counts(dropna=False)
    )

    print("\nTarget distribution among incomplete customers:")

    print(
        incomplete_customers["target_churn"]
        .value_counts(dropna=False)
    )

    print("\nChurn dates among incomplete customers:")

    print(
        incomplete_customers["churn_date"]
        .value_counts(dropna=False)
    )

    # Identify the actual recorded usage months.

    incomplete_usage = feature_usage.merge(
        incomplete_customers[["customer_id"]],
        on="customer_id",
        how="inner",
        validate="many_to_one",
    )

    print("\nRecorded usage months for incomplete customers:")

    if incomplete_usage.empty:
        print("No usage records found for incomplete customers.")
    else:
        recorded_months = (
            incomplete_usage.groupby("customer_id")["usage_month"]
            .agg(
                recorded_months=lambda values: ", ".join(
                    sorted(str(month) for month in values.unique())
                ),
                number_of_months="nunique",
            )
        )

        print(recorded_months.head(20).to_string())

else:
    print("No incomplete customers found.")


# ============================================================
# 13. APPLY CURRENT USAGE COMPLETENESS RULE
# ============================================================

# Current experimental rule:
# Retain only customers with three recorded usage months.
#
# Note:
# This may introduce selection bias. Review the investigation
# results before treating this dataset as final.

features = features.loc[
    features["usage_months"] == 3
].copy()

excluded = before_filter - len(features)

print("\n--- Usage Completeness Filter ---")
print("Customers before filter:", before_filter)
print("Customers excluded:", excluded)
print("Customers retained:", len(features))


# ============================================================
# 14. AUDIT FINAL FEATURE TABLE
# ============================================================

usage_feature_columns = [
    "usage_months",
    "total_workouts",
    "avg_workouts",
    "total_minutes",
    "avg_minutes",
    "total_classes",
    "total_support_tickets",
    "avg_support_tickets",
    "has_missing_minutes",
    "no_usage_in_window",
]

print("\n" + "=" * 60)
print("FINAL FEATURE TABLE AUDIT")
print("=" * 60)

print("Eligible customers before usage filter:", len(eligible))
print("Final feature table shape:", features.shape)

print("\nTarget distribution:")

print(
    features["target_churn"]
    .value_counts(dropna=False)
)

print("\nTarget percentage:")

print(
    features["target_churn"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nCustomers by usage-month count:")

print(
    features["usage_months"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\nMissing minutes by target:")

print(
    features.groupby("target_churn")["has_missing_minutes"]
    .agg(["count", "sum", "mean"])
)

print("\nMissing feature values:")

print(
    features[usage_feature_columns]
    .isna()
    .sum()
    .to_string()
)


# ============================================================
# 15. SAVE FEATURE DATASET
# ============================================================

output_path = OUTPUT_DIR / "churn_features.csv"

features.to_csv(output_path, index=False)

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 60)

print("Saved feature table to:", output_path)
print("Final customer count:", len(features))
print("Final feature count:", len(features.columns))