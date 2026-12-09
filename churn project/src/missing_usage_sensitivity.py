from pathlib import Path
import json

import pandas as pd


# ============================================================
# CHURNSHIELD AI
# MISSING USAGE SENSITIVITY EXPERIMENT
#
# Purpose:
# Compare customers included in the baseline dataset with
# eligible customers excluded due to incomplete usage coverage.
#
# SAFETY:
# - Does not retrain any model.
# - Does not modify existing datasets.
# - Does not assume missing usage means zero activity.
# - Does not replace missing values or generate predictions.
# ============================================================


PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "models"
    / "missing_usage_sensitivity"
)

SUBSCRIPTIONS_PATH = (
    PROCESSED_DIR / "subscriptions_clean.csv"
)

USAGE_PATH = (
    PROCESSED_DIR / "usage_clean.csv"
)

FEATURES_PATH = (
    PROCESSED_DIR / "churn_features.csv"
)

DATA_END = pd.Period("2025-12", freq="M")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

print("=" * 72)
print("CHURNSHIELD AI - MISSING USAGE SENSITIVITY EXPERIMENT")
print("=" * 72)


for path in [
    SUBSCRIPTIONS_PATH,
    USAGE_PATH,
    FEATURES_PATH,
]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


subscriptions = pd.read_csv(
    SUBSCRIPTIONS_PATH,
    parse_dates=["signup_date", "churn_date"],
)

usage = pd.read_csv(USAGE_PATH)

features = pd.read_csv(
    FEATURES_PATH,
    parse_dates=["signup_date"],
)


required_subscription_columns = [
    "customer_id",
    "signup_date",
    "churn_date",
    "churned",
    "plan_type",
]

required_usage_columns = [
    "customer_id",
    "month",
    "workouts_completed",
    "minutes_active",
    "classes_booked",
    "support_tickets",
]

required_feature_columns = [
    "customer_id",
    "target_churn",
]

for name, frame, required in [
    (
        "subscriptions_clean.csv",
        subscriptions,
        required_subscription_columns,
    ),
    (
        "usage_clean.csv",
        usage,
        required_usage_columns,
    ),
    (
        "churn_features.csv",
        features,
        required_feature_columns,
    ),
]:
    missing = set(required) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name} is missing columns: {sorted(missing)}"
        )


if subscriptions["customer_id"].duplicated().any():
    raise ValueError(
        "Duplicate customer IDs in subscriptions data."
    )

if features["customer_id"].duplicated().any():
    raise ValueError(
        "Duplicate customer IDs in feature data."
    )


print(f"\nSubscription records: {len(subscriptions)}")
print(f"Usage records: {len(usage)}")
print(f"Baseline feature records: {len(features)}")


# ------------------------------------------------------------
# 2. PREPARE MONTH FIELDS
# ------------------------------------------------------------

subscriptions["signup_month"] = (
    subscriptions["signup_date"]
    .dt.to_period("M")
)

subscriptions["churn_month"] = (
    subscriptions["churn_date"]
    .dt.to_period("M")
)

usage["usage_month"] = (
    pd.to_datetime(
        usage["month"],
        errors="coerce",
    )
    .dt.to_period("M")
)

if subscriptions["signup_month"].isna().any():
    raise ValueError(
        "Invalid signup dates were found."
    )

if usage["usage_month"].isna().any():
    raise ValueError(
        "Invalid usage month values were found."
    )

if usage.duplicated(
    subset=["customer_id", "usage_month"]
).any():
    raise ValueError(
        "Duplicate customer-month records were found."
    )


# ------------------------------------------------------------
# 3. RECONSTRUCT ELIGIBILITY AND TARGET
# ------------------------------------------------------------

subscriptions["feature_end_month"] = (
    subscriptions["signup_month"] + 2
)

subscriptions["outcome_start_month"] = (
    subscriptions["signup_month"] + 3
)

subscriptions["outcome_end_month"] = (
    subscriptions["signup_month"] + 5
)

subscriptions["outcome_matured"] = (
    subscriptions["outcome_end_month"] <= DATA_END
)

# Match the original feature-building exclusion rule.
subscriptions["churned_by_feature_end"] = (
    subscriptions["churn_month"].notna()
    & (
        subscriptions["churn_month"]
        <= subscriptions["feature_end_month"]
    )
)

subscriptions["eligible"] = (
    subscriptions["outcome_matured"]
    & ~subscriptions["churned_by_feature_end"]
)

subscriptions["audit_target_churn"] = (
    subscriptions["churn_month"].notna()
    & (
        subscriptions["churn_month"]
        >= subscriptions["outcome_start_month"]
    )
    & (
        subscriptions["churn_month"]
        <= subscriptions["outcome_end_month"]
)
).astype(int)


eligible = subscriptions.loc[
    subscriptions["eligible"]
].copy()


# ------------------------------------------------------------
# 4. COUNT USAGE MONTHS IN THE FEATURE WINDOW
# ------------------------------------------------------------

usage_with_dates = usage.merge(
    subscriptions[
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

usage_with_dates["in_feature_window"] = (
    usage_with_dates["usage_month"]
    >= usage_with_dates["signup_month"]
) & (
    usage_with_dates["usage_month"]
    <= usage_with_dates["feature_end_month"]
)

window_usage = usage_with_dates.loc[
    usage_with_dates["in_feature_window"]
].copy()


usage_coverage = (
    window_usage.groupby("customer_id")["usage_month"]
    .nunique()
    .rename("observed_usage_months")
    .reset_index()
)


eligible = eligible.merge(
    usage_coverage,
    on="customer_id",
    how="left",
    validate="one_to_one",
)

eligible["observed_usage_months"] = (
    eligible["observed_usage_months"]
    .fillna(0)
    .astype(int)
)


# ------------------------------------------------------------
# 5. DEFINE BASELINE AND EXCLUDED GROUPS
# ------------------------------------------------------------

baseline_ids = set(features["customer_id"])

eligible["group"] = eligible["customer_id"].map(
    lambda customer_id: (
        "included_baseline"
        if customer_id in baseline_ids
        else "excluded_incomplete_usage"
    )
)

# Reproduce the original three-recorded-month criterion.
eligible["passes_three_month_rule"] = (
    eligible["observed_usage_months"] == 3
)

# Verify that group membership agrees with the original dataset.
unexpected_baseline_ids = (
    baseline_ids
    - set(
        eligible.loc[
            eligible["passes_three_month_rule"],
            "customer_id",
        ]
    )
)

unexpected_excluded_ids = (
    set(
        eligible.loc[
            eligible["passes_three_month_rule"],
            "customer_id",
        ]
    )
    - baseline_ids
)

if unexpected_baseline_ids or unexpected_excluded_ids:
    raise ValueError(
        "Reconstructed groups do not match the baseline feature dataset. "
        f"Unexpected baseline IDs: {len(unexpected_baseline_ids)}; "
        f"unexpected exclusions: {len(unexpected_excluded_ids)}."
    )

# Verify reconstructed targets against saved feature targets.
target_check = features[
    ["customer_id", "target_churn"]
].merge(
    eligible[
        ["customer_id", "audit_target_churn"]
    ],
    on="customer_id",
    how="left",
    validate="one_to_one",
)

target_mismatches = int(
    (
        target_check["target_churn"].astype(int)
        != target_check["audit_target_churn"].astype(int)
    ).sum()
)

if target_mismatches:
    raise ValueError(
        f"Found {target_mismatches} target-label mismatches."
    )


# ------------------------------------------------------------
# 6. COMPARE GROUPS
# ------------------------------------------------------------

group_summary = (
    eligible.groupby("group", dropna=False)
    .agg(
        customers=("customer_id", "size"),
        churners=("audit_target_churn", "sum"),
        mean_observed_usage_months=(
            "observed_usage_months",
            "mean",
        ),
    )
    .reset_index()
)

group_summary["non_churners"] = (
    group_summary["customers"]
    - group_summary["churners"]
)

group_summary["observed_churn_rate"] = (
    group_summary["churners"]
    / group_summary["customers"]
)

group_summary.to_csv(
    OUTPUT_DIR / "group_summary.csv",
    index=False,
)


# ------------------------------------------------------------
# 7. COMPARE PLAN TYPES
# ------------------------------------------------------------

plan_summary = (
    eligible.groupby(
        ["plan_type", "group"],
        dropna=False,
    )
    .agg(
        customers=("customer_id", "size"),
        churners=("audit_target_churn", "sum"),
    )
    .reset_index()
)

plan_summary["non_churners"] = (
    plan_summary["customers"]
    - plan_summary["churners"]
)

plan_summary["observed_churn_rate"] = (
    plan_summary["churners"]
    / plan_summary["customers"]
)

plan_summary.to_csv(
    OUTPUT_DIR / "plan_type_comparison.csv",
    index=False,
)


# ------------------------------------------------------------
# 8. COMPARE USAGE COVERAGE AND TARGET LABELS
# ------------------------------------------------------------

coverage_summary = (
    eligible.groupby(
        [
            "observed_usage_months",
            "audit_target_churn",
        ],
        dropna=False,
    )
    .size()
    .rename("customers")
    .reset_index()
    .rename(
        columns={
            "audit_target_churn": "target_churn",
        }
    )
)

coverage_summary.to_csv(
    OUTPUT_DIR / "coverage_by_target.csv",
    index=False,
)


# ------------------------------------------------------------
# 9. IDENTIFY WHICH FEATURE-WINDOW MONTHS ARE RECORDED
# ------------------------------------------------------------

window_usage["relative_month"] = (
    window_usage["usage_month"]
    - window_usage["signup_month"]
).map(lambda value: value.n)

# Relative month 0 = signup month.
# Relative month 1 = next calendar month.
# Relative month 2 = third calendar month.

month_presence = (
    window_usage[
        ["customer_id", "relative_month"]
    ]
    .drop_duplicates()
    .assign(present=1)
    .pivot(
        index="customer_id",
        columns="relative_month",
        values="present",
    )
    .fillna(0)
)

month_presence.columns = [
    f"usage_month_{int(column)}_present"
    for column in month_presence.columns
]

month_presence = month_presence.reset_index()

# Ensure the three expected month indicators exist.
for column in [
    "usage_month_0_present",
    "usage_month_1_present",
    "usage_month_2_present",
]:
    if column not in month_presence.columns:
        month_presence[column] = 0

eligible = eligible.merge(
    month_presence,
    on="customer_id",
    how="left",
    validate="one_to_one",
)

presence_columns = [
    "usage_month_0_present",
    "usage_month_1_present",
    "usage_month_2_present",
]

eligible[presence_columns] = (
    eligible[presence_columns]
    .fillna(0)
    .astype(int)
)

month_pattern_summary = (
    eligible.groupby(
        [
            "group",
            *presence_columns,
        ],
        dropna=False,
    )
    .size()
    .rename("customers")
    .reset_index()
)

month_pattern_summary.to_csv(
    OUTPUT_DIR / "usage_month_patterns.csv",
    index=False,
)


# ------------------------------------------------------------
# 10. CHECK MISSING MINUTES IN RECORDED USAGE
# ------------------------------------------------------------

window_usage["minutes_missing"] = (
    window_usage["minutes_active"].isna()
)

minutes_missing_summary = (
    window_usage.groupby("customer_id")
    .agg(
        recorded_usage_months=("usage_month", "nunique"),
        missing_minute_months=("minutes_missing", "sum"),
    )
    .reset_index()
)

eligible = eligible.merge(
    minutes_missing_summary,
    on="customer_id",
    how="left",
    validate="one_to_one",
)

eligible["missing_minute_months"] = (
    eligible["missing_minute_months"]
    .fillna(0)
    .astype(int)
)

eligible["recorded_usage_months"] = (
    eligible["recorded_usage_months"]
    .fillna(0)
    .astype(int)
)

minutes_summary = (
    eligible.groupby("group")
    .agg(
        customers=("customer_id", "size"),
        customers_with_missing_minutes=(
            "missing_minute_months",
            lambda values: int((values > 0).sum()),
        ),
        total_missing_minute_months=(
            "missing_minute_months",
            "sum",
        ),
    )
    .reset_index()
)

minutes_summary["customer_missing_minutes_rate"] = (
    minutes_summary["customers_with_missing_minutes"]
    / minutes_summary["customers"]
)

minutes_summary.to_csv(
    OUTPUT_DIR / "missing_minutes_comparison.csv",
    index=False,
)


# ------------------------------------------------------------
# 11. EXPORT CUSTOMER-LEVEL AUDIT
# ------------------------------------------------------------

customer_audit_columns = [
    "customer_id",
    "plan_type",
    "signup_date",
    "churn_date",
    "group",
    "observed_usage_months",
    "audit_target_churn",
    "usage_month_0_present",
    "usage_month_1_present",
    "usage_month_2_present",
    "recorded_usage_months",
    "missing_minute_months",
]

eligible[customer_audit_columns].to_csv(
    OUTPUT_DIR / "customer_level_audit.csv",
    index=False,
)


# ------------------------------------------------------------
# 12. CALCULATE SUMMARY METRICS
# ------------------------------------------------------------

included = eligible.loc[
    eligible["group"] == "included_baseline"
]

excluded = eligible.loc[
    eligible["group"] == "excluded_incomplete_usage"
]

total_eligible = len(eligible)

excluded_count = len(excluded)

excluded_share = (
    excluded_count / total_eligible
    if total_eligible
    else 0
)

included_churn_rate = (
    included["audit_target_churn"].mean()
    if len(included)
    else None
)

excluded_churn_rate = (
    excluded["audit_target_churn"].mean()
    if len(excluded)
    else None
)

# This is a descriptive difference, not a causal estimate.
if (
    included_churn_rate is not None
    and excluded_churn_rate is not None
):
    churn_rate_difference_percentage_points = (
        excluded_churn_rate - included_churn_rate
    ) * 100
else:
    churn_rate_difference_percentage_points = None


summary = {
    "experiment": "missing_usage_sensitivity",
    "data_end_month": str(DATA_END),
    "eligible_customers": int(total_eligible),
    "included_baseline_customers": int(len(included)),
    "excluded_incomplete_usage_customers": int(excluded_count),
    "excluded_share_of_eligible": float(excluded_share),
    "included_observed_churn_rate": (
        float(included_churn_rate)
        if included_churn_rate is not None
        else None
    ),
    "excluded_observed_churn_rate": (
        float(excluded_churn_rate)
        if excluded_churn_rate is not None
        else None
    ),
    "excluded_minus_included_churn_rate_percentage_points": (
        float(churn_rate_difference_percentage_points)
        if churn_rate_difference_percentage_points is not None
        else None
    ),
    "target_mismatches": int(target_mismatches),
    "unexpected_baseline_ids": int(len(unexpected_baseline_ids)),
    "unexpected_excluded_ids": int(len(unexpected_excluded_ids)),
    "missing_usage_interpretation": (
        "Unknown. Missing monthly rows are not assumed to represent zero activity."
    ),
    "model_retrained": False,
    "model_modified": False,
    "imputation_performed": False,
    "performance_claim": (
        "No model-performance conclusion is made for excluded customers "
        "because their full feature vectors are unavailable."
    ),
}

with open(
    OUTPUT_DIR / "sensitivity_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(summary, file, indent=4)


def fmt_rate(value):
    if value is None or pd.isna(value):
        return "Not available"
    return f"{value:.2%}"

# ------------------------------------------------------------
# 13. WRITE HUMAN-READABLE REPORT
# ------------------------------------------------------------

report = f"""# ChurnShield AI — Missing Usage Sensitivity Experiment

## 1. Purpose

This experiment compares eligible customers included in the baseline
feature dataset with eligible customers excluded because they did not
have exactly three recorded usage months in the feature window.

It is descriptive. It does not prove why records are missing or establish
causal relationships.

## 2. Cohort summary

- Eligible customers: {total_eligible}
- Included baseline customers: {len(included)}
- Excluded for incomplete usage: {excluded_count}
- Excluded share of eligible customers: {excluded_share:.2%}
- Target-label mismatches: {target_mismatches}

## 3. Observed target comparison

- Included customers' observed churn rate: {fmt_rate(included_churn_rate)}
- Excluded customers' observed churn rate: {fmt_rate(excluded_churn_rate)}
- Excluded minus included churn-rate difference: {
    "Not available"
    if churn_rate_difference_percentage_points is None
    else f"{churn_rate_difference_percentage_points:.2f} percentage points"
}

These labels represent churn during signup month +3 through signup month +5.
They do not represent all future churn.

## 4. Plan type

See `plan_type_comparison.csv` for counts and observed churn rates by
plan type and inclusion group.

Differences between groups may reflect plan mix, customer behavior,
data collection, or other factors. They do not establish causation.

## 5. Usage-month patterns

See `usage_month_patterns.csv` to inspect which of the three feature-window
months have recorded usage.

An absent month is not assumed to represent zero activity.

## 6. Missing minutes

See `missing_minutes_comparison.csv`.

Missing minute measurements within an existing usage record are different
from an entirely absent customer-month record. Both can affect feature
quality, but they should not be treated as the same problem.

## 7. Model performance limitations

No model was trained or modified.

The excluded customers do not have complete feature vectors under the
current pipeline. Therefore this experiment does not claim that the
current model performs better or worse for them.

A fair model sensitivity experiment would require a justified feature
construction rule for incomplete usage, followed by the same temporal
evaluation protocol. If absent rows cannot be interpreted, that rule
must not simply replace them with zeros.

## 8. Recommended next steps

1. Ask the data owner whether absent customer-month records mean zero
   activity, missing collection, or another state.
2. Inspect whether the source system records customer activity separately
   from usage aggregation.
3. Confirm whether plan type and other subscription fields are historical
   signup-time values or current values.
4. Consider a documented missingness indicator or other treatment only
   after understanding the data-generation process.
5. If a justified alternative becomes available, evaluate it on a separate
   experiment without replacing the current dashboard model.
6. Preserve an untouched future cohort for final performance evaluation.

## 9. Outputs

- `group_summary.csv`
- `plan_type_comparison.csv`
- `coverage_by_target.csv`
- `usage_month_patterns.csv`
- `missing_minutes_comparison.csv`
- `customer_level_audit.csv`
- `sensitivity_summary.json`
- `missing_usage_sensitivity_report.md`

No existing dataset, model, or prediction file was modified.
"""


# fmt_rate is defined before the report is evaluated.
REPORT_PATH = OUTPUT_DIR / "missing_usage_sensitivity_report.md"

REPORT_PATH.write_text(
    report,
    encoding="utf-8",
)


# ------------------------------------------------------------
# 14. DISPLAY RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("GROUP SUMMARY")
print("=" * 72)

print(
    group_summary.to_string(
        index=False,
        formatters={
            "observed_churn_rate": lambda value: f"{value:.2%}",
            "mean_observed_usage_months": (
                lambda value: f"{value:.2f}"
            ),
        },
    )
)

print("\n" + "=" * 72)
print("PLAN TYPE COMPARISON")
print("=" * 72)

print(
    plan_summary.to_string(
        index=False,
        formatters={
            "observed_churn_rate": lambda value: f"{value:.2%}",
        },
    )
)

print("\n" + "=" * 72)
print("SENSITIVITY EXPERIMENT COMPLETED")
print("=" * 72)

print(f"\nOutput folder:\n{OUTPUT_DIR}")
print(f"\nMain report:\n{REPORT_PATH}")

print("\nNo model was trained or modified.")
print("No missing usage values were imputed.")
print("Existing datasets and predictions were not modified.")