
from pathlib import Path
import json

import pandas as pd


# ============================================================
# CHURNSHIELD AI - FEATURE AVAILABILITY AUDIT
#
# Checks:
# 1. Feature and target timing
# 2. Feature leakage risks
# 3. Usage-month availability
# 4. Customers excluded for incomplete usage coverage
# 5. Target-label consistency
# 6. Feature availability at the intended prediction time
#
# This script is READ-ONLY with respect to existing project data.
# It does not train or replace any model.
# ============================================================


PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

REPORT_DIR = (
    PROJECT_DIR
    / "reports"
    / "models"
    / "feature_availability_audit"
)

SUBSCRIPTIONS_PATH = (
    PROCESSED_DIR / "subscriptions_clean.csv"
)

USAGE_PATH = PROCESSED_DIR / "usage_clean.csv"

FEATURES_PATH = (
    PROCESSED_DIR / "churn_features.csv"
)

DATA_END = pd.Period("2025-12", freq="M")

FEATURE_WINDOW_MONTHS = 3
OUTCOME_WINDOW_START = 3
OUTCOME_WINDOW_END = 5

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 1. HELPER FUNCTIONS
# ------------------------------------------------------------

def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


def require_columns(frame, columns, name):
    missing = set(columns) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name} is missing columns: {sorted(missing)}"
        )


def fmt_pct(value):
    return f"{value:.2%}"


def month_period(series):
    return pd.to_datetime(series, errors="coerce").dt.to_period("M")


# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

print("=" * 72)
print("CHURNSHIELD AI - FEATURE AVAILABILITY AUDIT")
print("=" * 72)

for path in [
    SUBSCRIPTIONS_PATH,
    USAGE_PATH,
    FEATURES_PATH,
]:
    require_file(path)

subscriptions = pd.read_csv(
    SUBSCRIPTIONS_PATH,
    parse_dates=["signup_date", "churn_date"],
)

usage = pd.read_csv(
    USAGE_PATH,
)

features = pd.read_csv(
    FEATURES_PATH,
    parse_dates=["signup_date"],
)

require_columns(
    subscriptions,
    [
        "customer_id",
        "signup_date",
        "churned",
        "churn_date",
        "cancel_reason",
    ],
    "subscriptions_clean.csv",
)

require_columns(
    usage,
    [
        "customer_id",
        "month",
        "workouts_completed",
        "minutes_active",
        "classes_booked",
        "support_tickets",
    ],
    "usage_clean.csv",
)

require_columns(
    features,
    [
        "plan_type",
        "plan_tier",
        "monthly_price",
        "acquisition_channel",
        "primary_device",
        "age_group",
        "total_workouts",
        "avg_workouts",
        "total_minutes",
        "avg_minutes",
        "total_classes",
        "total_support_tickets",
        "avg_support_tickets",
        "has_missing_minutes",
    ],
    "churn_features.csv",
)

if subscriptions["customer_id"].duplicated().any():
    raise ValueError(
        "Duplicate customer IDs in subscriptions data."
    )

if features["customer_id"].duplicated().any():
    raise ValueError(
        "Duplicate customer IDs in feature data."
    )

print(f"\nSubscriptions: {len(subscriptions)}")
print(f"Usage rows: {len(usage)}")
print(f"Feature rows: {len(features)}")


# ------------------------------------------------------------
# 3. NORMALIZE MONTH FIELDS
# ------------------------------------------------------------

subscriptions["signup_month"] = month_period(
    subscriptions["signup_date"]
)

subscriptions["churn_month"] = month_period(
    subscriptions["churn_date"]
)

usage["usage_month"] = month_period(
    usage["month"]
)

features["signup_month_period"] = month_period(
    features["signup_date"]
)

if subscriptions["signup_month"].isna().any():
    raise ValueError("Invalid subscription signup dates.")

if usage["usage_month"].isna().any():
    raise ValueError("Invalid usage month values.")

if features["signup_month_period"].isna().any():
    raise ValueError("Invalid feature signup dates.")

if usage.duplicated(
    subset=["customer_id", "usage_month"]
).any():
    raise ValueError(
        "Repeated customer-month pairs found in usage_clean.csv."
    )


# ------------------------------------------------------------
# 4. RECONSTRUCT THE HISTORICAL FEATURE AND OUTCOME WINDOWS
# ------------------------------------------------------------

subscriptions["feature_end_month"] = (
    subscriptions["signup_month"] + 2
)

subscriptions["outcome_start_month"] = (
    subscriptions["signup_month"] + OUTCOME_WINDOW_START
)

subscriptions["outcome_end_month"] = (
    subscriptions["signup_month"] + OUTCOME_WINDOW_END
)

# A customer becomes eligible only after the complete outcome
# window has elapsed within the historical dataset.
subscriptions["outcome_matured"] = (
    subscriptions["outcome_end_month"] <= DATA_END
)

# Match the project's month-level exclusion logic:
# customers who churned on or before the feature-window end
# are excluded from the prediction dataset.
subscriptions["churned_during_or_before_feature_window"] = (
    subscriptions["churn_month"].notna()
    & (
        subscriptions["churn_month"]
        <= subscriptions["feature_end_month"]
    )
)

subscriptions["eligible_before_usage_filter"] = (
    subscriptions["outcome_matured"]
    & ~subscriptions["churned_during_or_before_feature_window"]
)

# Target: churn during signup month +3 through signup month +5.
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
    subscriptions["eligible_before_usage_filter"]
].copy()


# ------------------------------------------------------------
# 5. AUDIT USAGE COVERAGE IN THE FEATURE WINDOW
# ------------------------------------------------------------

usage_join = usage.merge(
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

usage_join["inside_feature_window"] = (
    usage_join["usage_month"]
    >= usage_join["signup_month"]
) & (
    usage_join["usage_month"]
    <= usage_join["feature_end_month"]
)

window_usage = usage_join.loc[
    usage_join["inside_feature_window"]
].copy()

coverage = (
    window_usage.groupby("customer_id")["usage_month"]
    .nunique()
    .rename("observed_usage_months")
    .reset_index()
)

eligible = eligible.merge(
    coverage,
    on="customer_id",
    how="left",
    validate="one_to_one",
)

eligible["observed_usage_months"] = (
    eligible["observed_usage_months"]
    .fillna(0)
    .astype(int)
)

eligible["usage_coverage_status"] = (
    eligible["observed_usage_months"]
    .map(
        lambda count: (
            "0 months"
            if count == 0
            else "1 month"
            if count == 1
            else "2 months"
            if count == 2
            else "3 months"
            if count == 3
            else "More than 3 months"
        )
    )
)

eligible["included_by_three_month_rule"] = (
    eligible["observed_usage_months"] == 3
)

coverage_counts = (
    eligible["usage_coverage_status"]
    .value_counts()
    .rename_axis("usage_coverage")
    .reset_index(name="customers")
)

coverage_counts.to_csv(
    REPORT_DIR / "usage_coverage_counts.csv",
    index=False,
)

eligible.to_csv(
    REPORT_DIR / "eligible_customer_coverage_audit.csv",
    index=False,
)


# ------------------------------------------------------------
# 6. COMPARE AUDITED ELIGIBLE CUSTOMERS WITH THE FEATURE TABLE
# ------------------------------------------------------------

eligible_ids = set(eligible["customer_id"])

feature_ids = set(features["customer_id"])

included_ids = set(
    eligible.loc[
        eligible["included_by_three_month_rule"],
        "customer_id",
    ]
)

unexpected_feature_ids = feature_ids - eligible_ids

eligible_but_not_in_features = eligible_ids - feature_ids

expected_included_but_missing = included_ids - feature_ids

expected_excluded_but_present = (
    feature_ids
    & set(
        eligible.loc[
            ~eligible["included_by_three_month_rule"],
            "customer_id",
        ]
    )
)

feature_id_match = feature_ids == included_ids


# ------------------------------------------------------------
# 7. VERIFY FEATURE SIGNUP MONTH CONSISTENCY
# ------------------------------------------------------------

# signup_month is derived from signup_date in the modeling pipeline.
# Verify that the derived month can be calculated consistently.

expected_signup_month = features["signup_date"].dt.month

signup_month_mismatch_count = int(
    expected_signup_month.isna().sum()
)


# ------------------------------------------------------------
# 8. VERIFY TARGET LABEL CONSISTENCY
# ------------------------------------------------------------

target_audit = features[
    ["customer_id", "target_churn", "signup_date"]
].merge(
    subscriptions[
        [
            "customer_id",
            "audit_target_churn",
            "churn_month",
            "outcome_start_month",
            "outcome_end_month",
        ]
    ],
    on="customer_id",
    how="left",
    validate="one_to_one",
    indicator=True,
)

target_audit["target_mismatch"] = (
    target_audit["target_churn"].astype(int)
    != target_audit["audit_target_churn"].astype(int)
)

target_mismatches = target_audit.loc[
    target_audit["target_mismatch"]
].copy()

target_audit.to_csv(
    REPORT_DIR / "target_label_audit.csv",
    index=False,
)


# ------------------------------------------------------------
# 9. AUDIT FEATURE-LEVEL MISSINGNESS
# ------------------------------------------------------------

feature_columns = [
    "plan_type",
    "plan_tier",
    "monthly_price",
    "acquisition_channel",
    "primary_device",
    "age_group",
    "total_workouts",
    "avg_workouts",
    "total_minutes",
    "avg_minutes",
    "total_classes",
    "total_support_tickets",
    "avg_support_tickets",
    "has_missing_minutes",
]

missingness = pd.DataFrame({
    "feature": feature_columns,
    "missing_values": [
        int(features[column].isna().sum())
        for column in feature_columns
    ],
})

missingness["missing_percentage"] = (
    missingness["missing_values"] / len(features)
)

missingness.to_csv(
    REPORT_DIR / "feature_missingness.csv",
    index=False,
)


# ------------------------------------------------------------
# 10. REVIEW LEAKAGE CANDIDATES
# ------------------------------------------------------------

forbidden_model_features = [
    "customer_id",
    "churned",
    "churn_date",
    "cancel_reason",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

feature_set = set(features.columns)

leakage_columns_present = [
    column
    for column in forbidden_model_features
    if column in feature_set
]

# These fields should not be used as predictors.
# This check is based on the feature dataset's column names.
# It does not inspect every downstream model pipeline.


# ------------------------------------------------------------
# 11. DOCUMENT THE FEATURE AVAILABILITY CONTRACT
# ------------------------------------------------------------

feature_contract = pd.DataFrame([
    {
        "feature": "plan_type",
        "source": "Subscription data",
        "earliest_plausible_availability": "At signup, if recorded then",
        "audit_status": "Verify source-system timestamp",
        "risk": "May change if the plan changes after signup",
    },
    {
        "feature": "plan_tier",
        "source": "Subscription data",
        "earliest_plausible_availability": "At signup, if recorded then",
        "audit_status": "Verify source-system timestamp",
        "risk": "May change if the plan changes after signup",
    },
    {
        "feature": "monthly_price",
        "source": "Subscription data",
        "earliest_plausible_availability": "At signup, if recorded then",
        "audit_status": "Verify source-system timestamp",
        "risk": "Price may change after signup",
    },
    {
        "feature": "acquisition_channel",
        "source": "Subscription data",
        "earliest_plausible_availability": "At signup, if recorded then",
        "audit_status": "Verify source-system timestamp",
        "risk": "Should represent the acquisition channel known at signup",
    },
    {
        "feature": "primary_device",
        "source": "Subscription data",
        "earliest_plausible_availability": "At signup only if recorded then",
        "audit_status": "Verify source-system timestamp",
        "risk": "Could be updated later",
    },
    {
        "feature": "age_group",
        "source": "Subscription data",
        "earliest_plausible_availability": "At signup only if recorded then",
        "audit_status": "Verify source-system timestamp",
        "risk": "Could be updated later",
    },
    {
        "feature": "total_workouts",
        "source": "Usage data",
        "earliest_plausible_availability": "After feature-window month +2 closes",
        "audit_status": "Requires complete feature window",
        "risk": "Do not use future usage",
    },
    {
        "feature": "avg_workouts",
        "source": "Usage data",
        "earliest_plausible_availability": "After feature-window month +2 closes",
        "audit_status": "Requires complete feature window",
        "risk": "Do not use future usage",
    },
    {
        "feature": "total_minutes",
        "source": "Usage data",
        "earliest_plausible_availability": "After feature-window month +2 closes",
        "audit_status": "Missing values need explicit handling",
        "risk": "Available records may underestimate activity",
    },
    {
        "feature": "avg_minutes",
        "source": "Usage data",
        "earliest_plausible_availability": "After feature-window month +2 closes",
        "audit_status": "Missing values need explicit handling",
        "risk": "Available records may underestimate activity",
    },
    {
        "feature": "total_classes",
        "source": "Usage data",
        "earliest_plausible_availability": "After feature-window month +2 closes",
        "audit_status": "Requires complete feature window",
        "risk": "Do not use future usage",
    },
    {
        "feature": "total_support_tickets",
        "source": "Usage data",
        "earliest_plausible_availability": "After feature-window month +2 closes",
        "audit_status": "Requires complete feature window",
        "risk": "Support activity may be incomplete at prediction time",
    },
    {
        "feature": "avg_support_tickets",
        "source": "Usage data",
        "earliest_plausible_availability": "After feature-window month +2 closes",
        "audit_status": "Requires complete feature window",
        "risk": "Support activity may be incomplete at prediction time",
    },
    {
        "feature": "has_missing_minutes",
        "source": "Usage data",
        "earliest_plausible_availability": "After feature-window month +2 closes",
        "audit_status": "Available only after usage records arrive",
        "risk": "Missingness may reflect data collection rather than behavior",
    },
    {
        "feature": "signup_month",
        "source": "Signup date",
        "earliest_plausible_availability": "At signup",
        "audit_status": "Consistent if derived from signup date",
        "risk": "Can capture calendar trends that may not persist",
    },
])

feature_contract.to_csv(
    REPORT_DIR / "feature_availability_contract.csv",
    index=False,
)


# ------------------------------------------------------------
# 12. ANALYZE INCOMPLETE USAGE BY PLAN TYPE
# ------------------------------------------------------------

plan_summary = (
    eligible.groupby("plan_type", dropna=False)
    .agg(
        eligible_customers=("customer_id", "size"),
        incomplete_customers=(
            "included_by_three_month_rule",
            lambda values: int((~values).sum()),
        ),
    )
    .reset_index()
)

plan_summary["incomplete_rate"] = (
    plan_summary["incomplete_customers"]
    / plan_summary["eligible_customers"]
)

plan_summary.to_csv(
    REPORT_DIR / "incomplete_usage_by_plan.csv",
    index=False,
)


# ------------------------------------------------------------
# 13. CREATE AUDIT FINDINGS
# ------------------------------------------------------------

incomplete_count = int(
    (~eligible["included_by_three_month_rule"]).sum()
)

included_count = int(
    eligible["included_by_three_month_rule"].sum()
)

all_three_months_count = int(
    (eligible["observed_usage_months"] == 3).sum()
)

feature_rows = len(features)

target_mismatch_count = int(
    target_audit["target_mismatch"].sum()
)

no_feature_usage_months = int(
    (features["usage_months"] != 3).sum()
)

has_missing_minutes_count = int(
    (features["has_missing_minutes"] == 1).sum()
)

summary = {
    "audit_type": "read_only_feature_availability_audit",
    "dataset_end_month": str(DATA_END),
    "feature_window": "Signup month through signup month +2",
    "outcome_window": "Signup month +3 through signup month +5",
    "prediction_point": (
        "After the feature-window data is available, "
        "approximately after signup month +2 closes"
    ),
    "subscription_rows": int(len(subscriptions)),
    "usage_rows": int(len(usage)),
    "feature_rows": int(feature_rows),
    "eligible_before_usage_filter": int(len(eligible)),
    "eligible_with_three_usage_months": int(included_count),
    "eligible_without_three_usage_months": int(incomplete_count),
    "feature_ids_match_expected_three_month_cohort": bool(
        feature_id_match
    ),
    "unexpected_feature_ids": int(len(unexpected_feature_ids)),
    "expected_included_but_missing": int(
        len(expected_included_but_missing)
    ),
    "expected_excluded_but_present": int(
        len(expected_excluded_but_present)
    ),
    "signup_month_mismatch_count": signup_month_mismatch_count,
    "target_mismatch_count": target_mismatch_count,
    "features_with_usage_month_count_not_three": (
        no_feature_usage_months
    ),
    "customers_with_missing_minutes_indicator": (
        has_missing_minutes_count
    ),
    "leakage_candidate_columns_present_in_feature_table": (
        leakage_columns_present
    ),
    "feature_columns_checked": feature_columns,
    "important_caveat": (
        "This audit checks data-level consistency and expected timing. "
        "It cannot prove that source-system fields were available at "
        "the historical prediction timestamp without event timestamps "
        "or source-system documentation."
    ),
}

with open(
    REPORT_DIR / "audit_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(summary, file, indent=4)


# ------------------------------------------------------------
# 14. WRITE HUMAN-READABLE REPORT
# ------------------------------------------------------------

report_lines = [
    "# ChurnShield AI — Feature Availability Audit",
    "",
    "## 1. Audit purpose",
    "",
    "This read-only audit checks feature timing, target timing, "
    "usage coverage, label consistency, and potential leakage.",
    "",
    "## 2. Prediction timeline",
    "",
    "- Feature window: signup month through signup month +2.",
    "- Prediction point: after the required feature-window data is available.",
    "- Outcome window: signup month +3 through signup month +5.",
    "- Latest complete outcome month: December 2025.",
    "",
    "The intended prediction point is after the first three calendar "
    "months of activity have been observed. This is not an at-signup "
    "prediction model.",
    "",
    "## 3. Cohort and coverage",
    "",
    f"- Subscription rows: {len(subscriptions)}",
    f"- Usage rows: {len(usage)}",
    f"- Final feature rows: {feature_rows}",
    f"- Eligible before usage filtering: {len(eligible)}",
    f"- Eligible with three recorded usage months: {included_count}",
    f"- Eligible without three recorded usage months: {incomplete_count}",
    f"- Feature IDs match the reconstructed three-month cohort: {feature_id_match}",
    "",
    "See `usage_coverage_counts.csv`, "
    "`eligible_customer_coverage_audit.csv`, and "
    "`incomplete_usage_by_plan.csv` for details.",
    "",
    "## 4. Consistency checks",
    "",
    f"- Signup-month mismatches: {signup_month_mismatch_count}",
    f"- Target-label mismatches: {target_mismatch_count}",
    f"- Feature rows with usage_months != 3: {no_feature_usage_months}",
    f"- Customers with missing-minutes indicator: {has_missing_minutes_count}",
    f"- Unexpected feature IDs: {len(unexpected_feature_ids)}",
    f"- Expected included customers missing from features: {len(expected_included_but_missing)}",
    f"- Expected excluded customers present in features: {len(expected_excluded_but_present)}",
    "",
    "## 5. Leakage review",
    "",
    "The following columns should not be model predictors: customer_id, "
    "churned, churn_date, cancel_reason, target_churn, signup_date, "
    "usage_months, and no_usage_in_window.",
    "",
    "Columns from the original subscription table such as churn_date, "
    "churned, and cancel_reason are outcome-related information. They "
    "must not enter the model feature matrix.",
    "",
    f"Forbidden candidate columns present in feature table: {leakage_columns_present}",
    "",
    "The absence of these columns is a useful check, but it does not "
    "prove that every remaining feature was historically available.",
    "",
    "## 6. Feature availability contract",
    "",
    "See `feature_availability_contract.csv` for feature-by-feature "
    "timing assumptions and risks.",
    "",
    "The source system must confirm when subscription attributes were "
    "first recorded and whether they can change. Usage aggregates can "
    "only be calculated once the relevant usage records are available.",
    "",
    "## 7. Incomplete usage and selection bias",
    "",
    f"{incomplete_count} eligible customers do not have exactly three "
    "recorded usage months in the feature window. The baseline feature "
    "dataset requires three recorded months.",
    "",
    "Missing rows must not automatically be treated as zero activity "
    "unless the source data contract confirms that an absent monthly "
    "row means zero activity rather than missing collection.",
    "",
    "The exclusion rate should be compared across plan types and other "
    "relevant customer segments. Exclusion can bias model performance "
    "if incomplete records are associated with churn risk or customer type.",
    "",
    "## 8. Important limitations",
    "",
    "1. Month-level dates do not prove the exact timestamp at which data "
    "became available.",
    "2. Source-system event timestamps and documentation are needed to "
    "confirm historical availability.",
    "3. Static subscription columns may represent current values rather "
    "than values at signup.",
    "4. Usage coverage does not establish whether absent rows mean zero "
    "activity or missing data.",
    "5. This audit does not retrain or replace a model.",
    "",
    "## 9. Recommended next steps",
    "",
    "1. Confirm source timestamps and business definitions for every feature.",
    "2. Confirm that predictions occur only after the three-month feature window.",
    "3. Investigate incomplete usage records and possible selection bias.",
    "4. Run a sensitivity experiment for incomplete-coverage customers.",
    "5. Preserve an untouched future cohort for final evaluation.",
    "6. Keep the existing dashboard model unchanged until these checks are reviewed.",
    "",
    "## 10. Output files",
    "",
    "- `audit_summary.json`",
    "- `usage_coverage_counts.csv`",
    "- `eligible_customer_coverage_audit.csv`",
    "- `target_label_audit.csv`",
    "- `feature_missingness.csv`",
    "- `feature_availability_contract.csv`",
    "- `incomplete_usage_by_plan.csv`",
    "- `feature_availability_audit_report.md`",
    "",
    "This is a data-level audit, not proof of production readiness.",
]

REPORT_PATH = REPORT_DIR / "feature_availability_audit_report.md"

REPORT_PATH.write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)


# ------------------------------------------------------------
# 15. PRINT SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("AUDIT RESULTS")
print("=" * 72)

print(f"Eligible before usage filter: {len(eligible)}")
print(f"Eligible with three usage months: {included_count}")
print(f"Eligible without three usage months: {incomplete_count}")

print(
    "Feature IDs match reconstructed three-month cohort: "
    f"{feature_id_match}"
)

print(f"Signup-month mismatches: {signup_month_mismatch_count}")
print(f"Target-label mismatches: {target_mismatch_count}")
print(f"Rows with usage_months != 3: {no_feature_usage_months}")

print(
    "Forbidden candidate columns present: "
    f"{leakage_columns_present}"
)

print("\nIncomplete usage by plan:")
print(
    plan_summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.2%}",
    )
)

print("\n" + "=" * 72)
print("FEATURE AVAILABILITY AUDIT COMPLETED")
print("=" * 72)
print(f"\nReport folder:\n{REPORT_DIR}")
print(f"\nMain report:\n{REPORT_PATH}")
print("\nNo model was trained or modified.")
print("Existing feature and prediction files were not modified.")
