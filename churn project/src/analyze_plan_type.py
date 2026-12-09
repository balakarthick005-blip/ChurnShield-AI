from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "churn_features.csv"
)

REPORT_DIR = PROJECT_DIR / "reports" / "models"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

df["signup_date"] = pd.to_datetime(
    df["signup_date"],
    errors="raise",
)

# --------------------------------------------------
# 1. OVERALL PLAN-TYPE DISTRIBUTION
# --------------------------------------------------

print("\n--- Plan type distribution ---")

plan_distribution = (
    df.groupby("plan_type", dropna=False)
    .agg(
        customers=("target_churn", "size"),
        churners=("target_churn", "sum"),
        churn_rate=("target_churn", "mean"),
    )
    .reset_index()
)

plan_distribution["churn_rate_pct"] = (
    plan_distribution["churn_rate"] * 100
)

print(
    plan_distribution[
        [
            "plan_type",
            "customers",
            "churners",
            "churn_rate_pct",
        ]
    ].round(2).to_string(index=False)
)

plan_distribution.to_csv(
    REPORT_DIR / "plan_type_analysis.csv",
    index=False,
)

# --------------------------------------------------
# 2. PLAN TYPE BY CHRONOLOGICAL COHORT
# --------------------------------------------------

signup_month = df["signup_date"].dt.to_period("M")

cohorts = {
    "Train": (
        (signup_month >= "2024-07")
        & (signup_month < "2024-10")
    ),
    "Validation": (
        (signup_month >= "2024-10")
        & (signup_month < "2024-12")
    ),
    "Test": (
        (signup_month >= "2025-04")
        & (signup_month < "2025-08")
    ),
}

cohort_frames = []

for cohort_name, mask in cohorts.items():

    cohort_df = df.loc[mask].copy()

    print(f"\n--- {cohort_name}: plan types ---")

    cohort_summary = (
        cohort_df.groupby("plan_type", dropna=False)
        .agg(
            customers=("target_churn", "size"),
            churners=("target_churn", "sum"),
            churn_rate=("target_churn", "mean"),
        )
        .reset_index()
    )

    cohort_summary["cohort"] = cohort_name

    cohort_summary["churn_rate_pct"] = (
        cohort_summary["churn_rate"] * 100
    )

    print(
        cohort_summary[
            [
                "plan_type",
                "customers",
                "churners",
                "churn_rate_pct",
            ]
        ].round(2).to_string(index=False)
    )

    cohort_frames.append(cohort_summary)

cohort_results = pd.concat(
    cohort_frames,
    ignore_index=True,
)

cohort_results.to_csv(
    REPORT_DIR / "plan_type_cohort_analysis.csv",
    index=False,
)

print("\nReports saved:")
print(REPORT_DIR / "plan_type_analysis.csv")
print(REPORT_DIR / "plan_type_cohort_analysis.csv")