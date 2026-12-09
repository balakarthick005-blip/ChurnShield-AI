
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# CHURNSHIELD AI - TEMPORAL SPLIT AUDIT
# Read-only audit: does not modify existing files.
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"

df = pd.read_csv(DATA_PATH, parse_dates=["signup_date"])

# Derive signup and outcome months.
df["signup_month"] = df["signup_date"].dt.to_period("M")
df["outcome_end_month"] = df["signup_month"] + 5

TARGET = "target_churn"

print("=" * 70)
print("CHURNSHIELD AI - TEMPORAL SPLIT AUDIT")
print("=" * 70)

print(f"\nTotal customers: {len(df)}")
print(f"Total churners: {int(df[TARGET].sum())}")
print(f"Overall target churn rate: {df[TARGET].mean():.2%}")

# A label is available at a cutoff only when its outcome
# window ended before the start of that cutoff month.
cutoff_dates = [
    "2025-01-01",
    "2025-03-01",
    "2025-06-01",
    "2025-09-01",
    "2026-01-01",
]

print("\n--- TRAINING LABEL AVAILABILITY ---")

for cutoff_text in cutoff_dates:
    cutoff_month = pd.Period(cutoff_text, freq="M")

    available = df["outcome_end_month"] < cutoff_month
    subset = df.loc[available]

    print(
        f"Cutoff {cutoff_text} | "
        f"Customers: {len(subset):4d} | "
        f"Churners: {int(subset[TARGET].sum()):3d} | "
        f"Non-churners: {int((subset[TARGET] == 0).sum()):4d} | "
        f"Churn rate: {subset[TARGET].mean():.2%}"
        if len(subset)
        else f"Cutoff {cutoff_text} | No labels available"
    )

# Proposed historical experiment:
# Train labels available by June 2025.
# Evaluate later signup cohorts only after their labels mature.
print("\n--- PROPOSED TEMPORAL SPLIT ---")

train_cutoff = pd.Period("2025-06", freq="M")
validation_cutoff = pd.Period("2025-09", freq="M")
test_cutoff = pd.Period("2026-01", freq="M")

train_mask = df["outcome_end_month"] < train_cutoff

# Validation outcomes end in June-August 2025.
validation_mask = (
    (df["outcome_end_month"] >= train_cutoff)
    & (df["outcome_end_month"] < validation_cutoff)
)

# Test outcomes end in September-December 2025.
test_mask = (
    (df["outcome_end_month"] >= validation_cutoff)
    & (df["outcome_end_month"] < test_cutoff)
)

splits = {
    "TRAIN": train_mask,
    "VALIDATION": validation_mask,
    "TEST": test_mask,
}

for name, mask in splits.items():
    subset = df.loc[mask]

    if subset.empty:
        print(f"\n{name}: No customers")
        continue

    churners = int(subset[TARGET].sum())
    non_churners = int((subset[TARGET] == 0).sum())

    print(f"\n{name}")
    print(f"  Customers: {len(subset)}")
    print(f"  Churners: {churners}")
    print(f"  Non-churners: {non_churners}")
    print(f"  Churn rate: {subset[TARGET].mean():.2%}")
    print(
        "  Signup range: "
        f"{subset['signup_month'].min()} to "
        f"{subset['signup_month'].max()}"
    )
    print(
        "  Outcome-end range: "
        f"{subset['outcome_end_month'].min()} to "
        f"{subset['outcome_end_month'].max()}"
    )

print("\n--- SIGNUP COHORT SUMMARY ---")

cohort_summary = (
    df.groupby("signup_month")
    .agg(
        customers=(TARGET, "size"),
        churners=(TARGET, "sum"),
        outcome_end=("outcome_end_month", "first"),
    )
)

cohort_summary["non_churners"] = (
    cohort_summary["customers"] - cohort_summary["churners"]
)
cohort_summary["churn_rate"] = (
    cohort_summary["churners"] / cohort_summary["customers"]
)

print(cohort_summary.to_string())

print("\nAudit completed. No files were modified.")
