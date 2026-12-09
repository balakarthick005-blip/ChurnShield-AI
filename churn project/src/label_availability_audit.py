from pathlib import Path
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"

# Load existing feature dataset (read-only)
df = pd.read_csv(DATA_PATH, parse_dates=["signup_date"])

# Calculate the target outcome's final month
signup_month = df["signup_date"].dt.to_period("M")
outcome_end_month = signup_month + 5

print("=" * 60)
print("CHURNSHIELD AI - LABEL AVAILABILITY AUDIT")
print("=" * 60)

print(f"\nTotal customers: {len(df)}")

# A label is fully observable only after its outcome month has ended.
cutoffs = [
    "2025-01-01",
    "2025-03-01",
    "2025-06-01",
    "2025-09-01",
    "2026-01-01",
]

print("\n--- LABEL AVAILABILITY BY CUTOFF ---")

for cutoff_text in cutoffs:
    cutoff = pd.Period(cutoff_text, freq="M")

    # At the start of the cutoff month, only outcomes ending
    # in earlier months are fully observed.
    available = outcome_end_month < cutoff

    print(
        f"Cutoff {cutoff_text}: "
        f"{int(available.sum())} labels available; "
        f"{int((~available).sum())} not yet fully observed"
    )

print("\n--- BY SIGNUP COHORT ---")

cohort_summary = pd.DataFrame({
    "signup_month": signup_month.astype(str),
    "outcome_end_month": outcome_end_month.astype(str),
})

summary = (
    cohort_summary.groupby("signup_month")
    .agg(
        customers=("outcome_end_month", "size"),
        outcome_end=("outcome_end_month", "first"),
    )
)

print(summary.to_string())

print("\nAudit completed. No files were modified.")
