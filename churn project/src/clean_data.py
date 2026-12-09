
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def find_csv(filename: str) -> Path:
    """Find a CSV file by name inside the raw-data folder."""
    matches = list(RAW_DIR.rglob(filename))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {filename}, found {len(matches)}. "
            "Check the dataset folder."
        )

    return matches[0]


def main():
    subscriptions_path = find_csv("subscriptions.csv")
    usage_path = find_csv("usage.csv")

    subscriptions = pd.read_csv(subscriptions_path)
    usage = pd.read_csv(usage_path)

    print("Original subscription shape:", subscriptions.shape)
    print("Original usage shape:", usage.shape)

    # Validate the customer key before further processing.
    if subscriptions["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs in subscriptions.")

    # Parse dates; report failures instead of silently ignoring them.
    subscriptions["signup_date"] = pd.to_datetime(
        subscriptions["signup_date"], errors="coerce"
    )
    subscriptions["churn_date"] = pd.to_datetime(
        subscriptions["churn_date"], errors="coerce"
    )

    if subscriptions["signup_date"].isna().any():
        raise ValueError("Invalid or missing signup dates detected.")

    usage["month"] = pd.to_datetime(
        usage["month"] + "-01", errors="coerce"
    )

    if usage["month"].isna().any():
        raise ValueError("Invalid usage months detected.")

    # Remove exact duplicates only from the working copy.
    before = len(usage)
    usage = usage.drop_duplicates().copy()
    removed = before - len(usage)

    print("\nExact duplicate usage rows removed:", removed)
    print("Usage shape after deduplication:", usage.shape)

    # Check whether each customer has at most one row per month.
    repeated_pairs = usage.duplicated(
        subset=["customer_id", "month"]
    ).sum()

    print("Repeated customer-month pairs remaining:", repeated_pairs)

    if repeated_pairs:
        print(
            "Warning: Some customer-month pairs still repeat. "
            "Investigate before aggregating."
        )

    # Check customer IDs across both tables.
    subscription_ids = set(subscriptions["customer_id"])
    usage_ids = set(usage["customer_id"])

    print("\nCustomers without usage:", len(subscription_ids - usage_ids))
    print("Usage IDs without subscription:", len(usage_ids - subscription_ids))

    # Report missing values; do not impute them yet.
    print("\nMissing values in subscriptions:")
    print(subscriptions.isna().sum().to_string())

    print("\nMissing values in usage:")
    print(usage.isna().sum().to_string())

    # Save cleaned copies. The original files remain unchanged.
    subscriptions.to_csv(
        PROCESSED_DIR / "subscriptions_clean.csv", index=False
    )
    usage.to_csv(
        PROCESSED_DIR / "usage_clean.csv", index=False
    )

    print("\nSaved cleaned datasets to:", PROCESSED_DIR)
    print("Data cleaning completed.")


if __name__ == "__main__":
    main()
