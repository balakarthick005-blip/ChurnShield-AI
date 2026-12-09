
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

FEATURES_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"
SUBSCRIPTIONS_PATH = PROJECT_DIR / "data" / "processed" / "subscriptions_clean.csv"
USAGE_PATH = PROJECT_DIR / "data" / "processed" / "usage_clean.csv"

features = pd.read_csv(FEATURES_PATH, parse_dates=["signup_date"])
subscriptions = pd.read_csv(
    SUBSCRIPTIONS_PATH,
    parse_dates=["signup_date", "churn_date"],
)
usage = pd.read_csv(USAGE_PATH)

usage["month"] = pd.to_datetime(usage["month"])

# Select customers with only one observed usage month in the feature window.
one_month_ids = features.loc[
    features["usage_months"] == 1, "customer_id"
]

one_month = features[
    features["customer_id"].isin(one_month_ids)
].copy()

# Show every usage record for these customers.
records = usage[usage["customer_id"].isin(one_month_ids)].copy()

print("--- Usage records for one-month customers ---")
print("Total usage records:", len(records))
print("Distinct usage months per customer:")
print(records.groupby("customer_id")["month"].nunique().value_counts())

print("\n--- First 30 customers: observed usage months ---")
month_lists = (
    records.sort_values("month")
    .groupby("customer_id")["month"]
    .apply(lambda s: ", ".join(s.dt.strftime("%Y-%m")))
    .rename("observed_months")
)

details = one_month.merge(month_lists, on="customer_id", how="left")
details = details.merge(
    subscriptions[["customer_id", "churned", "churn_date"]],
    on="customer_id",
    how="left",
)

columns = [
    "customer_id",
    "signup_date",
    "usage_months",
    "observed_months",
    "target_churn",
    "churned",
    "churn_date",
]

print(details[columns].head(30).to_string(index=False))

print("\n--- Target counts by observed usage-month count ---")
print(
    features.groupby("usage_months")["target_churn"]
    .value_counts()
    .unstack(fill_value=0)
    .to_string()
)
