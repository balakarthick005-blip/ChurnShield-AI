
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CHURNSHIELD AI - BUSINESS-FOCUSED EVALUATION
#
# Evaluates:
# 1. Top 10%, 20%, and 30% highest-risk customers
# 2. Retention-team contact limits of 50, 100, and 150 customers
# 3. Probability calibration
#
# Uses predictions from fair_model_comparison.py.
# Does NOT train or modify any model.
# ============================================================


PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_DIR
    / "reports"
    / "models"
    / "fair_comparison"
    / "test_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "models"
    / "business_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


MODEL_PROBABILITY_COLUMNS = {
    "Logistic Regression": "logistic_regression_probability",
    "Random Forest": "random_forest_probability",
}

TOP_PERCENTAGES = [10, 20, 30]
CONTACT_CAPACITIES = [50, 100, 150]
CALIBRATION_BINS = 5


# ------------------------------------------------------------
# 1. LOAD AND VALIDATE PREDICTIONS
# ------------------------------------------------------------

print("=" * 72)
print("CHURNSHIELD AI - BUSINESS EVALUATION")
print("=" * 72)

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Prediction file not found:\n{INPUT_PATH}\n\n"
        "Run src/fair_model_comparison.py first."
    )

df = pd.read_csv(INPUT_PATH)

required_columns = {
    "customer_id",
    "actual_churn",
    *MODEL_PROBABILITY_COLUMNS.values(),
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

if df.empty:
    raise ValueError("Prediction dataset is empty.")

if df["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs detected.")

if df["actual_churn"].isna().any():
    raise ValueError("Missing actual churn labels detected.")

if not set(df["actual_churn"].unique()).issubset({0, 1}):
    raise ValueError("actual_churn must contain only 0 and 1.")

for model_name, probability_column in MODEL_PROBABILITY_COLUMNS.items():
    probabilities = df[probability_column]

    if probabilities.isna().any():
        raise ValueError(
            f"Missing probabilities for {model_name}."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"Invalid probabilities for {model_name}."
        )

    if not probabilities.between(0, 1).all():
        raise ValueError(
            f"Probabilities outside [0, 1] for {model_name}."
        )

actual_churners = int(df["actual_churn"].sum())
overall_churn_rate = float(df["actual_churn"].mean())

print(f"\nTest customers: {len(df)}")
print(f"Actual churners: {actual_churners}")
print(f"Actual churn rate: {overall_churn_rate:.2%}")


# ------------------------------------------------------------
# 2. TOP-RISK CUSTOMER ANALYSIS
# ------------------------------------------------------------

top_risk_results = []
ranked_customer_tables = []

print("\n" + "=" * 72)
print("TOP-RISK CUSTOMER ANALYSIS")
print("=" * 72)

for model_name, probability_column in MODEL_PROBABILITY_COLUMNS.items():

    ranked = df[
        ["customer_id", "actual_churn", probability_column]
    ].copy()

    ranked = ranked.sort_values(
        by=probability_column,
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    ranked["risk_rank"] = np.arange(1, len(ranked) + 1)
    ranked["risk_percentile"] = (
        ranked["risk_rank"] / len(ranked) * 100
    )

    ranked["model"] = model_name

    ranked_customer_tables.append(
        ranked.rename(
            columns={
                probability_column: "predicted_churn_probability"
            }
        )
    )

    print(f"\n{model_name}")

    for percentage in TOP_PERCENTAGES:

        number_to_select = max(
            1,
            int(np.ceil(len(ranked) * percentage / 100)),
        )

        selected = ranked.head(number_to_select)

        actual_churners_selected = int(
            selected["actual_churn"].sum()
        )

        precision_at_k = float(
            selected["actual_churn"].mean()
        )

        recall_at_k = (
            actual_churners_selected / actual_churners
            if actual_churners > 0
            else 0.0
        )

        lift = (
            precision_at_k / overall_churn_rate
            if overall_churn_rate > 0
            else np.nan
        )

        result = {
            "model": model_name,
            "selection": f"Top {percentage}%",
            "selected_customers": number_to_select,
            "actual_churners_selected": actual_churners_selected,
            "precision_at_k": precision_at_k,
            "recall_at_k": recall_at_k,
            "lift_over_overall_rate": lift,
            "overall_test_churn_rate": overall_churn_rate,
        }

        top_risk_results.append(result)

        print(
            f"  Top {percentage}% ({number_to_select} customers): "
            f"{actual_churners_selected} churners | "
            f"Precision: {precision_at_k:.2%} | "
            f"Recall: {recall_at_k:.2%} | "
            f"Lift: {lift:.2f}x"
        )


top_risk_df = pd.DataFrame(top_risk_results)

top_risk_df.to_csv(
    OUTPUT_DIR / "top_risk_analysis.csv",
    index=False,
)

all_ranked_customers = pd.concat(
    ranked_customer_tables,
    ignore_index=True,
)

all_ranked_customers.to_csv(
    OUTPUT_DIR / "ranked_test_customers.csv",
    index=False,
)


# ------------------------------------------------------------
# 3. RETENTION TEAM CAPACITY SIMULATION
# ------------------------------------------------------------

capacity_results = []

print("\n" + "=" * 72)
print("RETENTION TEAM CAPACITY SIMULATION")
print("=" * 72)

for model_name, probability_column in MODEL_PROBABILITY_COLUMNS.items():

    ranked = df.sort_values(
        by=probability_column,
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    print(f"\n{model_name}")

    for capacity in CONTACT_CAPACITIES:

        actual_capacity = min(capacity, len(ranked))
        selected = ranked.head(actual_capacity)

        true_positives = int(selected["actual_churn"].sum())
        false_positives = actual_capacity - true_positives

        precision_at_capacity = (
            true_positives / actual_capacity
            if actual_capacity > 0
            else 0.0
        )

        recall_at_capacity = (
            true_positives / actual_churners
            if actual_churners > 0
            else 0.0
        )

        lift = (
            precision_at_capacity / overall_churn_rate
            if overall_churn_rate > 0
            else np.nan
        )

        result = {
            "model": model_name,
            "contact_capacity": capacity,
            "customers_contacted": actual_capacity,
            "actual_churners_in_selected_group": true_positives,
            "non_churners_in_selected_group": false_positives,
            "precision_at_capacity": precision_at_capacity,
            "recall_at_capacity": recall_at_capacity,
            "lift_over_overall_rate": lift,
            "overall_test_churn_rate": overall_churn_rate,
        }

        capacity_results.append(result)

        print(
            f"  Contact {actual_capacity}: "
            f"{true_positives} actual churners | "
            f"{false_positives} non-churners | "
            f"Precision: {precision_at_capacity:.2%} | "
            f"Recall: {recall_at_capacity:.2%} | "
            f"Lift: {lift:.2f}x"
        )


capacity_df = pd.DataFrame(capacity_results)

capacity_df.to_csv(
    OUTPUT_DIR / "retention_capacity_analysis.csv",
    index=False,
)


# ------------------------------------------------------------
# 4. PROBABILITY CALIBRATION ANALYSIS
# ------------------------------------------------------------

calibration_results = []

print("\n" + "=" * 72)
print("PROBABILITY CALIBRATION")
print("=" * 72)

for model_name, probability_column in MODEL_PROBABILITY_COLUMNS.items():

    calibration_data = df[
        ["actual_churn", probability_column]
    ].copy()

    calibration_data = calibration_data.rename(
        columns={
            probability_column: "predicted_probability"
        }
    )

    # Rank-based bins produce approximately equal-sized groups.
    # Duplicate edges can occur when probabilities are tied.
    calibration_data["risk_group"] = pd.qcut(
        calibration_data["predicted_probability"].rank(
            method="first"
        ),
        q=CALIBRATION_BINS,
        labels=False,
    ) + 1

    grouped = calibration_data.groupby(
        "risk_group",
        observed=True,
    )

    for risk_group, group in grouped:

        predicted_rate = float(
            group["predicted_probability"].mean()
        )

        observed_rate = float(
            group["actual_churn"].mean()
        )

        result = {
            "model": model_name,
            "risk_group": int(risk_group),
            "customers": int(len(group)),
            "mean_predicted_probability": predicted_rate,
            "observed_churn_rate": observed_rate,
            "absolute_calibration_gap": abs(
                predicted_rate - observed_rate
            ),
            "churners": int(group["actual_churn"].sum()),
        }

        calibration_results.append(result)

        print(
            f"{model_name} | Group {risk_group}: "
            f"n={len(group)} | "
            f"Predicted={predicted_rate:.2%} | "
            f"Observed={observed_rate:.2%}"
        )


calibration_df = pd.DataFrame(calibration_results)

calibration_df.to_csv(
    OUTPUT_DIR / "calibration_analysis.csv",
    index=False,
)


# ------------------------------------------------------------
# 5. CREATE A SHORT BUSINESS SUMMARY
# ------------------------------------------------------------

summary_lines = [
    "CHURNSHIELD AI - BUSINESS EVALUATION SUMMARY",
    "=" * 55,
    "",
    f"Test customers: {len(df)}",
    f"Actual churners: {actual_churners}",
    f"Overall observed churn rate: {overall_churn_rate:.2%}",
    "",
    "TOP-RISK ANALYSIS",
    "-" * 55,
]

for _, row in top_risk_df.iterrows():

    summary_lines.append(
        f"{row['model']} | {row['selection']}: "
        f"{int(row['actual_churners_selected'])} actual churners "
        f"among {int(row['selected_customers'])} selected customers; "
        f"precision={row['precision_at_k']:.2%}; "
        f"recall={row['recall_at_k']:.2%}; "
        f"lift={row['lift_over_overall_rate']:.2f}x"
    )

summary_lines.extend([
    "",
    "RETENTION CAPACITY",
    "-" * 55,
])

for _, row in capacity_df.iterrows():

    summary_lines.append(
        f"{row['model']} | Capacity {int(row['contact_capacity'])}: "
        f"{int(row['actual_churners_in_selected_group'])} actual churners "
        f"among {int(row['customers_contacted'])} selected customers; "
        f"precision={row['precision_at_capacity']:.2%}; "
        f"recall={row['recall_at_capacity']:.2%}"
    )

summary_lines.extend([
    "",
    "IMPORTANT LIMITATIONS",
    "-" * 55,
    "- This is a retrospective analysis of the existing test cohort.",
    "- Ranking metrics describe how well the model prioritizes customers.",
    "- Identifying a likely churner does not prove an intervention will help.",
    "- No retention success, revenue savings, or causal impact is estimated.",
    "- Calibration groups are descriptive and can be noisy.",
    "- Previously examined test cohorts are not an untouched benchmark.",
])

summary_path = OUTPUT_DIR / "business_evaluation_summary.txt"

summary_path.write_text(
    "\n".join(summary_lines),
    encoding="utf-8",
)


# ------------------------------------------------------------
# 6. FINISH
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("BUSINESS EVALUATION COMPLETED")
print("=" * 72)

print(f"\nResults folder:\n{OUTPUT_DIR}")

print("\nFiles created:")
print("  top_risk_analysis.csv")
print("  ranked_test_customers.csv")
print("  retention_capacity_analysis.csv")
print("  calibration_analysis.csv")
print("  business_evaluation_summary.txt")

print("\nNo model was trained or modified.")
print("No existing files were overwritten.")
