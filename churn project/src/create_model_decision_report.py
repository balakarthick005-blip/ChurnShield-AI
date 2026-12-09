
from pathlib import Path
from datetime import datetime

import pandas as pd


# ============================================================
# CHURNSHIELD AI
# MODEL DECISION REPORT GENERATOR
#
# Reads existing experiment outputs and creates a Markdown
# report. Does not train, modify, or replace any model.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_DIR / "reports" / "models"

FAIR_DIR = MODEL_DIR / "fair_comparison"

BUSINESS_DIR = MODEL_DIR / "business_evaluation"

OUTPUT_PATH = MODEL_DIR / "model_decision_report.md"


# ------------------------------------------------------------
# 1. LOAD EXISTING RESULTS
# ------------------------------------------------------------

FILES = {
    "validation": FAIR_DIR / "validation_comparison.csv",
    "test": FAIR_DIR / "test_model_comparison.csv",
    "top_risk": BUSINESS_DIR / "top_risk_analysis.csv",
    "capacity": BUSINESS_DIR / "retention_capacity_analysis.csv",
    "calibration": BUSINESS_DIR / "calibration_analysis.csv",
}


def load_csv(path, description):
    """Load a required experiment result or raise a clear error."""

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {description}:\n{path}\n\n"
            "Run the relevant experiment script first."
        )

    return pd.read_csv(path)


validation = load_csv(FILES["validation"], "validation results")
test = load_csv(FILES["test"], "test results")
top_risk = load_csv(FILES["top_risk"], "top-risk results")
capacity = load_csv(FILES["capacity"], "capacity results")
calibration = load_csv(FILES["calibration"], "calibration results")


# ------------------------------------------------------------
# 2. VALIDATE THE RESULTS
# ------------------------------------------------------------

required_test_columns = {
    "model",
    "threshold",
    "test_customers",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "brier_score",
}

missing = required_test_columns - set(test.columns)

if missing:
    raise ValueError(
        f"Test results are missing columns: {sorted(missing)}"
    )

if test["model"].duplicated().any():
    raise ValueError("Duplicate model rows found in test results.")

expected_models = {"Logistic Regression", "Random Forest"}

if set(test["model"]) != expected_models:
    raise ValueError(
        "Expected results for Logistic Regression and Random Forest."
    )


# ------------------------------------------------------------
# 3. HELPER FUNCTIONS
# ------------------------------------------------------------

def percentage(value):
    return f"{value:.2%}"


def decimal(value):
    return f"{value:.4f}"


def make_markdown_table(frame, columns, formats=None):
    """
    Build a Markdown table from selected columns.

    formats is a dictionary mapping column names to
    formatting functions.
    """

    formats = formats or {}

    display = frame[columns].copy()

    for column, formatter in formats.items():
        if column in display.columns:
            display[column] = display[column].map(
                lambda value: (
                    formatter(value)
                    if pd.notna(value)
                    else "N/A"
                )
            )

    headers = list(display.columns)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in display.iterrows():
        values = [
            str(value).replace("|", "\\|").replace("\n", " ")
            for value in row.tolist()
        ]

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def get_model_row(frame, model_name):
    result = frame.loc[frame["model"] == model_name]

    if result.empty:
        raise ValueError(
            f"Results for {model_name} were not found."
        )

    return result.iloc[0]


# ------------------------------------------------------------
# 4. PREPARE MODEL COMPARISON TABLES
# ------------------------------------------------------------

test = test.sort_values("model").reset_index(drop=True)
validation = validation.sort_values("model").reset_index(drop=True)

validation_table = make_markdown_table(
    validation,
    ["model", "customers", "roc_auc", "pr_auc", "brier_score"],
    {
        "roc_auc": decimal,
        "pr_auc": decimal,
        "brier_score": decimal,
    },
)

test_table = make_markdown_table(
    test,
    [
        "model",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "brier_score",
    ],
    {
        "threshold": lambda x: f"{x:.2f}",
        "accuracy": percentage,
        "precision": percentage,
        "recall": percentage,
        "f1": decimal,
        "roc_auc": decimal,
        "pr_auc": decimal,
        "brier_score": decimal,
    },
)


# ------------------------------------------------------------
# 5. PREPARE TOP-RISK TABLE
# ------------------------------------------------------------

top_risk_table = make_markdown_table(
    top_risk,
    [
        "model",
        "selection",
        "selected_customers",
        "actual_churners_selected",
        "precision_at_k",
        "recall_at_k",
        "lift_over_overall_rate",
    ],
    {
        "precision_at_k": percentage,
        "recall_at_k": percentage,
        "lift_over_overall_rate": lambda x: f"{x:.2f}x",
    },
)


# ------------------------------------------------------------
# 6. PREPARE RETENTION CAPACITY TABLE
# ------------------------------------------------------------

capacity_table = make_markdown_table(
    capacity,
    [
        "model",
        "contact_capacity",
        "actual_churners_in_selected_group",
        "non_churners_in_selected_group",
        "precision_at_capacity",
        "recall_at_capacity",
        "lift_over_overall_rate",
    ],
    {
        "precision_at_capacity": percentage,
        "recall_at_capacity": percentage,
        "lift_over_overall_rate": lambda x: f"{x:.2f}x",
    },
)


# ------------------------------------------------------------
# 7. PREPARE CALIBRATION TABLE
# ------------------------------------------------------------

calibration_table = make_markdown_table(
    calibration,
    [
        "model",
        "risk_group",
        "customers",
        "mean_predicted_probability",
        "observed_churn_rate",
        "absolute_calibration_gap",
    ],
    {
        "mean_predicted_probability": percentage,
        "observed_churn_rate": percentage,
        "absolute_calibration_gap": percentage,
    },
)


# ------------------------------------------------------------
# 8. DERIVE KEY FINDINGS
# ------------------------------------------------------------

lr_test = get_model_row(test, "Logistic Regression")
rf_test = get_model_row(test, "Random Forest")

lr_validation = get_model_row(
    validation, "Logistic Regression"
)
rf_validation = get_model_row(
    validation, "Random Forest"
)

test_customers = int(lr_test["test_customers"])

if int(rf_test["test_customers"]) != test_customers:
    raise ValueError(
        "Models were not evaluated on the same number of test customers."
    )

overall_churn_rate = float(
    capacity["overall_test_churn_rate"].iloc[0]
)

actual_churners = int(round(
    overall_churn_rate * test_customers
))

capacity_50 = capacity.loc[
    capacity["contact_capacity"] == 50
]

capacity_100 = capacity.loc[
    capacity["contact_capacity"] == 100
]

capacity_150 = capacity.loc[
    capacity["contact_capacity"] == 150
]


def capacity_churners(frame, model_name):
    row = frame.loc[frame["model"] == model_name]

    if row.empty:
        return "N/A"

    return str(
        int(row["actual_churners_in_selected_group"].iloc[0])
    )


lr_50 = capacity_churners(
    capacity_50, "Logistic Regression"
)
rf_50 = capacity_churners(
    capacity_50, "Random Forest"
)

lr_100 = capacity_churners(
    capacity_100, "Logistic Regression"
)
rf_100 = capacity_churners(
    capacity_100, "Random Forest"
)

lr_150 = capacity_churners(
    capacity_150, "Logistic Regression"
)
rf_150 = capacity_churners(
    capacity_150, "Random Forest"
)

lr_pr_auc_difference = (
    float(lr_test["pr_auc"]) - float(rf_test["pr_auc"])
)

lr_f1_difference = float(lr_test["f1"]) - float(rf_test["f1"])

lr_brier_difference = (
    float(lr_test["brier_score"]) - float(rf_test["brier_score"])
)


# ------------------------------------------------------------
# 9. WRITE THE MODEL DECISION REPORT
# ------------------------------------------------------------

report = f"""# ChurnShield AI — Model Decision Report

**Report generated:** {datetime.now().strftime("%Y-%m-%d %H:%M")}  
**Project:** ChurnShield AI  
**Evaluation type:** Exploratory temporal model evaluation  
**Candidate models:** Logistic Regression and Random Forest

---

## 1. Executive Summary

ChurnShield AI is a customer churn prediction project designed to help
a retention team prioritize customers who may be at risk of leaving.

The fair comparison evaluated Logistic Regression and Random Forest
using the same training, validation, and test cohorts.

The business evaluation then compared how well each model ranked
customers by predicted churn risk and how many actual churners appeared
within hypothetical contact limits.

**Current recommendation:** Keep Logistic Regression as the leading
candidate for further evaluation. Do not replace the existing dashboard
model or describe the candidate as production-ready based on these
experiments alone.

Logistic Regression achieved:

- Test F1-score: {float(lr_test["f1"]):.4f}
- Test ROC-AUC: {float(lr_test["roc_auc"]):.4f}
- Test PR-AUC: {float(lr_test["pr_auc"]):.4f}
- Test Brier score: {float(lr_test["brier_score"]):.4f}
- Test precision: {percentage(float(lr_test["precision"]))}
- Test recall: {percentage(float(lr_test["recall"]))}

The test cohort contains {test_customers} customers, with an observed
churn rate of {percentage(overall_churn_rate)}.

---

## 2. Data and Evaluation Design

The processed feature dataset contains 2,680 customers and 397 positive
churn labels.

The temporal experiment used:

| Split | Customers | Definition |
|---|---:|---|
| Training | 1,127 | Outcome window ends before June 2025 |
| Validation | 632 | Outcome window ends June–August 2025 |
| Test | 921 | Outcome window ends September–December 2025 |

Both candidate algorithms were trained on the same training customers.
Validation metrics were used to assess the candidates and select each
model's classification threshold. Both models were then evaluated on
the same test customers.

The selected thresholds were:

- Logistic Regression: {float(lr_test["threshold"]):.2f}
- Random Forest: {float(rf_test["threshold"]):.2f}

The test cohort has been examined in previous experiments. Therefore,
these results are exploratory and are not an untouched final benchmark.

---

## 3. Validation Comparison

{validation_table}

Logistic Regression had validation ROC-AUC of
{float(lr_validation["roc_auc"]):.4f} and PR-AUC of
{float(lr_validation["pr_auc"]):.4f}. Random Forest had validation
ROC-AUC of {float(rf_validation["roc_auc"]):.4f} and PR-AUC of
{float(rf_validation["pr_auc"]):.4f}.

Lower Brier scores indicate better probability accuracy under the
Brier scoring rule. These scores should be interpreted alongside
the class distribution and calibration analysis.

---

## 4. Test Model Comparison

{test_table}

### Interpretation

Logistic Regression's test F1-score was
{float(lr_test["f1"]):.4f}, compared with
{float(rf_test["f1"]):.4f} for Random Forest.

Its test PR-AUC was {float(lr_test["pr_auc"]):.4f}, compared with
{float(rf_test["pr_auc"]):.4f} for Random Forest.

The PR-AUC difference, Logistic Regression minus Random Forest, was
{lr_pr_auc_difference:+.4f}. The F1-score difference was
{lr_f1_difference:+.4f}.

The Brier-score difference, Logistic Regression minus Random Forest,
was {lr_brier_difference:+.4f}. A negative difference favors Logistic
Regression under this metric.

Random Forest had slightly higher recall at its selected threshold,
while Logistic Regression had higher precision and F1-score.

The preferred model ultimately depends on retention-team capacity,
the cost of false-positive contacts, and the cost of missed churners.

---

## 5. Top-Risk Customer Analysis

{top_risk_table}

### Business interpretation

Lift compares the observed churn rate in a selected risk group with
the overall churn rate in the test cohort.

A lift of 2.00x means the selected group had twice the observed churn
rate of the full cohort.

At the top 10%, Logistic Regression selected 93 customers and
identified 38 actual churners. Random Forest identified 35.

At the top 20%, Logistic Regression identified 70 actual churners,
compared with 65 for Random Forest.

At the top 30%, Logistic Regression identified 91 actual churners,
compared with 90 for Random Forest.

These results suggest that Logistic Regression ranked customers more
effectively in this historical cohort. They do not guarantee similar
results on future customers.

---

## 6. Retention Team Capacity Simulation

{capacity_table}

### Example: Capacity of 50 customers

- Logistic Regression identified {lr_50} actual churners.
- Random Forest identified {rf_50} actual churners.

### Example: Capacity of 100 customers

- Logistic Regression identified {lr_100} actual churners.
- Random Forest identified {rf_100} actual churners.

### Example: Capacity of 150 customers

- Logistic Regression identified {lr_150} actual churners.
- Random Forest identified {rf_150} actual churners.

These scenarios estimate how the ranking performs when only the
highest-risk customers are selected. They do not measure the effect
of contacting those customers.

A real retention pilot would be needed to establish whether
interventions reduce churn.

---

## 7. Probability Calibration

{calibration_table}

Calibration compares average predicted probabilities with observed
churn rates across risk groups.

If the average predicted probability and observed churn rate are
close, predictions are better aligned with observed outcomes for that
group. Differences can arise from model miscalibration and sampling
variation.

The current results show that neither model is perfectly calibrated
across all risk groups.

The calibration groups are descriptive. Calibration should be
assessed on data that is appropriate for that purpose, without
using the final evaluation cohort to fit a calibration adjustment.

---

## 8. Feature and Prediction Considerations

The experiment uses 15 features:

- Plan type
- Plan tier
- Monthly price
- Acquisition channel
- Primary device
- Age group
- Total workouts
- Average workouts
- Total minutes
- Average minutes
- Total classes
- Total support tickets
- Average support tickets
- Missing-minutes indicator
- Signup month

Before deployment, verify that every feature is genuinely available
at the time a prediction would be made.

The usage features summarize the initial three-month window, while
the target describes churn during the subsequent three-month window.
The operational prediction point must therefore occur after the
required feature-window data is available.

The dataset also contains incomplete usage coverage for some customers.
The current baseline excludes customers without all three recorded
feature-window usage months. This can introduce selection bias and
should be investigated before deployment.

---

## 9. Limitations

1. **Previously examined test cohort:** The test results are exploratory,
   not an untouched final benchmark.
2. **Limited dataset:** Performance may vary on a larger or different
   customer population.
3. **Class imbalance:** Only a minority of the evaluated customers
   churned, so accuracy alone is not sufficient.
4. **False positives:** Many flagged customers did not churn.
5. **Calibration:** Predicted probabilities are not perfectly aligned
   with observed rates across all risk groups.
6. **Selection bias:** Requiring complete usage-window records may
   exclude some customer groups disproportionately.
7. **No causal evidence:** Predicting churn does not establish that
   a retention intervention will prevent it.
8. **Operational validation:** Feature freshness, data pipelines,
   privacy, monitoring, and business costs still require review.

---

## 10. Recommendation and Next Steps

### Current recommendation

Keep Logistic Regression as the leading candidate for further
evaluation. Do not replace the existing dashboard model yet.

### Next steps

1. Audit feature availability at the intended prediction date.
2. Investigate the 112 customers excluded for incomplete usage windows
   and assess possible selection bias.
3. Assess calibration using appropriate calibration data.
4. Define business costs for false-positive contacts and missed churners.
5. Evaluate on a genuinely untouched future cohort when available.
6. Run a controlled retention pilot before claiming intervention impact.
7. Add monitoring for data quality, prediction drift, and model performance.
8. Review model documentation and deployment requirements before release.

---

## 11. Reproducibility

This report is generated from the saved outputs of the existing
experiments. It does not train a model or alter the dashboard.

Source result folders:

- `reports/models/fair_comparison/`
- `reports/models/business_evaluation/`

Generator:

- `src/create_model_decision_report.py`

---

**Final status:** Logistic Regression is the current leading candidate.
Further validation is required before production deployment.
"""

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH.write_text(report, encoding="utf-8")

print("=" * 72)
print("CHURNSHIELD AI - MODEL DECISION REPORT")
print("=" * 72)
print("\nReport generated successfully.")
print(f"\nSaved to:\n{OUTPUT_PATH}")
print("\nThe report uses existing experiment results.")
print("No model was trained, replaced, or modified.")
