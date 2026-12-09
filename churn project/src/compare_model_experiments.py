from pathlib import Path
import json

import pandas as pd


# ============================================================
# CHURNSHIELD AI - MODEL EXPERIMENT COMPARISON
#
# Read-only comparison.
# Does not train models or modify existing model files.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

ORIGINAL_SUMMARY_PATH = (
    PROJECT_DIR / "reports" / "models" / "training_summary.json"
)

TEMPORAL_SUMMARY_PATH = (
    PROJECT_DIR
    / "reports"
    / "models"
    / "temporal_experiment"
    / "temporal_experiment_summary.json"
)

OUTPUT_DIR = (
    PROJECT_DIR / "reports" / "models" / "temporal_experiment"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required summary not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_metric(metrics, key):
    value = metrics.get(key)

    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


print("=" * 70)
print("CHURNSHIELD AI - MODEL EXPERIMENT COMPARISON")
print("=" * 70)

original = load_json(ORIGINAL_SUMMARY_PATH)
temporal = load_json(TEMPORAL_SUMMARY_PATH)

# ------------------------------------------------------------
# 1. EXTRACT ORIGINAL MODEL RESULTS
# ------------------------------------------------------------

# The original summary may store metrics in different structures,
# depending on the version of the training script.
# Inspect the structure rather than silently assuming one format.

original_model_name = (
    original.get("best_model")
    or original.get("selected_model")
    or original.get("model")
    or "Not recorded"
)

original_threshold = original.get("decision_threshold")

original_metrics = (
    original.get("test_metrics")
    or original.get("final_test_metrics")
    or original.get("metrics")
    or {}
)

# Some summaries store test metrics in a nested object.
if not isinstance(original_metrics, dict):
    original_metrics = {}

temporal_metrics = temporal.get("test_metrics", {})

if not isinstance(temporal_metrics, dict):
    temporal_metrics = {}

temporal_model_name = temporal.get("selected_model", "Not recorded")
temporal_threshold = temporal.get("selected_threshold")


# ------------------------------------------------------------
# 2. DISPLAY SUMMARY STRUCTURE
# ------------------------------------------------------------

print("\n--- EXPERIMENT INFORMATION ---")

print("\nExisting dashboard model")
print(f"Model: {original_model_name}")
print(f"Threshold: {original_threshold}")

print("\nNew temporal experiment")
print(f"Model: {temporal_model_name}")
print(f"Threshold: {temporal_threshold}")
print(f"Status: {temporal.get('status', 'Not recorded')}")


# ------------------------------------------------------------
# 3. BUILD METRIC COMPARISON
# ------------------------------------------------------------

metrics_to_compare = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "brier_score",
]

rows = []

for metric in metrics_to_compare:
    original_value = get_metric(original_metrics, metric)
    temporal_value = get_metric(temporal_metrics, metric)

    if original_value is None or temporal_value is None:
        difference = None
    else:
        difference = temporal_value - original_value

    rows.append({
        "metric": metric,
        "existing_dashboard_model": original_value,
        "temporal_experiment": temporal_value,
        "difference_temporal_minus_existing": difference,
    })

comparison = pd.DataFrame(rows)

print("\n--- METRIC COMPARISON ---")
print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "model_experiment_comparison.csv",
    index=False,
)


# ------------------------------------------------------------
# 4. COMPARE EVALUATION DESIGNS
# ------------------------------------------------------------

print("\n--- EVALUATION DESIGN ---")

print("\nExisting model:")
print(
    "  Reported test metrics come from the original training "
    "workflow. Check its summary and training script for the "
    "exact split boundaries."
)
print(
    "  Test cohorts were examined previously; results are exploratory."
)

print("\nTemporal experiment:")
print(
    f"  Training outcome end before: "
    f"{temporal.get('training_outcome_end_before', 'Not recorded')}"
)
print(
    f"  Validation outcome end: "
    f"{temporal.get('validation_outcome_end_from', 'Not recorded')} "
    f"to before "
    f"{temporal.get('validation_outcome_end_before', 'Not recorded')}"
)
print(
    f"  Test outcome end: "
    f"{temporal.get('test_outcome_end_from', 'Not recorded')} "
    f"to before "
    f"{temporal.get('test_outcome_end_before', 'Not recorded')}"
)

print("\n--- INTERPRETATION RULES ---")
print(
    "1. Metric differences are descriptive, not proof that one "
    "model is superior."
)
print(
    "2. If test populations or split designs differ, the metrics "
    "are not a fair head-to-head comparison."
)
print(
    "3. Lower Brier score is better for probability accuracy."
)
print(
    "4. Higher ROC-AUC and PR-AUC indicate better ranking performance."
)
print(
    "5. Do not replace the dashboard model based on these numbers alone."
)

print("\n--- OUTPUT ---")
print(OUTPUT_DIR / "model_experiment_comparison.csv")
print("\nComparison completed. No models or datasets were modified.")
