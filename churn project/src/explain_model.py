
from pathlib import Path

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"
MODEL_PATH = PROJECT_DIR / "models" / "churn_model.joblib"
OUTPUT_DIR = PROJECT_DIR / "reports" / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["customer_id", "target_churn"]).copy()

X["signup_month"] = pd.to_datetime(
    X["signup_date"], errors="raise"
).dt.month

X = X.drop(columns=["signup_date"])
model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()

if hasattr(classifier, "coef_"):
    importance = classifier.coef_[0]
    explanation = pd.DataFrame({
        "feature": feature_names,
        "coefficient": importance,
        "absolute_coefficient": abs(importance),
    }).sort_values("absolute_coefficient", ascending=False)

    print("--- Logistic Regression feature coefficients ---")
    print(explanation.head(20).round(4).to_string(index=False))

    explanation.to_csv(
        OUTPUT_DIR / "feature_coefficients.csv",
        index=False,
    )

elif hasattr(classifier, "feature_importances_"):
    importance = classifier.feature_importances_
    explanation = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    }).sort_values("importance", ascending=False)

    print("--- Random Forest feature importances ---")
    print(explanation.head(20).round(4).to_string(index=False))

    explanation.to_csv(
        OUTPUT_DIR / "feature_importances.csv",
        index=False,
    )

else:
    print("This classifier does not expose built-in feature importance.")

print("\nInterpretation caution:")
print(
    "Feature importance describes model behavior, not causation. "
    "Correlated features can share or distort importance."
)
