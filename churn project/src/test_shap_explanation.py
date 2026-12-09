from pathlib import Path

import joblib
import pandas as pd
import shap

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"

MODEL_PATHS = {
    "Random Forest (existing dashboard model)": (
        PROJECT_DIR / "models" / "churn_model.joblib"
    ),
    "Logistic Regression (candidate)": (
        PROJECT_DIR / "models" / "churn_model_logistic_candidate.joblib"
    ),
}

DROP_COLUMNS = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

def main():
    print("=" * 65)
    print("CHURNSHIELD AI - SHAP COMPATIBILITY TEST")
    print("=" * 65)
    print(f"SHAP version: {shap.__version__}")

    df = pd.read_csv(DATA_PATH)

    X = df.drop(
        columns=DROP_COLUMNS,
        errors="ignore",
    ).copy()

    # Use the existing engineered feature if it is available.
    if "signup_month" not in X.columns:
        if "signup_date" in df.columns:
            X["signup_month"] = pd.to_datetime(
                df["signup_date"]
            ).dt.month
        else:
            raise ValueError(
                "Neither signup_month nor signup_date exists "
                "in the feature dataset."
            )

    X = X.drop(columns=["signup_date"], errors="ignore")
    sample = X.head(5)

    for model_name, model_path in MODEL_PATHS.items():
        print(f"\nTesting: {model_name}")

        if not model_path.exists():
            print(f"SKIP: Model file not found: {model_path}")
            continue

        pipeline = joblib.load(model_path)

        try:
            probabilities = pipeline.predict_proba(sample)[:, 1]
            print("Prediction test: PASSED")
            print("Sample probabilities:", probabilities.round(4))

            preprocessor = pipeline.named_steps["preprocessor"]
            classifier = pipeline.named_steps["classifier"]

            transformed = preprocessor.transform(sample)

            feature_names = preprocessor.get_feature_names_out()

            print("Transformed feature count:", transformed.shape[1])
            print("Feature-name count:", len(feature_names))

            if classifier.__class__.__name__ == "LogisticRegression":
                explainer = shap.LinearExplainer(
                    classifier,
                    transformed,
                )
                shap_values = explainer(transformed)
                print("Explainer: LinearExplainer")

            elif classifier.__class__.__name__ == "RandomForestClassifier":
                explainer = shap.TreeExplainer(classifier)
                shap_values = explainer(transformed)
                print("Explainer: TreeExplainer")

            else:
                explainer = shap.Explainer(
                    classifier,
                    transformed,
                    feature_names=feature_names,
                )
                shap_values = explainer(transformed)
                print("Explainer: Generic SHAP explainer")

            print("SHAP values shape:", shap_values.values.shape)
            print("SHAP test: PASSED")

        except Exception as exc:
            print("SHAP test: FAILED")
            print(f"Error: {type(exc).__name__}: {exc}")

    print("\nCompatibility test finished.")
    print("No models or datasets were modified.")


if __name__ == "__main__":
    main()
