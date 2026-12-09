from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "reports" / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CONFIGS = {
    "random_forest": PROJECT_DIR / "models" / "churn_model_candidate.joblib",
    "logistic_regression": PROJECT_DIR / "models" / "churn_model_logistic_candidate.joblib",
}


def main():
    for model_name, model_path in MODEL_CONFIGS.items():
        if not model_path.exists():
            print(f"Skipping missing model: {model_path}")
            continue

        model = joblib.load(model_path)

        if not hasattr(model, "named_steps"):
            print(f"Skipping unsupported pipeline: {model_name}")
            continue

        classifier = model.named_steps.get("classifier")
        preprocessor = model.named_steps.get("preprocessor")

        if classifier is None or preprocessor is None:
            print(f"Skipping incomplete pipeline: {model_name}")
            continue

        feature_names = preprocessor.get_feature_names_out()

        if hasattr(classifier, "feature_importances_"):
            values = classifier.feature_importances_
            report = pd.DataFrame({
                "feature": feature_names,
                "importance": values,
            })
            report = report.sort_values("importance", ascending=False)

        elif hasattr(classifier, "coef_"):
            values = np.asarray(classifier.coef_)[0]
            report = pd.DataFrame({
                "feature": feature_names,
                "coefficient": values,
                "importance": np.abs(values),
            })
            report = report.sort_values("importance", ascending=False)

        else:
            print(f"No built-in importance available for {model_name}")
            continue

        output_path = OUTPUT_DIR / f"feature_importances_{model_name}.csv"
        report.to_csv(output_path, index=False)

        print(f"\n{model_name}:")
        print(report.head(10).round(4).to_string(index=False))
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
