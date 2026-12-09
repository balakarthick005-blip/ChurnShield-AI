from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

model = joblib.load(MODEL_PATH)

print("\n--- Pipeline Information ---")
print("Model type:", type(model).__name__)

if hasattr(model, "named_steps"):
    print("\nPipeline steps:")
    for name, step in model.named_steps.items():
        print(f"{name}: {type(step).__name__}")

    print("\nFinal estimator:")
    print(model.steps[-1][0], type(model.steps[-1][1]).__name__)
else:
    print("The saved model is not a standard sklearn Pipeline.")
