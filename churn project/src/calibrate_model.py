
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "churn_features.csv"
OUT = ROOT / "reports" / "models"
MODELS = ROOT / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
df["signup_date"] = pd.to_datetime(df["signup_date"], errors="raise")

TARGET = "target_churn"
DROP = [
    "customer_id", TARGET, "signup_date",
    "usage_months", "no_usage_in_window",
]

X = df.drop(columns=DROP).copy()
X["signup_month"] = df["signup_date"].dt.month
y = df[TARGET].astype(int)

train = df["signup_date"] < "2025-01-01"
calibration = (
    (df["signup_date"] >= "2025-01-01")
    & (df["signup_date"] < "2025-02-01")
)
threshold_validation = (
    (df["signup_date"] >= "2025-02-01")
    & (df["signup_date"] < "2025-03-01")
)
exploratory_test = df["signup_date"] >= "2025-03-01"

splits = {
    "train": train,
    "calibration": calibration,
    "threshold_validation": threshold_validation,
    "exploratory_test": exploratory_test,
}

for name, mask in splits.items():
    print(
        f"{name}: n={int(mask.sum())}, "
        f"churners={int(y.loc[mask].sum())}, "
        f"churn_rate={y.loc[mask].mean():.1%}"
    )

for name, mask in splits.items():
    if mask.sum() == 0 or y.loc[mask].nunique() < 2:
        raise ValueError(f"{name} split is empty or lacks both classes.")

X_train, y_train = X.loc[train], y.loc[train]
X_cal, y_cal = X.loc[calibration], y.loc[calibration]
X_val, y_val = X.loc[threshold_validation], y.loc[threshold_validation]
X_test, y_test = X.loc[exploratory_test], y.loc[exploratory_test]

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()


def make_pipeline(classifier):
    preprocessing = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            num_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            cat_cols,
        ),
    ])
    return Pipeline([
        ("preprocessor", preprocessing),
        ("classifier", classifier),
    ])


base_models = {
    "Logistic Regression": make_pipeline(
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )
    ),
    "Random Forest": make_pipeline(
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    ),
}

rows = []
artifacts = {}

for name, base_model in base_models.items():
    # Fit base model only on earlier customers.
    base_model.fit(X_train, y_train)

    from sklearn.frozen import FrozenEstimator

    calibrated = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_model),
        method="sigmoid"
    )
    calibrated.fit(X_cal, y_cal)

    val_prob = calibrated.predict_proba(X_val)[:, 1]

    best = None
    for threshold in np.arange(0.10, 0.91, 0.05):
        pred = (val_prob >= threshold).astype(int)
        candidate = {
            "model": name,
            "threshold": float(round(threshold, 2)),
            "precision": precision_score(
                y_val, pred, zero_division=0
            ),
            "recall": recall_score(
                y_val, pred, zero_division=0
            ),
            "f1": f1_score(y_val, pred, zero_division=0),
        }

        if (
            best is None
            or candidate["f1"] > best["f1"]
            or (
                candidate["f1"] == best["f1"]
                and abs(candidate["threshold"] - 0.5)
                < abs(best["threshold"] - 0.5)
            )
        ):
            best = candidate

    # February selects the threshold; do not tune it on March onward.
    test_prob = calibrated.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best["threshold"]).astype(int)

    rows.append({
        **best,
        "calibration_brier": brier_score_loss(y_cal, calibrated.predict_proba(X_cal)[:, 1]),
        "threshold_validation_brier": brier_score_loss(y_val, val_prob),
        "exploratory_test_precision": precision_score(
            y_test, test_pred, zero_division=0
        ),
        "exploratory_test_recall": recall_score(
            y_test, test_pred, zero_division=0
        ),
        "exploratory_test_f1": f1_score(
            y_test, test_pred, zero_division=0
        ),
        "exploratory_test_brier": brier_score_loss(y_test, test_prob),
        "exploratory_test_roc_auc": roc_auc_score(y_test, test_prob),
        "exploratory_test_pr_auc": average_precision_score(y_test, test_prob),
    })

    artifacts[name] = {
        "model": calibrated,
        "threshold": best["threshold"],
    }

results = pd.DataFrame(rows).sort_values(
    "f1", ascending=False
)

results.to_csv(OUT / "calibration_experiment.csv", index=False)

print("\n--- Calibration experiment ---")
print(results.round(4).to_string(index=False))

# Save the best calibration experiment separately from the active model.
winner = results.iloc[0]["model"]
artifact = artifacts[winner]

joblib.dump(
    artifact["model"],
    MODELS / "churn_model_calibrated_experiment.joblib",
)

with open(OUT / "calibrated_experiment_summary.json", "w") as file:
    json.dump({
        "model": winner,
        "threshold": float(artifact["threshold"]),
        "threshold_selection": "February 2025 F1",
        "calibration_period": "January 2025",
        "threshold_validation_period": "February 2025",
        "test_period": "March 2025 onward",
        "status": "experimental_not_production",
        "test_caveat": (
            "March onward was previously inspected; results are exploratory."
        ),
    }, file, indent=2)

print("\nSaved experimental calibrated model.")
print("Existing dashboard model was not changed.")
