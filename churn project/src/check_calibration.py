
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "churn_features.csv"

df = pd.read_csv(DATA)
df["signup_date"] = pd.to_datetime(df["signup_date"])

target = "target_churn"
drop_cols = [
    "customer_id", target, "signup_date",
    "usage_months", "no_usage_in_window",
]

X = df.drop(columns=drop_cols).copy()
X["signup_month"] = df["signup_date"].dt.month
y = df[target].astype(int)

train = df["signup_date"] < "2025-01-01"
cal = (
    (df["signup_date"] >= "2025-01-01")
    & (df["signup_date"] < "2025-02-01")
)
feb = (
    (df["signup_date"] >= "2025-02-01")
    & (df["signup_date"] < "2025-03-01")
)

X_train, y_train = X.loc[train], y.loc[train]
X_cal, y_cal = X.loc[cal], y.loc[cal]
X_feb, y_feb = X.loc[feb], y.loc[feb]

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

def make_model():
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
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])

# Train the original model on the training period.
original = make_model()
original.fit(X_train, y_train)

# Calibrate a copy using January only.
calibrated = CalibratedClassifierCV(
    estimator=FrozenEstimator(make_model()),
    method="sigmoid",
)

# Fit the base model first, then wrap the fitted model for calibration.
calibration_base = make_model()
calibration_base.fit(X_train, y_train)

calibrated = CalibratedClassifierCV(
    estimator=FrozenEstimator(calibration_base),
    method="sigmoid",
)
calibrated.fit(X_cal, y_cal)

# Compare both models on the exact same February customers.
original_prob = original.predict_proba(X_feb)[:, 1]
calibrated_prob = calibrated.predict_proba(X_feb)[:, 1]

baseline_prob = np.full(len(y_feb), y_feb.mean())

print("\n--- February Model Comparison ---")
print(f"February customers: {len(y_feb)}")
print(f"Actual churn rate: {y_feb.mean():.1%}")
print()
print("Original Random Forest")
print(f"  Average predicted risk: {original_prob.mean():.1%}")
print(f"  Brier score: {brier_score_loss(y_feb, original_prob):.4f}")
print()
print("Calibrated Random Forest")
print(f"  Average predicted risk: {calibrated_prob.mean():.1%}")
print(f"  Brier score: {brier_score_loss(y_feb, calibrated_prob):.4f}")
print()
print("Simple baseline")
print(f"  Brier score: {brier_score_loss(y_feb, baseline_prob):.4f}")
print("\nLower Brier score is better.")
print("February has only 18 churners, so interpret results cautiously.")
