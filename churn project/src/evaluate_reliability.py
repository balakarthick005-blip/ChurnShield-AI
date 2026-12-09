
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import calibration_curve

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"
REPORT_DIR = PROJECT_DIR / "reports" / "models"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["signup_date"] = pd.to_datetime(df["signup_date"], errors="raise")

TARGET = "target_churn"

DROP_COLUMNS = [
    "customer_id",
    TARGET,
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

X = df.drop(columns=DROP_COLUMNS).copy()
X["signup_month"] = df["signup_date"].dt.month
y = df[TARGET].astype(int)

# Keep the same chronological training and validation cohorts.
train_mask = df["signup_date"] < "2025-01-01"
validation_mask = (
    (df["signup_date"] >= "2025-01-01")
    & (df["signup_date"] < "2025-03-01")
)

X_train, y_train = X.loc[train_mask], y.loc[train_mask]
X_val, y_val = X.loc[validation_mask], y.loc[validation_mask]

if y_train.nunique() < 2 or y_val.nunique() < 2:
    raise ValueError("Training and validation must each contain both classes.")

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()


def make_model(classifier):
    preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_features,
        ),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


models = {
    "Logistic Regression": make_model(
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )
    ),
    "Random Forest": make_model(
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    ),
}

threshold_rows = []
calibration_rows = []
summary_rows = []

for name, model in models.items():
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_val)[:, 1]

    summary_rows.append({
        "model": name,
        "validation_customers": len(y_val),
        "validation_churn_rate": y_val.mean(),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "pr_auc": average_precision_score(y_val, probabilities),
        "brier_score": brier_score_loss(y_val, probabilities),
    })

    # Threshold sensitivity: validation only.
    for threshold in [i / 100 for i in range(10, 91, 5)]:
        predictions = (probabilities >= threshold).astype(int)

        threshold_rows.append({
            "model": name,
            "threshold": threshold,
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "flagged_customers": int(predictions.sum()),
        })

    # Calibration: compare mean predicted probability with
    # observed churn rate in each validation probability bin.
    observed_rate, mean_probability = calibration_curve(
        y_val,
        probabilities,
        n_bins=5,
        strategy="quantile",
    )

    for bin_number, (mean_pred, observed) in enumerate(
        zip(mean_probability, observed_rate), start=1
    ):
        calibration_rows.append({
            "model": name,
            "bin": bin_number,
            "mean_predicted_probability": mean_pred,
            "observed_churn_rate": observed,
        })

threshold_df = pd.DataFrame(threshold_rows)
calibration_df = pd.DataFrame(calibration_rows)
summary_df = pd.DataFrame(summary_rows)

threshold_df.to_csv(
    REPORT_DIR / "threshold_sensitivity.csv", index=False
)
calibration_df.to_csv(
    REPORT_DIR / "calibration_report.csv", index=False
)
summary_df.to_csv(
    REPORT_DIR / "reliability_summary.csv", index=False
)

print("\n--- Validation reliability summary ---")
print(summary_df.round(4).to_string(index=False))

print("\n--- Threshold sensitivity ---")
print(
    threshold_df[
        threshold_df["threshold"].isin([0.30, 0.40, 0.50, 0.60, 0.70])
    ].round(4).to_string(index=False)
)

print("\n--- Calibration bins ---")
print(calibration_df.round(4).to_string(index=False))

print("\nSaved reports:")
print(REPORT_DIR / "threshold_sensitivity.csv")
print(REPORT_DIR / "calibration_report.csv")
print(REPORT_DIR / "reliability_summary.csv")

print(
    "\nNote: these are validation diagnostics. "
    "They do not replace a fresh, untouched final test."
)
