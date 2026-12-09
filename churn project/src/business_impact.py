from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "processed" / "churn_features.csv"
REPORT_DIR = ROOT_DIR / "reports" / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTREACH_BUDGETS = [50, 100, 150, 200]
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["signup_date"] = pd.to_datetime(
    df["signup_date"],
    errors="coerce"
)

df = df.dropna(subset=["signup_date", "target_churn"]).copy()

df["target_churn"] = df["target_churn"].astype(int)

print("\nChurnShield AI — Business Impact Analysis")
print("=" * 55)
print(f"Total eligible records: {len(df)}")


# --------------------------------------------------
# 3. CREATE TRAINING AND VALIDATION COHORTS
# --------------------------------------------------

# Training: July–September 2024
train_mask = (
    (df["signup_date"] >= "2024-07-01")
    & (df["signup_date"] < "2024-10-01")
)

# Validation: October–November 2024
validation_mask = (
    (df["signup_date"] >= "2024-10-01")
    & (df["signup_date"] < "2024-12-01")
)

train_df = df.loc[train_mask].copy()
val_df = df.loc[validation_mask].copy()

if train_df.empty or val_df.empty:
    raise ValueError(
        "Training or validation cohort is empty. "
        "Check signup_date values and cohort definitions."
    )

if train_df["target_churn"].nunique() < 2:
    raise ValueError(
        "Training data must contain both churn classes."
    )

if val_df["target_churn"].nunique() < 2:
    raise ValueError(
        "Validation data must contain both churn classes."
    )

print(f"Training customers: {len(train_df)}")
print(f"Validation customers: {len(val_df)}")
print(
    "Validation churners:",
    int(val_df["target_churn"].sum())
)


# --------------------------------------------------
# 4. PREPARE FEATURES
# --------------------------------------------------

# Keep customer IDs separately for identifying customers
# in the resulting validation rankings.
customer_ids = val_df["customer_id"].reset_index(drop=True)

excluded_columns = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

X_train = train_df.drop(
    columns=excluded_columns,
    errors="ignore"
).copy()

X_val = val_df.drop(
    columns=excluded_columns,
    errors="ignore"
).copy()

y_train = train_df["target_churn"].copy()
y_val = val_df["target_churn"].copy()

# Add the signup month as a model feature.
X_train["signup_month"] = train_df["signup_date"].dt.month
X_val["signup_month"] = val_df["signup_date"].dt.month

# Keep the feature columns consistent.
X_val = X_val.reindex(columns=X_train.columns)

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)


# --------------------------------------------------
# 5. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        (
            "categorical",
            categorical_transformer,
            categorical_features
        ),
    ]
)


# --------------------------------------------------
# 6. DEFINE FOUR EXPERIMENTS
# --------------------------------------------------

experiments = {
    "Random Forest - All Features": {
        "model": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "drop_plan_type": False,
    },

    "Random Forest - Without plan_type": {
        "model": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "drop_plan_type": True,
    },

    "Logistic Regression - All Features": {
        "model": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "drop_plan_type": False,
    },

    "Logistic Regression - Without plan_type": {
        "model": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "drop_plan_type": True,
    },
}


# --------------------------------------------------
# 7. RANK CUSTOMERS BY PREDICTED CHURN RISK
# --------------------------------------------------

impact_results = []
ranking_results = []

total_validation_churners = int(y_val.sum())
baseline_churn_rate = float(y_val.mean())

for experiment_name, config in experiments.items():

    print(f"\nRunning: {experiment_name}")

    X_train_exp = X_train.copy()
    X_val_exp = X_val.copy()

    if config["drop_plan_type"]:
        X_train_exp = X_train_exp.drop(
            columns=["plan_type"],
            errors="ignore"
        )

        X_val_exp = X_val_exp.drop(
            columns=["plan_type"],
            errors="ignore"
        )

    # Create a fresh preprocessor for each experiment.
    numeric_exp = X_train_exp.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_exp = X_train_exp.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore")
            ),
        ]
    )

    experiment_preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_exp),
            (
                "categorical",
                categorical_pipeline,
                categorical_exp
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", experiment_preprocessor),
            ("model", config["model"]),
        ]
    )

    # Fit on training data only.
    pipeline.fit(X_train_exp, y_train)

    # Predict churn probabilities for validation customers.
    probabilities = pipeline.predict_proba(X_val_exp)[:, 1]

    # Rank from highest to lowest predicted risk.
    ranking = pd.DataFrame({
        "customer_id": customer_ids.to_numpy(),
        "actual_churn": y_val.reset_index(drop=True).to_numpy(),
        "predicted_churn_probability": probabilities,
    })

    ranking = ranking.sort_values(
        "predicted_churn_probability",
        ascending=False
    ).reset_index(drop=True)

    ranking["risk_rank"] = np.arange(1, len(ranking) + 1)

    ranking["experiment"] = experiment_name

    ranking_results.append(ranking)

    # Overall ranking quality, independent of a fixed threshold.
    pr_auc = average_precision_score(y_val, probabilities)

    for budget in OUTREACH_BUDGETS:

        if budget > len(ranking):
            continue

        selected = ranking.head(budget)

        churners_found = int(selected["actual_churn"].sum())

        precision_at_k = churners_found / budget

        recall_at_k = (
            churners_found / total_validation_churners
            if total_validation_churners > 0
            else 0.0
        )

        lift_at_k = (
            precision_at_k / baseline_churn_rate
            if baseline_churn_rate > 0
            else 0.0
        )

        expected_random_churners = (
            budget * baseline_churn_rate
        )

        impact_results.append({
            "experiment": experiment_name,
            "outreach_budget": budget,
            "actual_churners_found": churners_found,
            "precision_at_k": round(precision_at_k, 4),
            "recall_at_k": round(recall_at_k, 4),
            "lift_at_k": round(lift_at_k, 4),
            "expected_churners_random_selection": round(
                expected_random_churners, 2
            ),
            "validation_churn_rate": round(
                baseline_churn_rate, 4
            ),
            "validation_pr_auc": round(pr_auc, 4),
        })


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

impact_df = pd.DataFrame(impact_results)

impact_path = REPORT_DIR / "business_impact_validation.csv"

impact_df.to_csv(impact_path, index=False)

all_rankings = pd.concat(
    ranking_results,
    ignore_index=True
)

ranking_path = (
    REPORT_DIR / "customer_risk_rankings_validation.csv"
)

all_rankings.to_csv(ranking_path, index=False)

# Summary: best experiment at each outreach budget.
summary_df = (
    impact_df.sort_values(
        ["outreach_budget", "actual_churners_found",
         "precision_at_k"],
        ascending=[True, False, False]
    )
    .groupby("outreach_budget", as_index=False)
    .first()
)

summary_path = (
    REPORT_DIR / "business_impact_summary_validation.csv"
)

summary_df.to_csv(summary_path, index=False)

# Save run metadata for reproducibility.
metadata = {
    "training_rows": int(len(train_df)),
    "validation_rows": int(len(val_df)),
    "validation_churners": total_validation_churners,
    "validation_churn_rate": round(baseline_churn_rate, 4),
    "outreach_budgets": OUTREACH_BUDGETS,
    "data_path": str(DATA_PATH),
    "ranking_dataset": "validation",
    "test_dataset_used": False,
}

metadata_path = REPORT_DIR / "business_impact_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)


# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 75)
print("BUSINESS IMPACT RESULTS — VALIDATION DATA")
print("=" * 75)

display_columns = [
    "experiment",
    "outreach_budget",
    "actual_churners_found",
    "precision_at_k",
    "recall_at_k",
    "lift_at_k",
]

print(
    impact_df[display_columns]
    .sort_values(["outreach_budget", "actual_churners_found"],
                 ascending=[True, False])
    .to_string(index=False)
)

print("\nBest experiment for each outreach budget:")
print(
    summary_df[
        [
            "outreach_budget",
            "experiment",
            "actual_churners_found",
            "precision_at_k",
            "recall_at_k",
            "lift_at_k",
        ]
    ].to_string(index=False)
)

print("\nFiles saved:")
print(impact_path)
print(ranking_path)
print(summary_path)
print(metadata_path)

print("\nBusiness impact analysis completed successfully.")