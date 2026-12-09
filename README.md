# ChurnShield AI

An interactive customer churn prediction dashboard built with Python and Streamlit. ChurnShield AI helps explore customer churn risk, inspect customer-level information, compare predictive models, and understand potential business impact.

## Features

The dashboard contains six pages:

1. **Overview** — View a summary of customer churn and risk.
2. **Risk Explorer** — Explore customers by predicted churn risk.
3. **Customer Details** — Inspect individual customer information and retention suggestions.
4. **Model Performance** — Review predictive model evaluation metrics.
5. **Business Impact** — Explore potential retention campaign outcomes.
6. **Model Explainability** — Understand factors contributing to churn predictions.

## Models

The dashboard supports two model options:

- **Existing dashboard model:** Random Forest candidate model.
- **Logistic Regression candidate:** An alternative model for comparison.

The models use different prediction thresholds. Evaluation results are exploratory and should not be interpreted as proof of production readiness.

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Plotly
- SHAP

## Project Structure

```text
ChurnShield-AI/
├── data/
│   └── processed/
├── models/
├── notebooks/
├── reports/
├── src/
├── tests/
├── app.py
├── app_candidate.py
├── app_candidate_premium.py
├── check_thresholds.py
├── compare_models.py
├── generate_model_importance.py
├── test_models.py
├── requirements.txt
└── README.md
```

Additional backup files are retained in the project directory.

## Setup

### 1. Open the project directory

Open a terminal in the project directory.

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Run the dashboard

To launch the premium candidate dashboard:

```powershell
python -m streamlit run app_candidate_premium.py --server.port 8502
```

Open the local address displayed in the terminal.

## Model Evaluation and Limitations

The project includes exploratory temporal model evaluation and a feature-availability audit.

The evaluation compares Logistic Regression and Random Forest using metrics such as ROC-AUC, PR-AUC, precision, recall, F1-score, and Brier score.

Important limitations:

- Historical availability of all input features has not been fully established from source-system timestamps.
- Customers with incomplete usage windows were excluded from the analyzed cohort; this may introduce selection bias.
- Neither model is perfectly calibrated across all evaluated risk groups.
- Evaluation results do not establish production readiness.
- Further validation on an untouched future cohort and a controlled retention pilot are recommended before operational use.

## Project Status

The dashboard pages have been checked during development. Both candidate models have passed a basic prediction smoke test on five sample rows. Model evaluation and data-quality findings are documented in the project's reports.

This project is intended for exploratory churn-risk analysis and decision support. Predictions should be validated before being used for real customer-retention decisions.
