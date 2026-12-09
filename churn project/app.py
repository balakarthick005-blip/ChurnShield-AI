
from pathlib import Path
import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "churn_features.csv"
MODEL_PATH = PROJECT_DIR / "models" / "churn_model_candidate.joblib"
SUMMARY_PATH = PROJECT_DIR / "reports" / "models" / "training_summary_candidate.json"
METRICS_PATH = PROJECT_DIR / "reports" / "models" / "final_test_metrics_candidate.csv"
st.set_page_config(
    page_title="ChurnShield AI",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        padding: 16px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.18);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# 2. Load the saved artifacts
# --------------------------------------------------

@st.cache_data
def load_customer_data():
    data = pd.read_csv(DATA_PATH)
    data["signup_date"] = pd.to_datetime(
        data["signup_date"], errors="raise"
    )
    return data


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_summary():
    with open(SUMMARY_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_test_metrics():
    return pd.read_csv(METRICS_PATH)


required_files = [
    DATA_PATH,
    MODEL_PATH,
    SUMMARY_PATH,
    METRICS_PATH,
]

missing_files = [path for path in required_files if not path.exists()]

if missing_files:
    st.error("Some required project files are missing:")
    for path in missing_files:
        st.write(f"- `{path.relative_to(PROJECT_DIR)}`")
    st.info(
        "Run the feature-building and model-training scripts first."
    )
    st.stop()

df = load_customer_data()
model = load_model()
summary = load_summary()
metrics_df = load_test_metrics()

threshold = float(summary["decision_threshold"])


# --------------------------------------------------
# 3. Generate model predictions
# --------------------------------------------------

DROP_COLUMNS = [
    "customer_id",
    "target_churn",
    "signup_date",
    "usage_months",
    "no_usage_in_window",
]

missing_columns = set(DROP_COLUMNS) - set(df.columns)

if missing_columns:
    st.error(f"Required columns are missing: {sorted(missing_columns)}")
    st.stop()

X = df.drop(columns=DROP_COLUMNS).copy()

# Match the feature engineering used during model training.
X["signup_month"] = df["signup_date"].dt.month

try:
    probabilities = model.predict_proba(X)[:, 1]
except Exception as exc:
    st.error("The model could not score the feature table.")
    st.exception(exc)
    st.stop()

if not ((probabilities >= 0) & (probabilities <= 1)).all():
    st.error("The model produced invalid probabilities.")
    st.stop()

scored_df = df.copy()
scored_df["churn_probability"] = probabilities
scored_df["predicted_churn"] = (
    scored_df["churn_probability"] >= threshold
).astype(int)

scored_df["risk_level"] = scored_df["churn_probability"].apply(
    lambda probability: (
        "High risk" if probability >= threshold else "Lower risk"
    )
)


# --------------------------------------------------
# 4. Sidebar navigation and filters
# --------------------------------------------------

st.sidebar.title("🛡️ ChurnShield AI")
st.sidebar.caption("Customer Retention Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Risk Explorer",
        "Customer Details",
        "Model Performance",
    ],
)

st.sidebar.divider()
st.sidebar.metric("Scored customers", f"{len(scored_df):,}")
st.sidebar.metric("Risk threshold", f"{threshold:.2f}")

st.sidebar.caption(
    "Risk labels are model predictions, not confirmed future outcomes."
)


# --------------------------------------------------
# 5. Overview page
# --------------------------------------------------

if page == "Overview":
    st.title("Customer Churn Overview")
    st.write(
        "Explore predicted churn risk across customers with complete "
        "three-month usage histories."
    )

    total_customers = len(scored_df)
    high_risk_count = int(scored_df["predicted_churn"].sum())
    high_risk_pct = (
        high_risk_count / total_customers * 100
        if total_customers
        else 0
    )
    average_probability = scored_df["churn_probability"].mean()

    actual_churn_rate = (
        scored_df["target_churn"].mean() * 100
        if "target_churn" in scored_df
        else float("nan")
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Customers scored", f"{total_customers:,}")
    col2.metric("Predicted high risk", f"{high_risk_count:,}")
    col3.metric("High-risk share", f"{high_risk_pct:.1f}%")
    col4.metric(
        "Average predicted risk",
        f"{average_probability:.1%}",
    )

    st.caption(
        f"Historical target churn rate in this feature dataset: "
        f"{actual_churn_rate:.1f}%. This is not a forecast of future "
        f"churn and is not directly comparable to the predicted "
        f"high-risk share."
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Predicted risk distribution")

        risk_counts = (
            scored_df["risk_level"]
            .value_counts()
            .rename_axis("risk_level")
            .reset_index(name="customers")
        )

        fig = px.pie(
            risk_counts,
            names="risk_level",
            values="customers",
            hole=0.55,
            title="Customers by predicted risk label",
        )
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Risk probability distribution")

        fig = px.histogram(
            scored_df,
            x="churn_probability",
            nbins=25,
            title="Predicted churn probabilities",
            labels={
                "churn_probability": "Predicted churn probability",
                "count": "Customers",
            },
        )
        fig.add_vline(
            x=threshold,
            line_dash="dash",
            annotation_text=f"Threshold {threshold:.2f}",
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Predicted high-risk customers by plan type")

    plan_summary = (
        scored_df.groupby("plan_type", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            predicted_high_risk=("predicted_churn", "sum"),
            average_probability=("churn_probability", "mean"),
        )
    )
    plan_summary["high_risk_pct"] = (
        plan_summary["predicted_high_risk"]
        / plan_summary["customers"]
        * 100
    )

    fig = px.bar(
        plan_summary,
        x="plan_type",
        y="high_risk_pct",
        text="high_risk_pct",
        title="Percentage of customers flagged high risk",
        labels={
            "plan_type": "Plan type",
            "high_risk_pct": "Predicted high-risk customers (%)",
        },
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    st.plotly_chart(fig, width="stretch")


# --------------------------------------------------
# 6. Risk Explorer
# --------------------------------------------------

elif page == "Risk Explorer":
    st.title("Churn Risk Explorer")
    st.write(
        "Filter and rank customers by their predicted churn probability."
    )

    filtered = scored_df.copy()

    col1, col2, col3 = st.columns(3)

    with col1:
        selected_plans = st.multiselect(
            "Plan type",
            options=sorted(filtered["plan_type"].dropna().unique()),
            default=sorted(filtered["plan_type"].dropna().unique()),
        )

    with col2:
        selected_tiers = st.multiselect(
            "Plan tier",
            options=sorted(filtered["plan_tier"].dropna().unique()),
            default=sorted(filtered["plan_tier"].dropna().unique()),
        )

    with col3:
        selected_channels = st.multiselect(
            "Acquisition channel",
            options=sorted(
                filtered["acquisition_channel"].dropna().unique()
            ),
            default=sorted(
                filtered["acquisition_channel"].dropna().unique()
            ),
        )

    filtered = filtered[
        filtered["plan_type"].isin(selected_plans)
        & filtered["plan_tier"].isin(selected_tiers)
        & filtered["acquisition_channel"].isin(selected_channels)
    ]

    risk_filter = st.selectbox(
        "Predicted risk",
        ["All", "High risk", "Lower risk"],
    )

    if risk_filter != "All":
        filtered = filtered[filtered["risk_level"] == risk_filter]

    search_id = st.text_input("Search customer ID")
    if search_id.strip():
        filtered = filtered[
            filtered["customer_id"]
            .astype(str)
            .str.contains(search_id.strip(), case=False, regex=False)
        ]

    sort_by = st.selectbox(
        "Sort results",
        [
            "Highest probability first",
            "Lowest probability first",
            "Monthly price: high to low",
        ],
    )

    if sort_by == "Highest probability first":
        filtered = filtered.sort_values(
            "churn_probability", ascending=False
        )
    elif sort_by == "Lowest probability first":
        filtered = filtered.sort_values(
            "churn_probability", ascending=True
        )
    else:
        filtered = filtered.sort_values(
            "monthly_price", ascending=False
        )

    st.caption(f"{len(filtered):,} customers match your filters.")

    display_columns = [
        "customer_id",
        "risk_level",
        "churn_probability",
        "plan_type",
        "plan_tier",
        "monthly_price",
        "acquisition_channel",
        "total_workouts",
        "total_minutes",
        "total_support_tickets",
    ]

    display = filtered[display_columns].copy()
    display["churn_probability"] = (
        display["churn_probability"].map(lambda x: f"{x:.1%}")
    )
    display["monthly_price"] = (
        display["monthly_price"].map(lambda x: f"{x:.2f}")
    )

    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
    )

    csv_data = filtered[display_columns].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered customers as CSV",
        data=csv_data,
        file_name="churnshield_risk_explorer.csv",
        mime="text/csv",
    )


# --------------------------------------------------
# 7. Customer Details
# --------------------------------------------------

elif page == "Customer Details":
    st.title("Customer Risk Details")

    customer_ids = sorted(scored_df["customer_id"].tolist())

    selected_id = st.selectbox(
        "Select a customer ID",
        customer_ids,
    )

    customer = scored_df.loc[
        scored_df["customer_id"] == selected_id
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted churn probability",
        f"{customer['churn_probability']:.1%}",
    )
    col2.metric("Predicted risk", customer["risk_level"])
    col3.metric("Monthly price", f"{customer['monthly_price']:.2f}")

    st.progress(float(customer["churn_probability"]))

    st.subheader("Subscription information")

    left, right = st.columns(2)

    with left:
        st.write("**Customer ID:**", customer["customer_id"])
        st.write("**Signup date:**", customer["signup_date"].date())
        st.write("**Plan type:**", customer["plan_type"])
        st.write("**Plan tier:**", customer["plan_tier"])

    with right:
        st.write("**Acquisition channel:**", customer["acquisition_channel"])
        st.write("**Primary device:**", customer["primary_device"])
        st.write("**Age group:**", customer["age_group"])

    st.subheader("Usage during the feature window")

    usage_cols = st.columns(4)

    usage_cols[0].metric(
        "Workouts",
        f"{customer['total_workouts']:.0f}",
    )
    usage_cols[1].metric(
        "Active minutes",
        f"{customer['total_minutes']:.0f}",
    )
    usage_cols[2].metric(
        "Classes booked",
        f"{customer['total_classes']:.0f}",
    )
    usage_cols[3].metric(
        "Support tickets",
        f"{customer['total_support_tickets']:.0f}",
    )

    # --------------------------------------------------
    # Retention Action Center
    # --------------------------------------------------

    st.divider()
    st.subheader("Retention Action Center")

    churn_probability = float(customer["churn_probability"])
    total_workouts = float(customer["total_workouts"])
    total_minutes = float(customer["total_minutes"])
    total_support_tickets = float(customer["total_support_tickets"])
    plan_type = str(customer["plan_type"]).lower()
    plan_tier = str(customer["plan_tier"]).lower()

    recommendations = []

    # Rule 1: Prioritize customers with high predicted churn risk.
    if churn_probability >= 0.60:
        recommendations.append({
            "priority": "High",
            "action": "Prioritize a personalized retention follow-up.",
            "reason": (
                "The model assigned this customer a churn probability "
                "of at least 60%."
            ),
        })
    elif churn_probability >= 0.40:
        recommendations.append({
            "priority": "Medium",
            "action": "Consider a personalized engagement message.",
            "reason": (
                "The customer's predicted churn probability meets "
                "the dashboard's high-risk threshold."
            ),
        })

    # Rule 2: Identify low observed activity.
    if total_workouts <= 2 or total_minutes <= 60:
        recommendations.append({
            "priority": "High",
            "action": "Offer a simple plan to restart regular activity.",
            "reason": (
                "Recorded activity is low during the feature window."
            ),
        })

    # Rule 3: Identify customers with support tickets.
    if total_support_tickets >= 2:
        recommendations.append({
            "priority": "High",
            "action": "Review unresolved customer-support concerns.",
            "reason": (
                "The customer has at least two recorded support tickets."
            ),
        })
    elif total_support_tickets == 1:
        recommendations.append({
            "priority": "Medium",
            "action": "Check whether the customer's support issue was resolved.",
            "reason": "One support ticket is recorded for this customer.",
        })

    # Rule 4: Suggest a subscription review for monthly subscribers.
    if plan_type == "monthly" and churn_probability >= 0.40:
        recommendations.append({
            "priority": "Medium",
            "action": "Review whether a suitable subscription option "
                      "or retention offer is available.",
            "reason": (
                "The customer has a monthly plan and meets the "
                "dashboard's high-risk threshold."
            ),
        })

    if recommendations:
        priority_order = {"High": 0, "Medium": 1, "Low": 2}
        recommendations.sort(
            key=lambda item: priority_order[item["priority"]]
        )

        highest_priority = recommendations[0]["priority"]

        if highest_priority == "High":
            st.error("Recommended follow-up priority: High")
        elif highest_priority == "Medium":
            st.warning("Recommended follow-up priority: Medium")
        else:
            st.info("Recommended follow-up priority: Low")

        for index, recommendation in enumerate(recommendations, start=1):
            with st.expander(
                f"{index}. {recommendation['action']} "
                f"— {recommendation['priority']} priority",
                expanded=(index == 1),
            ):
                st.write("**Why this is suggested:**")
                st.write(recommendation["reason"])
                st.write("**Suggested next step:**")
                st.write(recommendation["action"])

    else:
        st.success(
            "No specific retention action was triggered by the current "
            "rules. Continue routine customer engagement."
        )

    st.caption(
        "These are rule-based suggestions, not explanations of the model's "
        "prediction or proof of why a customer might churn. "
        "The activity rules use recorded feature-window totals."
    )

    st.info(
        "This probability is a model estimate for the defined future "
        "three-calendar-month churn window. It is not a guarantee that "
        "this customer will churn or an explanation of why they might."
    )


# --------------------------------------------------
# 8. Model Performance
# --------------------------------------------------

elif page == "Model Performance":
    st.title("Model Performance")
    st.write(
        "Metrics from the saved chronological evaluation report."
    )

    if metrics_df.empty:
        st.warning("The final test metrics report is empty.")
        st.stop()

    row = metrics_df.iloc[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Precision", f"{row['precision']:.1%}")
    col2.metric("Recall", f"{row['recall']:.1%}")
    col3.metric("F1 score", f"{row['f1']:.3f}")

    col4, col5, col6 = st.columns(3)
    col4.metric("ROC-AUC", f"{row['roc_auc']:.3f}")
    col5.metric("PR-AUC", f"{row['pr_auc']:.3f}")
    col6.metric("Threshold", f"{row['threshold']:.2f}")

    st.subheader("Evaluation details")

    st.write("**Selected model:**", summary["selected_model"])
    st.write("**Threshold selection metric:**", summary["selection_metric"])
    st.write("**Evaluation split:**", summary["split_method"])
    st.write("**Test signup period starts:**", summary["test_signup_start"])
    st.write("**Test signup period ends (exclusive):**", summary["test_signup_end_exclusive"])
    st.warning(
        "Evaluation limitation: the March 2025 onward cohort was "
        "examined during earlier model experiments. Treat these "
        "metrics as exploratory rather than an untouched final "
        "benchmark. A later holdout or rolling-origin evaluation "
        "is recommended before making production claims."
    )

    st.markdown(
        """
        **How to read these metrics**

        - **Precision:** Among customers flagged high risk, the share
          that churned within the target window.
        - **Recall:** Among actual churners in the evaluated cohort,
          the share flagged by the model.
        - **F1:** The harmonic mean of precision and recall.
        - **ROC-AUC:** How well the model ranks churners above
          non-churners across probability thresholds.
        - **PR-AUC:** Precision-recall ranking performance, particularly
          useful when churn is less common than non-churn.
        """
    )

    st.caption(
        "The current model was trained only on customers with three "
        "observed usage months. Its performance may not generalize to "
        "customers with incomplete usage history or to future cohorts."
    )


# --------------------------------------------------
# 9. Footer
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("ChurnShield AI • Portfolio project")
