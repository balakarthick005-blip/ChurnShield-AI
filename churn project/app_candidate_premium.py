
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

SUMMARY_PATH = (
    PROJECT_DIR / "reports" / "models" / "training_summary_candidate.json"
)

METRICS_PATH = (
    PROJECT_DIR / "reports" / "models" / "final_test_metrics_candidate.csv"
)
st.set_page_config(
    page_title="ChurnShield AI",
    page_icon="🛡️",
    layout="wide",
)

# Premium AI SaaS visual system — visual-only; does not alter model logic.
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#38BDF8", "#818CF8", "#2DD4BF", "#A78BFA", "#FB923C"]

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #080F1E; color: #E5EDF9; }
    [data-testid="stAppViewContainer"] { background: radial-gradient(ellipse at 82% 0%, rgba(59,130,246,.13), transparent 38%), #080F1E; }
    [data-testid="stHeader"] { background: rgba(8,15,30,.78); }
    .block-container { max-width: 1520px; padding-top: 2rem; padding-bottom: 3rem; }
    h1 { color: #F8FAFC !important; font-weight: 800 !important; letter-spacing: -.8px; }
    h2, h3 { color: #E7F0FF !important; font-weight: 700 !important; }
    p, label, li { color: #C2D0E4; }
    [data-testid="stCaptionContainer"] { color: #91A4C0; }
    [data-testid="stSidebar"] { background: #0B1528; border-right: 1px solid #1D2B45; }
    [data-testid="stMetric"] { background: linear-gradient(145deg, rgba(21,38,65,.96), rgba(12,23,42,.96)); border: 1px solid #263C5D; border-radius: 17px; padding: 18px 20px; box-shadow: 0 10px 28px rgba(0,0,0,.16); transition: transform .18s ease, border-color .18s ease; }
    [data-testid="stMetric"]:hover { transform: translateY(-2px); border-color: #3B82F6; }
    [data-testid="stMetricLabel"] { color: #9EB2CF !important; font-weight: 600 !important; }
    [data-testid="stMetricValue"] { color: #F8FAFC !important; font-weight: 800 !important; }
    .stButton > button, .stDownloadButton > button { border-radius: 10px; border: 1px solid #3B82F6; background: linear-gradient(120deg,#2563EB,#4F46E5); color: white !important; font-weight: 650; }
    .stButton > button:hover, .stDownloadButton > button:hover { border-color: #67E8F9; box-shadow: 0 5px 18px rgba(56,189,248,.2); }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div { background: #101C30; border-color: #2B3E5B; border-radius: 10px; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid #263B59; border-radius: 12px; overflow: hidden; }
    [data-testid="stExpander"] { background: rgba(15,27,47,.7); border: 1px solid #263B59; border-radius: 12px; }
    [data-testid="stAlert"] { border-radius: 12px; }
    hr { border-color: #20314C !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(12,23,42,0.50)",
    font=dict(family="Inter, Arial, sans-serif", size=12, color="#C5D4E8"),
    title_font=dict(size=17, color="#F3F7FF"),
    margin=dict(l=24, r=24, t=66, b=34),
    hoverlabel=dict(bgcolor="#111E33", bordercolor="#3B82F6", font=dict(color="#F8FAFC", size=12)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#C5D4E8")),
)

def style_chart(fig, height=390):
    fig.update_layout(**PLOTLY_LAYOUT, height=height)
    fig.update_xaxes(showline=False, zeroline=False, gridcolor="rgba(148,163,184,.12)", tickfont=dict(color="#AFC1D9"), title_font=dict(color="#AFC1D9"))
    fig.update_yaxes(showline=False, zeroline=False, gridcolor="rgba(148,163,184,.12)", tickfont=dict(color="#AFC1D9"), title_font=dict(color="#AFC1D9"))
    return fig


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
def load_model(model_path):
    return joblib.load(model_path)


@st.cache_data
def load_summary(summary_path):
    with open(summary_path, "r", encoding="utf-8") as file:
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

# Select a model without changing either saved artifact.
MODEL_OPTIONS = ["Existing dashboard model", "Logistic Regression candidate"]
selected_model_label = st.sidebar.selectbox(
    "Model selection",
    MODEL_OPTIONS,
    index=0,
    help="The existing model remains the default. The Logistic Regression model is exploratory, not production-approved.",
)

CANDIDATE_MODEL_PATH = PROJECT_DIR / "models" / "churn_model_logistic_candidate.joblib"
CANDIDATE_METADATA_PATH = PROJECT_DIR / "models" / "churn_model_logistic_candidate.json"

if selected_model_label == "Logistic Regression candidate":
    candidate_missing = [p for p in [CANDIDATE_MODEL_PATH, CANDIDATE_METADATA_PATH] if not p.exists()]
    if candidate_missing:
        st.error("Candidate model files are missing:")
        for path in candidate_missing:
            st.write(f"- `{path.relative_to(PROJECT_DIR)}`")
        st.stop()

    active_model_path = CANDIDATE_MODEL_PATH
    active_summary_path = CANDIDATE_METADATA_PATH
    summary = load_summary(active_summary_path)
    is_candidate = True
    st.sidebar.warning("Exploratory candidate — not production-ready")
else:
    active_model_path = MODEL_PATH
    active_summary_path = SUMMARY_PATH
    summary = load_summary(active_summary_path)
    is_candidate = False

model = load_model(active_model_path)
metrics_df = load_test_metrics()
threshold = float(summary["threshold"] if is_candidate else summary["decision_threshold"])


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
        "Business Impact",
        "Model Explainability",
    ],
)

st.sidebar.divider()
st.sidebar.metric("Scored customers", f"{len(scored_df):,}")
st.sidebar.metric("Risk threshold", f"{threshold:.2f}")
st.sidebar.caption(f"Active model: {summary.get('model', summary.get('selected_model', selected_model_label))}")
if is_candidate:
    st.sidebar.info("Candidate mode: results are exploratory.")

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
        risk_total = int(risk_counts["customers"].sum())
        fig.update_traces(
            hole=0.70,
            sort=False,
            marker=dict(colors=["#38BDF8", "#FB923C", "#818CF8"], line=dict(color="#0B1528", width=4)),
            textinfo="percent",
            textposition="inside",
            textfont=dict(size=13, color="#FFFFFF"),
            hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
        fig.update_layout(annotations=[dict(text=f"<b>{risk_total:,}</b><br><span style='font-size:11px'>CUSTOMERS</span>", x=.5, y=.5, showarrow=False, font=dict(size=22, color="#F8FAFC"))], showlegend=True, legend=dict(orientation="h", y=-.08, x=.5, xanchor="center"))
        style_chart(fig, 390)
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True})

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
        fig.update_traces(marker=dict(color="#38BDF8", line=dict(color="#0B1528", width=1)), opacity=.92, hovertemplate="Risk probability: %{x:.1%}<br>Customers: %{y:,}<extra></extra>")
        fig.add_vline(x=threshold, line_dash="dash", line_color="#FB923C", line_width=2, annotation_text=f"Decision threshold · {threshold:.0%}", annotation_position="top", annotation_font_color="#FDBA74")
        fig.update_xaxes(tickformat=".0%", title="Predicted churn probability", showgrid=False)
        fig.update_yaxes(title="Customers", gridcolor="rgba(148,163,184,.13)")
        style_chart(fig, 390)
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True})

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
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", textfont=dict(color="#EAF2FF", size=13), cliponaxis=False, marker_line_width=0, hovertemplate="Plan: %{x}<br>High-risk share: %{y:.1f}%<extra></extra>")
    fig.update_yaxes(title="Customers flagged high risk (%)", ticksuffix="%", range=[0, max(5, float(plan_summary["high_risk_pct"].max()) * 1.2)])
    style_chart(fig, 420)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True})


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
    st.subheader("🎯 Retention Action Center")

    churn_probability = float(customer["churn_probability"])
    risk_level = str(customer["risk_level"])

    # Generate suggested actions from available customer data.
    recommendations = []

    if churn_probability >= 0.60:
        recommendations.append(
            (
                "High priority",
                "Prioritize personalized retention outreach.",
                "The model estimates a relatively high churn probability.",
            )
        )
    elif churn_probability >= threshold:
        recommendations.append(
            (
                "Medium priority",
                "Review the customer's recent engagement and offer support "
                "where appropriate.",
                "The predicted churn probability meets the configured "
                "risk threshold.",
            )
        )
    else:
        recommendations.append(
            (
                "Routine monitoring",
                "Continue monitoring engagement and provide relevant "
                "customer support.",
                "The predicted churn probability is below the configured "
                "risk threshold.",
            )
        )

    # Usage-based recommendations are indicators to investigate,
    # not proof of the cause of churn.
    total_classes = float(customer["total_classes"])
    total_workouts = float(customer["total_workouts"])
    total_minutes = float(customer["total_minutes"])
    total_support_tickets = float(customer["total_support_tickets"])

    if total_classes == 0:
        recommendations.append(
            (
                "Engagement opportunity",
                "Consider sending information about available classes "
                "and how to book them.",
                "No class bookings were recorded in the feature window.",
            )
        )

    if total_workouts == 0 and total_minutes == 0:
        recommendations.append(
            (
                "Re-engagement opportunity",
                "Consider a friendly check-in and offer help getting started.",
                "No workouts or active minutes were recorded in the "
                "feature window.",
            )
        )

    if total_support_tickets > 0:
        recommendations.append(
            (
                "Support follow-up",
                "Review recent support requests and check whether "
                "the customer's issue was resolved.",
                "One or more support tickets were recorded in the "
                "feature window.",
            )
        )

    st.caption(
        f"Predicted risk: {risk_level} · "
        f"Churn probability: {churn_probability:.1%} · "
        f"Decision threshold: {threshold:.2f}"
    )

    for index, (priority, action, reason) in enumerate(recommendations, 1):
        with st.container(border=True):
            st.markdown(f"**{index}. {priority}**")
            st.write(action)
            st.caption(f"Signal: {reason}")

    st.warning(
        "These are rule-based suggestions, not AI-generated causal "
        "explanations. Validate the customer's circumstances before "
        "taking action. A predicted risk does not guarantee churn."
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
    st.write("Metrics from the saved chronological evaluation report.")

    if is_candidate:
        st.warning(
            "Exploratory candidate metrics only. These cohorts were examined "
            "during earlier model development; results are not an untouched benchmark."
        )

        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Test ROC-AUC",
            f"{summary['test_roc_auc']:.3f}",
        )
        col2.metric(
            "Test PR-AUC",
            f"{summary['test_pr_auc']:.3f}",
        )
        col3.metric(
            "Test Brier score",
            f"{summary['test_brier_score']:.4f}",
        )

        col4, col5, col6 = st.columns(3)
        col4.metric(
            "Decision threshold",
            f"{summary['threshold']:.2f}",
        )
        col5.metric(
            "Validation F1",
            f"{summary['validation_f1_at_threshold']:.3f}",
        )
        col6.metric(
            "Test customers",
            f"{summary['test_customers']:,}",
        )

        st.subheader("Evaluation details")
        st.write("**Model:**", summary.get("model", "Not available"))
        st.write("**Status:**", summary.get("status", "Not available"))
        st.write("**Training customers:**", f"{summary['training_customers']:,}")
        st.write("**Validation customers:**", f"{summary['validation_customers']:,}")
        st.write("**Test customers:**", f"{summary['test_customers']:,}")
        st.write(
            "**Validation ROC-AUC:**",
            f"{summary['validation_roc_auc']:.3f}",
        )
        st.write(
            "**Validation PR-AUC:**",
            f"{summary['validation_pr_auc']:.3f}",
        )
        st.write(
            "**Validation Brier score:**",
            f"{summary['validation_brier_score']:.4f}",
        )

        st.warning(summary.get("caveat", "Candidate results are exploratory."))

    else:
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
        st.write("**Selected model:**", summary.get("selected_model", "Not available"))
        st.write("**Threshold selection metric:**", summary.get("selection_metric", "Not available"))
        st.write("**Evaluation split:**", summary.get("split_method", "Not available"))
        st.write("**Test period starts:**", summary.get("test_signup_start", summary.get("test_start", "Not available")))
        st.write("**Test period ends (exclusive):**", summary.get("test_signup_end_exclusive", summary.get("test_end", "Not available")))

        st.warning(
            "The March 2025 onward cohort was examined during earlier model experiments. "
            "Treat these results as exploratory rather than an untouched final benchmark."
        )

    st.markdown(
        """
        **How to read these metrics**

        - **Accuracy:** The proportion of predictions that were correct.
        - **Precision:** Among customers flagged high risk, the share that churned.
        - **Recall:** Among actual churners in the evaluated cohort, the share flagged by the model.
        - **F1 score:** A combined measure of precision and recall.
        - **ROC-AUC:** How well the model ranks churners above non-churners across thresholds.
        - **PR-AUC:** Precision-recall ranking performance, particularly useful when churn is uncommon.
        """
    )

    st.caption(
        "The model was trained on customers with three observed usage months. "
        "Performance may not generalize to customers with incomplete usage history or future cohorts."
    )

# --------------------------------------------------
# Business Impact page
# --------------------------------------------------

elif page == "Business Impact":
    st.title("Business Impact Analysis")

    st.write(
        "Explore how churn-risk rankings could help a retention team "
        "prioritize customers within a limited outreach capacity."
    )

    st.warning(
        "Retrospective analysis only. These results describe a previously "
        "examined test cohort and do not prove that outreach prevents churn "
        "or generates revenue savings."
    )

    REPORT_DIR = (
        PROJECT_DIR / "reports" / "models" / "business_evaluation"
    )

    TOP_RISK_PATH = REPORT_DIR / "top_risk_analysis.csv"
    CAPACITY_PATH = REPORT_DIR / "retention_capacity_analysis.csv"

    required_reports = [TOP_RISK_PATH, CAPACITY_PATH]
    missing_reports = [
        path.name for path in required_reports if not path.exists()
    ]

    if missing_reports:
        st.error(
            "Missing business evaluation reports: "
            + ", ".join(missing_reports)
        )
        st.stop()

    top_risk = pd.read_csv(TOP_RISK_PATH)
    capacity = pd.read_csv(CAPACITY_PATH)

    # Normalize column names for consistent display.
    top_risk.columns = top_risk.columns.str.strip()
    capacity.columns = capacity.columns.str.strip()

    # Historical cohort summary from the saved evaluation.
    test_customers = 921
    actual_churners = 142
    observed_churn_rate = actual_churners / test_customers

    col1, col2, col3 = st.columns(3)

    col1.metric("Historical test customers", f"{test_customers:,}")
    col2.metric("Actual churners", f"{actual_churners:,}")
    col3.metric("Observed churn rate", f"{observed_churn_rate:.2%}")

    st.caption(
        "These figures describe the historical evaluation cohort, "
        "not the current dashboard population."
    )

    st.divider()
    st.subheader("Top-risk customer prioritization")

    
    model_options = sorted(
        set(top_risk["model"].dropna().unique())
        & set(capacity["model"].dropna().unique())
    )

    if not model_options:
        st.error(
            "No common models were found in the business evaluation reports."
        )
        st.stop()

    default_model = (
        "Random Forest"
        if "Random Forest" in model_options
        else model_options[0]
    )

    selected_business_model = st.selectbox(
        "Model for business analysis",
        model_options,
        index=model_options.index(default_model),
        key="business_impact_model",
    )

    if "model" in top_risk.columns:
        model_options = sorted(top_risk["model"].dropna().unique())

        
        selected_top_risk = top_risk[
            top_risk["model"] == selected_business_model
        ].copy()

        st.write(
            f"Historical ranking results for **{selected_business_model}**."
        )

        st.dataframe(selected_top_risk, hide_index=True, width="stretch")

        # Identify available columns so the chart adapts to the CSV schema.
        selection_col = next(
            (
                col for col in ["selection", "risk_group"]
                if col in selected_top_risk.columns
            ),
            None,
        )

        customers_col = next(
            (
                col for col in [
                    "selected_customers",
                    "customers_selected",
                    "customers_contacted",
                ]
                if col in selected_top_risk.columns
            ),
            None,
        )

        churners_col = next(
            (
                col for col in [
                    "actual_churners_selected",
                    "actual_churners_in_selected_group",
                    "actual_churners",
                ]
                if col in selected_top_risk.columns
            ),
            None,
        )

        if selection_col and churners_col:
            chart_data = selected_top_risk.copy()
            chart_data[churners_col] = pd.to_numeric(
                chart_data[churners_col], errors="coerce"
            )

            impact_fig = px.bar(chart_data, x=selection_col, y=churners_col, text=churners_col,
                                title="Churners found within each priority group",
                                color=selection_col, color_discrete_sequence=["#38BDF8", "#818CF8", "#2DD4BF", "#A78BFA"])
            impact_fig.update_traces(textposition="outside", textfont=dict(color="#EAF2FF"), marker_line_width=0,
                                     hovertemplate="Priority group: %{x}<br>Historical churners: %{y}<extra></extra>")
            style_chart(impact_fig, 370)
            st.plotly_chart(impact_fig, width="stretch", config={"displaylogo": False})

        if customers_col and churners_col:
            selected_top_risk["historical_precision_pct"] = (
                pd.to_numeric(
                    selected_top_risk[churners_col], errors="coerce"
                )
                / pd.to_numeric(
                    selected_top_risk[customers_col], errors="coerce"
                )
                * 100
            )

            st.caption(
                "Historical precision is the share of selected customers "
                "who churned in the evaluation cohort."
            )

    st.divider()
    st.subheader("Retention-team capacity")

    
    if "model" in capacity.columns:
        selected_capacity = capacity[
            capacity["model"] == selected_business_model
        ].copy()

        st.write(
            f"Historical results for **{selected_business_model}**."
        )

        st.dataframe(selected_capacity, hide_index=True, width="stretch")

        if {
            "contact_capacity",
            "actual_churners_in_selected_group",
        }.issubset(selected_capacity.columns):
            selected_capacity["contact_capacity"] = pd.to_numeric(
                selected_capacity["contact_capacity"], errors="coerce"
            )
            selected_capacity[
                "actual_churners_in_selected_group"
            ] = pd.to_numeric(
                selected_capacity[
                    "actual_churners_in_selected_group"
                ],
                errors="coerce",
            )

            chart_data = selected_capacity.dropna(
                subset=[
                    "contact_capacity",
                    "actual_churners_in_selected_group",
                ]
            ).sort_values("contact_capacity")

            capacity_fig = px.area(chart_data, x="contact_capacity", y="actual_churners_in_selected_group",
                                   title="Historical churners identified by outreach capacity",
                                   markers=True, color_discrete_sequence=["#38BDF8"],
                                   labels={"contact_capacity": "Customers the team can contact", "actual_churners_in_selected_group": "Historical churners identified"})
            capacity_fig.update_traces(line=dict(width=3, color="#38BDF8"), fillcolor="rgba(56,189,248,.16)",
                                       marker=dict(size=9, color="#818CF8", line=dict(width=2, color="#E0F2FE")),
                                       hovertemplate="Contact capacity: %{x}<br>Historical churners identified: %{y}<extra></extra>")
            style_chart(capacity_fig, 390)
            st.plotly_chart(capacity_fig, width="stretch", config={"displaylogo": False})

    st.info(
        "Interpretation: ranking and capacity metrics help compare "
        "prioritization strategies. They do not measure intervention "
        "success, causal impact, or financial return."
    )


# --------------------------------------------------
# Model Explainability page
# --------------------------------------------------

elif page == "Model Explainability":
    st.title("Model Explainability")

    st.write(
        "Explore which features contribute most to the predictive "
        "behavior of the Random Forest model."
    )

    st.warning(
        "These reports describe model behavior on previously examined "
        "data. Feature importance does not establish causation."
    )

    REPORT_DIR = PROJECT_DIR / "reports" / "models"

        # Load feature importance for the currently selected model.
    REPORT_DIR = PROJECT_DIR / "reports" / "models"

    if selected_model_label == "Logistic Regression candidate":
        FEATURE_PATH = (
            REPORT_DIR / "feature_importances_logistic_regression.csv"
        )
    else:
        FEATURE_PATH = (
            REPORT_DIR / "feature_importances_random_forest.csv"
        )

    PERMUTATION_PATH = REPORT_DIR / "permutation_importance.csv"

    if not FEATURE_PATH.exists():
        st.error(
            f"Feature-importance report not found: {FEATURE_PATH.name}. "
            "Run generate_model_importance.py first."
        )
        st.stop()

    feature_df = pd.read_csv(FEATURE_PATH)
    feature_df.columns = feature_df.columns.str.strip()

    if not {"feature", "importance"}.issubset(feature_df.columns):
        st.error(
            "The selected feature-importance report has an invalid format."
        )
        st.stop()

    feature_df["importance"] = pd.to_numeric(
        feature_df["importance"], errors="coerce"
    )
    feature_df = feature_df.dropna(
        subset=["feature", "importance"]
    ).sort_values("importance", ascending=False)

    # Keep permutation importance separate from model-specific importance.
    if PERMUTATION_PATH.exists():
        permutation_df = pd.read_csv(PERMUTATION_PATH)
        permutation_df.columns = permutation_df.columns.str.strip()
    else:
        permutation_df = pd.DataFrame()


    feature_df.columns = feature_df.columns.str.strip()
    permutation_df.columns = permutation_df.columns.str.strip()

    st.subheader("Global feature importance")

    if {"feature", "importance"}.issubset(feature_df.columns):
        feature_df["importance"] = pd.to_numeric(
            feature_df["importance"], errors="coerce"
        )

        feature_df = feature_df.dropna(
            subset=["feature", "importance"]
        ).sort_values("importance", ascending=False)

        top_n = st.slider(
            "Number of features to display",
            min_value=5,
            max_value=min(20, len(feature_df)),
            value=min(10, len(feature_df)),
            key="global_importance_top_n",
        )


        top_features = feature_df.head(top_n).copy()

        def readable_feature_name(name):
            name = name.replace("categorical__", "")
            name = name.replace("numeric__", "")

            labels = {
                "plan_type_annual": "Annual Plan",
                "plan_type_monthly": "Monthly Plan",
                "avg_minutes": "Average Active Minutes",
                "total_minutes": "Total Active Minutes",
                "total_workouts": "Total Workouts",
                "avg_workouts": "Average Workouts",
                "monthly_price": "Monthly Price",
                "total_classes": "Total Classes",
                "signup_month": "Signup Month",
                "total_support_tickets": "Total Support Tickets",
                "avg_support_tickets": "Average Support Tickets",
                "has_missing_minutes": "Missing Activity Minutes",
                "acquisition_channel_organic": "Organic Acquisition",
                "acquisition_channel_promo_offer": "Promo Offer",
                "acquisition_channel_referral": "Referral Acquisition",
                "acquisition_channel_paid_social": "Paid Social",
                "acquisition_channel_partner": "Partner Acquisition",
                "plan_tier_basic": "Basic Plan Tier",
                "plan_tier_plus": "Plus Plan Tier",
                "plan_tier_premium": "Premium Plan Tier",
                "primary_device_android": "Android Device",
                "primary_device_ios": "iOS Device",
                "primary_device_web": "Web Device",
                "age_group_18-24": "Age 18–24",
                "age_group_25-34": "Age 25–34",
                "age_group_35-44": "Age 35–44",
                "age_group_45-54": "Age 45–54",
                "age_group_55+": "Age 55+",
            }

            return labels.get(name, name.replace("_", " ").title())

        top_features["display_name"] = top_features["feature"].apply(
            readable_feature_name
        )

        top_features = top_features.sort_values("importance")

        importance_fig = px.bar(top_features.sort_values("importance", ascending=True), x="importance", y="display_name", orientation="h",
                                title="What the model relies on most", text="importance",
                                color="importance", color_continuous_scale=[[0,"#263B70"],[.55,"#3B82F6"],[1,"#67E8F9"]],
                                labels={"importance":"Importance score", "display_name":"Feature"})
        importance_fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", textfont=dict(color="#DCEBFF", size=11),
                                     cliponaxis=False, marker_line_width=0,
                                     hovertemplate="Feature: %{y}<br>Importance: %{x:.4f}<extra></extra>")
        importance_fig.update_layout(coloraxis_showscale=False)
        style_chart(importance_fig, max(380, 34 * len(top_features)))
        st.plotly_chart(importance_fig, width="stretch", config={"displaylogo": False})


    # --------------------------------------------------
    # Individual Customer Explanation
    # --------------------------------------------------

    st.divider()
    st.subheader("Individual Customer Explanation")

    st.write(
        "Select a customer to understand how the selected model's "
        "features contribute to the predicted churn risk."
    )

    try:
        import shap
        import numpy as np

        # Confirm that customer identifiers are available.
        if "customer_id" not in df.columns:
            st.error("customer_id is missing from the customer dataset.")
        else:
            customer_ids = df["customer_id"].astype(str).tolist()

            selected_customer_id = st.selectbox(
                "Select a customer ID",
                customer_ids,
                key="shap_customer_selector",
            )

            row_position = customer_ids.index(selected_customer_id)

            customer_features = X.iloc[[row_position]]
            customer_probability = float(probabilities[row_position])

            risk_threshold = float(threshold)
            customer_risk = (
                "High"
                if customer_probability >= risk_threshold
                else "Low"
            )

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Customer ID",
                selected_customer_id,
            )

            metric2.metric(
                "Predicted churn risk",
                f"{customer_probability:.1%}",
            )

            metric3.metric(
                "Risk classification",
                customer_risk,
            )

            st.caption(
                f"Classification uses the selected model's threshold "
                f"of {risk_threshold:.2f}."
            )

            if st.button(
                "Generate SHAP explanation",
                key="generate_customer_shap",
            ):
                with st.spinner("Calculating SHAP explanation..."):
                    preprocessor = model.named_steps["preprocessor"]
                    classifier = model.named_steps["classifier"]

                    transformed_customer = preprocessor.transform(
                        customer_features
                    )

                    transformed_names = (
                        preprocessor.get_feature_names_out()
                    )

                    model_type = classifier.__class__.__name__

                    if model_type == "RandomForestClassifier":
                        explainer = shap.TreeExplainer(classifier)
                        shap_result = explainer(
                            transformed_customer
                        )

                        values = np.asarray(shap_result.values)

                        # For binary classification, select class 1.
                        if values.ndim == 3:
                            if values.shape[-1] == 2:
                                values = values[:, :, 1]
                            else:
                                raise ValueError(
                                    "Unexpected Random Forest SHAP "
                                    "output dimensions."
                                )

                        base_values = np.asarray(
                            shap_result.base_values
                        )

                        if base_values.ndim == 2:
                            base_value = float(base_values[0, 1])
                        else:
                            base_value = float(
                                base_values.reshape(-1)[0]
                            )

                    elif model_type == "LogisticRegression":
                        # Use the transformed training data as the
                        # reference distribution for LinearExplainer.
                        # Limit reference rows for reasonable runtime.
                        background_raw = X.sample(
                            n=min(100, len(X)),
                            random_state=42,
                        )

                        background_transformed = (
                            preprocessor.transform(background_raw)
                        )

                        explainer = shap.LinearExplainer(
                            classifier,
                            background_transformed,
                        )

                        shap_result = explainer(
                            transformed_customer
                        )

                        values = np.asarray(shap_result.values)
                        base_values = np.asarray(
                            shap_result.base_values
                        )

                        if values.ndim == 3:
                            values = values[:, :, 1]

                        base_value = float(
                            base_values.reshape(-1)[0]
                        )

                    else:
                        raise ValueError(
                            f"Unsupported classifier: {model_type}"
                        )

                    values = values.reshape(-1)

                    if len(values) != len(transformed_names):
                        raise ValueError(
                            "SHAP values do not match transformed "
                            "feature names."
                        )

                    explanation_df = pd.DataFrame(
                        {
                            "feature": transformed_names,
                            "shap_value": values,
                        }
                    )

                    explanation_df["display_feature"] = (
                        explanation_df["feature"]
                        .str.replace("categorical__", "", regex=False)
                        .str.replace("numeric__", "", regex=False)
                        .str.replace("_", " ", regex=False)
                        .str.replace(r"\s+", " ", regex=True)
                        .str.strip()
                        .str.title()
                    )

                    explanation_df["direction"] = np.where(
                        explanation_df["shap_value"] > 0,
                        "Pushes model output higher",
                        "Pushes model output lower",
                    )

                    explanation_df["absolute_value"] = (
                        explanation_df["shap_value"].abs()
                    )

                                        # Select the 10 strongest SHAP contributions
                    top_explanations = (
                        explanation_df.nlargest(10, "absolute_value")
                        .sort_values("shap_value")
                        .copy()
                    )

                    st.subheader("Top 10 Contributing Features")

                    st.caption(
                        "Positive values push the model output higher; "
                        "negative values push it lower. These contributions "
                        "explain the prediction, not the actual cause "
                        "of customer behavior."
                    )

                    # Improve readability of feature names
                    def make_readable_feature(name):
                        labels = {
                            "plan_type_annual": "Annual Plan",
                            "plan_type_monthly": "Monthly Plan",
                            "avg_minutes": "Average Active Minutes",
                            "total_minutes": "Total Active Minutes",
                            "total_workouts": "Total Workouts",
                            "avg_workouts": "Average Workouts",
                            "monthly_price": "Monthly Price",
                            "total_classes": "Total Classes",
                            "signup_month": "Signup Month",
                            "total_support_tickets": "Total Support Tickets",
                            "avg_support_tickets": "Average Support Tickets",
                            "has_missing_minutes": "Missing Activity Minutes",
                            "acquisition_channel_organic": "Organic Acquisition",
                            "acquisition_channel_promo_offer": "Promotional Offer",
                            "acquisition_channel_referral": "Referral Acquisition",
                            "acquisition_channel_paid_social": "Paid Social",
                            "acquisition_channel_partner": "Partner Acquisition",
                            "plan_tier_basic": "Basic Plan Tier",
                            "plan_tier_plus": "Plus Plan Tier",
                            "plan_tier_premium": "Premium Plan Tier",
                            "primary_device_android": "Android Device",
                            "primary_device_ios": "iOS Device",
                            "primary_device_web": "Web Device",
                            "age_group_18-24": "Age Group 18–24",
                            "age_group_25-34": "Age Group 25–34",
                            "age_group_35-44": "Age Group 35–44",
                            "age_group_45-54": "Age Group 45–54",
                            "age_group_55+": "Age Group 55+",
                        }

                        feature = (
                            name.replace("categorical__", "")
                            .replace("numeric__", "")
                        )

                        return labels.get(
                            feature,
                            feature.replace("_", " ").title()
                        )

                    top_explanations["display_feature"] = (
                        top_explanations["feature"]
                        .apply(make_readable_feature)
                    )

                    # Horizontal chart with readable feature names
                    chart_data = (
                        top_explanations
                        .set_index("display_feature")[["shap_value"]]
                        .rename(columns={"shap_value": "SHAP Contribution"})
                    )

                    shap_fig = px.bar(top_explanations.sort_values("shap_value"), x="shap_value", y="display_feature", orientation="h",
                                      title="What pushed this customer's risk up or down", text="shap_value",
                                      color="shap_value", color_continuous_scale=[[0,"#818CF8"],[.5,"#334155"],[1,"#FB923C"]],
                                      labels={"shap_value":"SHAP contribution", "display_feature":"Feature"})
                    shap_fig.add_vline(x=0, line_color="#CBD5E1", line_width=1)
                    shap_fig.update_traces(texttemplate="%{text:+.3f}", textposition="outside", textfont=dict(color="#EAF2FF", size=10),
                                           cliponaxis=False, marker_line_width=0,
                                           hovertemplate="Feature: %{y}<br>Contribution: %{x:+.4f}<extra></extra>")
                    shap_fig.update_layout(coloraxis_showscale=False)
                    style_chart(shap_fig, max(390, 35 * len(top_explanations)))
                    st.plotly_chart(shap_fig, width="stretch", config={"displaylogo": False})

                    # Show detailed contribution values
                    st.subheader("Contribution Details")

                    display_df = top_explanations[
                        [
                            "display_feature",
                            "shap_value",
                            "direction",
                        ]
                    ].rename(
                        columns={
                            "display_feature": "Feature",
                            "shap_value": "SHAP Contribution",
                            "direction": "Direction",
                        }
                    )

                    st.dataframe(
                        display_df,
                        hide_index=True,
                        width="stretch",
                    )
                    st.caption(
                        f"Explainer baseline value: {base_value:.4f}. "
                        "SHAP contribution units depend on the model "
                        "and explainer output. They should not be "
                        "interpreted directly as percentage-point "
                        "changes in churn probability."
                    )

                    st.warning(
                        "SHAP explains the model's prediction, not "
                        "the actual cause of a customer's behavior. "
                        "These results do not prove that a suggested "
                        "retention action will prevent churn."
                    )

                    # Customer retention recommendations
                    st.divider()
                    st.subheader("Customer Retention Recommendations")

                    st.write(
                        "Suggested actions based on the customer's profile "
                        "and the features contributing to the model prediction."
                    )

                    recommendations = []

                    # Check customer activity
                    if customer_features["total_workouts"].iloc[0] < 5:
                        recommendations.append(
                            "🏃 **Re-engagement:** Consider sending a "
                            "personalized message encouraging the customer "
                            "to resume regular workouts."
                        )

                    if customer_features["total_minutes"].iloc[0] < 60:
                        recommendations.append(
                            "⏱️ **Activity support:** Offer onboarding tips "
                            "or suggest activities suited to the customer's "
                            "interests."
                        )

                    # Check support tickets
                    if customer_features["total_support_tickets"].iloc[0] >= 3:
                        recommendations.append(
                            "🎧 **Customer support:** Review recent support "
                            "tickets and investigate any unresolved issues."
                        )

                    # Risk-based recommendation
                    if customer_probability >= risk_threshold:
                        recommendations.append(
                            "🔎 **Retention review:** Prioritize this "
                            "customer for a human review before choosing "
                            "a suitable retention action."
                        )
                    else:
                        recommendations.append(
                            "💚 **Relationship building:** Continue "
                            "monitoring engagement and provide relevant "
                            "customer support."
                        )

                    if recommendations:
                        for recommendation in recommendations:
                            st.markdown(f"- {recommendation}")

                    st.caption(
                        "Recommendations use simple activity and support "
                        "rules. They are suggestions, not AI-validated "
                        "interventions or guarantees of churn prevention."
                    )

    except ImportError:
        st.error(
            "SHAP is not available in the Python environment running "
            "Streamlit. Activate your project virtual environment "
            "and install SHAP."
        )

    except Exception as exc:
        st.error("Could not generate the individual explanation.")
        st.exception(exc)


# --------------------------------------------------
# 9. Footer
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("ChurnShield AI")
