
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
MODEL_PATH = PROJECT_DIR / "models" / "churn_model.joblib"
SUMMARY_PATH = PROJECT_DIR / "reports" / "models" / "training_summary.json"
METRICS_PATH = PROJECT_DIR / "reports" / "models" / "final_test_metrics.csv"

st.set_page_config(
    page_title="ChurnShield AI",
    page_icon="🛡️",
    layout="wide",
)

# --------------------------------------------------
# CHURNSHIELD AI — PREMIUM DESIGN SYSTEM
# --------------------------------------------------

st.markdown(
    """
    <style>

    /* ==============================
       GLOBAL APPLICATION
    ============================== */

    .stApp {
        background-color: #0B1120;
        color: #E5E7EB;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(
                ellipse at top right,
                rgba(59, 130, 246, 0.10),
                transparent 40%
            ),
            #0B1120;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 17, 32, 0.85);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    /* ==============================
       TYPOGRAPHY
    ============================== */

    h1 {
        color: #F8FAFC !important;
        font-size: 2.35rem !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    h2 {
        color: #F1F5F9 !important;
        font-weight: 750 !important;
        letter-spacing: -0.5px;
    }

    h3 {
        color: #E2E8F0 !important;
        font-weight: 700 !important;
    }

    p, label, li {
        color: #CBD5E1;
    }

    [data-testid="stCaptionContainer"] {
        color: #94A3B8;
    }

    /* ==============================
       SIDEBAR
    ============================== */

    [data-testid="stSidebar"] {
        background: #0F172A;
        border-right: 1px solid #1E293B;
    }

    [data-testid="stSidebar"] > div:first-child {
        background: #0F172A;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #F8FAFC !important;
    }

    [data-testid="stSidebar"] p {
        color: #94A3B8;
    }

    [data-testid="stSidebar"] hr {
        border-color: #263449;
    }

    /* ==============================
       KPI METRIC CARDS
    ============================== */

    [data-testid="stMetric"] {
        background: linear-gradient(
            145deg,
            #151F33,
            #111827
        );

        border: 1px solid #263449;
        border-radius: 16px;

        padding: 20px 20px 18px 20px;

        min-height: 125px;

        box-shadow:
            0 8px 24px rgba(0, 0, 0, 0.12);

        transition:
            border-color 0.2s ease,
            transform 0.2s ease;
    }

    [data-testid="stMetric"]:hover {
        border-color: #3B82F6;
        transform: translateY(-2px);
    }

    [data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-size: 1.9rem !important;
        font-weight: 800 !important;
    }

    [data-testid="stMetricDelta"] {
        font-size: 0.82rem;
    }

    /* ==============================
       BUTTONS
    ============================== */

    .stButton > button,
    .stDownloadButton > button {
        background: linear-gradient(
            135deg,
            #2563EB,
            #3B82F6
        );

        color: #FFFFFF !important;

        border: 1px solid #3B82F6;
        border-radius: 10px;

        padding: 0.55rem 1.1rem;

        font-weight: 650;

        transition: all 0.2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: linear-gradient(
            135deg,
            #1D4ED8,
            #2563EB
        );

        border-color: #60A5FA;
        box-shadow: 0 4px 16px rgba(59, 130, 246, 0.22);
    }

    /* ==============================
       INPUTS AND SELECTBOXES
    ============================== */

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div {
        background-color: #111827;
        border-color: #334155;
        border-radius: 9px;
    }

    [data-baseweb="select"] span {
        color: #E2E8F0;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input {
        background-color: #111827;
        color: #F8FAFC;
        border-color: #334155;
    }

    /* ==============================
       DATA TABLES
    ============================== */

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid #263449;
        border-radius: 12px;
        overflow: hidden;
    }

    /* ==============================
       TABS
    ============================== */

    [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #263449;
    }

    [data-baseweb="tab"] {
        color: #94A3B8;
        font-weight: 600;
    }

    [aria-selected="true"][data-baseweb="tab"] {
        color: #60A5FA !important;
    }

    /* ==============================
       DIVIDERS
    ============================== */

    hr {
        border-color: #263449 !important;
    }

    /* ==============================
       ALERTS AND INFORMATION BOXES
    ============================== */

    [data-testid="stAlert"] {
        border-radius: 12px;
        border: 1px solid #334155;
    }

    /* ==============================
       EXPANDERS
    ============================== */

    [data-testid="stExpander"] {
        background: #111827;
        border: 1px solid #263449;
        border-radius: 12px;
    }

    /* ==============================
       SCROLLBAR
    ============================== */

    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #0B1120;
    }

    ::-webkit-scrollbar-thumb {
        background: #334155;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #475569;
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
        
        
        fig.update_traces(
            hole=0.62,
            sort=False,
            marker=dict(
                colors=["#6366F1", "#F97316"],
                line=dict(color="#0B1120", width=4),
            ),
            textinfo="percent",
            textposition="inside",
            textfont=dict(size=14, color="#FFFFFF"),
            hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                family="Arial",
                size=13,
                color="#CBD5E1",
            ),
            title=dict(
                text="Customer Risk Breakdown",
                font=dict(size=18, color="#F8FAFC"),
                x=0.02,
                xanchor="left",
            ),
            margin=dict(l=20, r=20, t=65, b=25),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                bgcolor="rgba(0,0,0,0)",
                font=dict(color="#CBD5E1", size=12),
            ),
            showlegend=True,
        )

        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Risk probability distribution")

        
        fig = px.histogram(
            scored_df,
            x="churn_probability",
            nbins=30,
            title="Customer Churn Risk Distribution",
            labels={
                "churn_probability": "Predicted churn probability",
                "count": "Number of customers",
            },
            color_discrete_sequence=["#38BDF8"],
            opacity=0.9,
        )

        fig.update_traces(
            marker=dict(
                line=dict(color="#0B1120", width=1),
            ),
            hovertemplate=(
                "Risk probability: %{x:.1%}"
                "<br>Customers: %{y:,}"
                "<extra></extra>"
            ),
        )

        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#F97316",
            line_width=2,
            annotation_text=f"Risk threshold: {threshold:.0%}",
            annotation_position="top",
            annotation_font_color="#FDBA74",
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.65)",
            font=dict(
                family="Arial",
                size=13,
                color="#CBD5E1",
            ),
            title=dict(
                font=dict(size=18, color="#F8FAFC"),
                x=0.02,
                xanchor="left",
            ),
            xaxis=dict(
                title="Predicted churn probability",
                tickformat=".0%",
                gridcolor="rgba(148,163,184,0.12)",
                zeroline=False,
                linecolor="#334155",
            ),
            yaxis=dict(
                title="Number of customers",
                gridcolor="rgba(148,163,184,0.15)",
                zeroline=False,
                linecolor="#334155",
            ),
            bargap=0.12,
            margin=dict(l=20, r=20, t=65, b=45),
            showlegend=False,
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
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font=dict(
            family="Arial",
            size=12,
            color="#E2E8F0",
        ),
        title_font=dict(size=16, color="#F8FAFC"),
        xaxis=dict(gridcolor="#243047"),
        yaxis=dict(gridcolor="#243047"),
    )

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
        height=420,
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

    if is_candidate:
        st.warning(
            "Exploratory candidate metrics only. The test cohort was examined during model development; "
            "these are not an untouched final benchmark."
        )
        col1, col2, col3 = st.columns(3)
        col1.metric("ROC-AUC", f"{summary['test_roc_auc']:.3f}")
        col2.metric("PR-AUC", f"{summary['test_pr_auc']:.3f}")
        col3.metric("Brier score", f"{summary['test_brier_score']:.4f}")
        col4, col5, col6 = st.columns(3)
        col4.metric("Threshold", f"{threshold:.2f}")
        col5.metric("Validation F1", f"{summary['validation_f1_at_threshold']:.3f}")
        col6.metric("Test customers", f"{summary['test_customers']:,}")
        st.write("**Model status:**", summary.get("status", "candidate_not_production"))
        st.write("**Training customers:**", f"{summary['training_customers']:,}")
        st.write("**Validation customers:**", f"{summary['validation_customers']:,}")
        st.caption("Precision, recall, and F1 from another report are intentionally not mixed into this metadata-only view.")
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
        st.write("**Selected model:**", summary["selected_model"])
        st.write("**Threshold selection metric:**", summary["selection_metric"])
        st.write("**Evaluation split:**", summary["split_method"])
        st.write("**Test period starts:**", summary["test_start"])
        st.warning(
            "Evaluation limitation: the March 2025 onward cohort was examined during earlier model experiments. "
            "Treat these metrics as exploratory rather than an untouched final benchmark."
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

    if "model" in top_risk.columns:
        model_options = sorted(top_risk["model"].dropna().unique())

        selected_business_model = st.selectbox(
            "Model for business analysis",
            model_options,
            key="business_impact_model",
        )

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

            st.bar_chart(
                chart_data.set_index(selection_col)[[churners_col]]
            )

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
        capacity_model_options = sorted(
            capacity["model"].dropna().unique()
        )

        selected_capacity_model = st.selectbox(
            "Model for capacity analysis",
            capacity_model_options,
            key="capacity_analysis_model",
        )

        selected_capacity = capacity[
            capacity["model"] == selected_capacity_model
        ].copy()

        st.write(
            f"Historical results for **{selected_capacity_model}**."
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

            st.bar_chart(
                chart_data.set_index("contact_capacity")[
                    ["actual_churners_in_selected_group"]
                ]
            )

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

    FEATURE_PATH = REPORT_DIR / "feature_importances.csv"
    PERMUTATION_PATH = REPORT_DIR / "permutation_importance.csv"

    # Locate the reports recursively in case they are in subfolders.
    if not FEATURE_PATH.exists():
        matches = list(REPORT_DIR.rglob("feature_importances.csv"))
        FEATURE_PATH = matches[0] if matches else FEATURE_PATH

    if not PERMUTATION_PATH.exists():
        matches = list(REPORT_DIR.rglob("permutation_importance.csv"))
        PERMUTATION_PATH = matches[0] if matches else PERMUTATION_PATH

    if not FEATURE_PATH.exists():
        st.error("Could not find feature_importances.csv.")
        st.stop()

    if not PERMUTATION_PATH.exists():
        st.error("Could not find permutation_importance.csv.")
        st.stop()

    feature_df = pd.read_csv(FEATURE_PATH)
    permutation_df = pd.read_csv(PERMUTATION_PATH)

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

        st.bar_chart(
            top_features.set_index("display_name")[["importance"]]
        )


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

                    st.bar_chart(
                        chart_data,
                        horizontal=True,
                    )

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
st.sidebar.caption("ChurnShield AI • Portfolio project")
