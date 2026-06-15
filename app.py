import pandas as pd
import streamlit as st

from diagnosis import generate_report
from healing import fill_missing_values, remove_duplicates, encode_categorical
from trainer import train_models
from reporter import create_report

st.set_page_config(page_title="AutoHeal AI", page_icon="A", layout="wide")

st.markdown("""
<style>
.stApp {
    background: #F4E29D;
    color: #111827;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.2rem;
}

.hero {
    text-align: center;
    padding: 8px 0px 22px 0px;
    margin-bottom: 18px;
}

.hero h1 {
    font-size: 42px;
    margin: 0;
    color: #111827;
    font-weight: 900;
}

.hero p {
    font-size: 14px;
    color: #374151;
    margin-top: 8px;
}

.badge {
    display: inline-block;
    background: #111827;
    color: white;
    padding: 9px 20px;
    border-radius: 999px;
    font-weight: 800;
    margin-top: 10px;
    font-size: 14px;
}

.section {
    font-size: 18px;
    font-weight: 900;
    margin: 24px 0 12px 0;
    color: #111827;
}

.clean-card {
    background: #FFFDF7;
    border: 1px solid #E7D48A;
    border-radius: 20px;
    padding: 18px;
    color: #111827;
    box-shadow: 0 8px 22px rgba(0,0,0,0.06);
    margin-bottom: 18px;
}

.success-card {
    background: #ECFDF5;
    border: 1px solid #16A34A;
    color: #065F46;
    border-radius: 18px;
    padding: 18px;
    font-size: 16px;
    font-weight: 800;
    margin: 20px 0;
}

[data-testid="stMetric"] {
    background: #FFFDF7;
    border: 1px solid #E7D48A;
    border-radius: 18px;
    padding: 12px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.06);
}

[data-testid="stMetricValue"] {
    color: #111827 !important;
    font-weight: 700 !important;
    font-size: 1.5rem !important;
}

[data-testid="stMetricLabel"] {
    color: #4B5563 !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
}

[data-testid="stFileUploader"] {
    background: #FFF7D6;
    border: 1px solid #E8C84A;
    border-radius: 20px;
    padding: 18px;
}

.stButton > button {
    background: #111827;
    color: white;
    border-radius: 14px;
    padding: 13px;
    font-size: 14px;
    font-weight: 800;
    border: none;
}

.stButton > button:hover {
    background: #374151;
    color: white;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    background: #FFFDF7;
    border-radius: 999px;
    padding: 10px 18px;
    border: 1px solid #E7D48A;
    color: #111827;
}

.stTabs [aria-selected="true"] {
    background: #111827 !important;
    color: white !important;
}
</style>
""", unsafe_allow_html=True)


def calculate_health_score(df):
    score = 100
    missing_percent = (df.isnull().sum().sum() / df.size) * 100
    duplicate_percent = (df.duplicated().sum() / len(df)) * 100
    score -= missing_percent * 2
    score -= duplicate_percent * 2
    return max(0, round(score, 2))


def generate_ai_summary(report, problem_type, best_model, best_score):
    return f"""
AutoHeal AI analyzed {report['rows']} rows and {report['columns']} columns.

Missing values found: {report['missing_values']}
Duplicate rows found: {report['duplicates']}
Categorical columns detected: {report['categorical_columns']}

Detected ML task: {problem_type}
Best performing model: {best_model}
Best score: {best_score:.2f}
"""


st.markdown("""
<div class="hero">
    <h1>AutoHeal AI</h1>
    <p>Autonomous Data Quality & Machine Learning Recovery Platform</p>
    <span class="badge">Diagnose. Repair. Optimize.</span>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section">Upload Dataset</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"], label_visibility="collapsed")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    report = generate_report(df)
    health_score = calculate_health_score(df)

    st.markdown('<div class="section">Dataset Overview</div>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing", int(df.isnull().sum().sum()))
    c4.metric("Duplicates", int(df.duplicated().sum()))
    c5.metric("Health", f"{health_score}/100")

    st.markdown('<div class="section">Target Column</div>', unsafe_allow_html=True)
    target_column = st.selectbox("Choose the column to predict", df.columns)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Dataset",
        "Diagnosis",
        "Visuals",
        "AutoHeal Engine"
    ])

    with tab1:
        st.markdown('<div class="section">Dataset Preview</div>', unsafe_allow_html=True)
        st.dataframe(df.head(15), use_container_width=True)

        numeric_df = df.select_dtypes(include="number")
        if not numeric_df.empty:
            st.markdown('<div class="section">Numeric Summary</div>', unsafe_allow_html=True)
            st.dataframe(numeric_df.describe(), use_container_width=True)

    with tab2:
        st.markdown('<div class="section">Diagnosis Summary</div>', unsafe_allow_html=True)

        d1, d2, d3 = st.columns(3)
        d1.metric("Missing Values", report["missing_values"])
        d2.metric("Duplicate Rows", report["duplicates"])
        d3.metric("Categorical Columns", len(report["categorical_columns"]))

        if report["categorical_columns"]:
            st.markdown('<div class="section">Categorical Columns</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="clean-card">
                    {", ".join(report["categorical_columns"])}
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="clean-card">No categorical columns found.</div>',
                unsafe_allow_html=True
            )

    with tab3:
        st.markdown('<div class="section">Visuals</div>', unsafe_allow_html=True)

        numeric_df = df.select_dtypes(include="number")

        if not numeric_df.empty:
            chart_column = st.selectbox(
                "Choose numeric column to visualize",
                numeric_df.columns
            )

            st.line_chart(numeric_df[chart_column].head(200))

            st.markdown('<div class="section">Statistics</div>', unsafe_allow_html=True)

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Mean", round(numeric_df[chart_column].mean(), 2))
            s2.metric("Median", round(numeric_df[chart_column].median(), 2))
            s3.metric("Minimum", round(numeric_df[chart_column].min(), 2))
            s4.metric("Maximum", round(numeric_df[chart_column].max(), 2))

        else:
            st.warning("No numeric columns available.")

    with tab4:
        if st.button("Heal Dataset & Train Models", use_container_width=True):
            with st.spinner("AutoHeal AI is repairing your dataset and training models..."):
                before_missing = int(df.isnull().sum().sum())
                before_duplicates = int(df.duplicated().sum())
                before_health = calculate_health_score(df)

                healed_df = fill_missing_values(df.copy())
                healed_df = remove_duplicates(healed_df)
                healed_df, encoders = encode_categorical(healed_df)

                after_missing = int(healed_df.isnull().sum().sum())
                after_duplicates = int(healed_df.duplicated().sum())
                after_health = calculate_health_score(healed_df)

                best_model, best_score, results, problem_type, feature_importance = train_models(
                    healed_df,
                    target_column
                )

            st.markdown(
                '<div class="success-card">Dataset Healed Successfully</div>',
                unsafe_allow_html=True
            )

            r1, r2, r3 = st.columns(3)

            with r1:
                st.markdown(f"""
                <div class="clean-card" style="text-align:center;">
                    <div style="font-size:12px;color:#6B7280;">Task Type</div>
                    <div style="font-size:18px;font-weight:600;color:#111827;">
                        {problem_type}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with r2:
                st.markdown(f"""
                <div class="clean-card" style="text-align:center;">
                    <div style="font-size:12px;color:#6B7280;">Best Model</div>
                    <div style="font-size:18px;font-weight:600;color:#111827;">
                        {best_model}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with r3:
                score_label = "Accuracy" if problem_type == "Classification" else "R² Score"
                score_value = f"{best_score:.2%}" if problem_type == "Classification" else f"{best_score:.2f}"

                st.markdown(f"""
                <div class="clean-card" style="text-align:center;">
                    <div style="font-size:12px;color:#6B7280;">{score_label}</div>
                    <div style="font-size:18px;font-weight:600;color:#111827;">
                        {score_value}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown('<div class="section">Before vs After Healing</div>', unsafe_allow_html=True)

            before_after = pd.DataFrame({
                "Metric": ["Missing Values", "Duplicates", "Health Score"],
                "Before": [before_missing, before_duplicates, before_health],
                "After": [after_missing, after_duplicates, after_health]
            })

            st.dataframe(before_after, use_container_width=True)

            st.markdown('<div class="section">Model Leaderboard</div>', unsafe_allow_html=True)

            leaderboard = pd.DataFrame(results)
            leaderboard.insert(0, "Rank", ["1", "2", "3"][:len(leaderboard)])

            st.dataframe(leaderboard, use_container_width=True)

            if feature_importance is not None:
                st.markdown('<div class="section">Feature Importance</div>', unsafe_allow_html=True)
                st.bar_chart(feature_importance.set_index("Feature")["Importance"])

            ai_summary = generate_ai_summary(report, problem_type, best_model, best_score)

            st.markdown(f"""
            <div class="clean-card">
                <h3>AI Diagnosis</h3>
                <pre style="white-space: pre-wrap; font-family: inherit; font-size: 15px;">{ai_summary}</pre>
            </div>
            """, unsafe_allow_html=True)

            final_report = create_report(report) + "\n\n" + ai_summary

            st.download_button(
                label="Download Healed Dataset",
                data=healed_df.to_csv(index=False).encode("utf-8"),
                file_name="healed_dataset.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.download_button(
                label="Download AutoHeal Report",
                data=final_report,
                file_name="autoheal_report.txt",
                mime="text/plain",
                use_container_width=True
            )