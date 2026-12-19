#!/usr/bin/env python3
"""
Student Performance Analysis — Interactive Streamlit Web App
============================================================
Run locally:
    streamlit run app.py

Deploy free online:
    Push this repo to GitHub and connect it to Streamlit Community Cloud
    (https://share.streamlit.io), selecting `app.py` as the entrypoint.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import streamlit as st

from student_performance_analysis import (
    DEFAULT_CSV_PATH,
    EDUCATION_ORDER,
    FEATURE_COLS,
    FEATURE_DISPLAY_NAMES,
    PERF_ORDER,
    REQUIRED_COLUMNS,
    build_report_text,
    categorize_performance,
    clean_and_engineer,
    compute_summary_stats,
    encode_features,
    format_education_label,
    generate_synthetic_dataset,
    load_or_create_dataset,
    predict_student_score,
    train_and_evaluate_model,
)

# ============================================================
# PAGE CONFIG & THEME STYLING
# ============================================================

APP_DIR = Path(__file__).resolve().parent
CHARTS_DIR = APP_DIR / "charts"
FLOWCHART_PATH = APP_DIR / "student_performance_project_flowchart.svg"

st.set_page_config(
    page_title="Student Performance Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .metric-card {
        background: rgba(76, 114, 176, 0.08);
        border: 1px solid rgba(76, 114, 176, 0.25);
        border-radius: 12px;
        padding: 1rem 1.15rem;
    }
    .pred-card {
        background: linear-gradient(135deg, rgba(46,134,171,0.14), rgba(85,168,104,0.14));
        border: 1px solid rgba(46,134,171,0.35);
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        text-align: center;
    }
    .tier-badge {
        display: inline-block;
        padding: 0.25rem 0.85rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.92rem;
        color: #fff;
        margin-top: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TIER_COLORS = {
    "Excellent": "#2E86AB",
    "Good": "#55A868",
    "Average": "#E09F1F",
    "Needs Improvement": "#C44E52",
}

SUBJECT_LABELS = {
    "math_score": "Math",
    "reading_score": "Reading",
    "writing_score": "Writing",
}


# ============================================================
# CACHED HELPERS
# ============================================================

@st.cache_data(show_spinner=False)
def load_default_data() -> pd.DataFrame:
    df, _ = load_or_create_dataset(APP_DIR / DEFAULT_CSV_PATH, regenerate=False)
    return df


@st.cache_data(show_spinner=False)
def make_template_csv() -> bytes:
    sample = generate_synthetic_dataset(n_students=25, seed=7)
    return sample.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False)
def prepare_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    return clean_and_engineer(raw_df)


@st.cache_resource(show_spinner=False)
def fit_linear_bundle(data_signature: tuple, df: pd.DataFrame) -> dict:
    return train_and_evaluate_model(df)


@st.cache_resource(show_spinner=False)
def fit_random_forest_comparison(data_signature: tuple, df: pd.DataFrame) -> dict:
    X = encode_features(df)
    y = df["average_score"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    return {
        "r2": float(r2_score(y_test, pred)),
        "mae": float(mean_absolute_error(y_test, pred)),
        "importances": pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(),
    }


def make_signature(df: pd.DataFrame, is_synthetic: bool) -> tuple:
    return (is_synthetic, len(df), float(df["average_score"].sum()), float(df["study_hours_per_week"].sum()))


# ============================================================
# SIDEBAR — DATA SOURCE & FILTERS
# ============================================================

st.sidebar.title("🎓 Student Analytics")
st.sidebar.caption("Interactive EDA, diagnostics & score predictor")

source_choice = st.sidebar.radio(
    "Data source",
    ["Built-in Synthetic Dataset", "Upload Custom CSV"],
    index=0,
)

is_synthetic = source_choice == "Built-in Synthetic Dataset"
raw_df: pd.DataFrame | None = None

if is_synthetic:
    raw_df = load_default_data()
else:
    st.sidebar.download_button(
        "Download CSV Template",
        data=make_template_csv(),
        file_name="student_performance_template.csv",
        mime="text/csv",
        width="stretch",
    )
    uploaded = st.sidebar.file_uploader(
        "Upload a CSV with required columns",
        type=["csv"],
        help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
    )
    if uploaded is None:
        st.info(
            "Upload a CSV file in the sidebar (or download the template) to analyze your own dataset. "
            "Required columns: " + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS)
        )
        st.stop()
    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        st.stop()

try:
    df_all, audit = prepare_data(raw_df)
except ValueError as exc:
    st.error(f"Dataset validation error: {exc}")
    st.markdown(
        "**Expected columns:** " + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS)
    )
    st.stop()

st.sidebar.divider()
st.sidebar.subheader("Interactive Filters")

gender_opts = sorted(df_all["gender"].unique().tolist())
sel_genders = st.sidebar.multiselect(
    "Gender", gender_opts, default=gender_opts, format_func=lambda v: v.title()
)

edu_opts = [
    str(v) for v in df_all["parental_education"].cat.categories
    if v in set(df_all["parental_education"].astype(str))
]
sel_edus = st.sidebar.multiselect(
    "Parental Education",
    edu_opts,
    default=edu_opts,
    format_func=format_education_label,
)

lunch_opts = sorted(df_all["lunch"].unique().tolist())
sel_lunch = st.sidebar.multiselect(
    "Lunch Type", lunch_opts, default=lunch_opts, format_func=lambda v: v.title()
)

prep_opts = sorted(df_all["test_preparation"].unique().tolist())
sel_prep = st.sidebar.multiselect(
    "Test Preparation",
    prep_opts,
    default=prep_opts,
    format_func=lambda v: "Completed" if v == "completed" else ("No Prep" if v == "none" else v.title()),
)

min_h = int(df_all["study_hours_per_week"].min())
max_h = int(df_all["study_hours_per_week"].max())
if min_h < max_h:
    sel_hours = st.sidebar.slider("Study Hours / Week", min_h, max_h, (min_h, max_h))
else:
    sel_hours = (min_h, max_h)

filtered = df_all[
    df_all["gender"].isin(sel_genders)
    & df_all["parental_education"].astype(str).isin(sel_edus)
    & df_all["lunch"].isin(sel_lunch)
    & df_all["test_preparation"].isin(sel_prep)
    & df_all["study_hours_per_week"].between(sel_hours[0], sel_hours[1])
].copy()

st.sidebar.caption(f"Showing **{len(filtered):,}** of **{len(df_all):,}** students")

if filtered.empty:
    st.warning("No students match your current filter selection. Adjust the filters in the sidebar.")
    st.stop()

# Precompute filtered stats & full-dataset ML bundle
stats = compute_summary_stats(filtered)
sig = make_signature(df_all, is_synthetic)
can_train_ml = len(df_all) >= 20
model_bundle = fit_linear_bundle(sig, df_all) if can_train_ml else None

# ============================================================
# HEADER
# ============================================================

st.title("🎓 Student Performance Analysis")
st.caption(
    "Explore how study habits, parental education, lunch status, and test preparation relate to Math, Reading, and Writing scores — "
    "and predict average exam scores using a properly encoded Linear Regression model."
)

if is_synthetic:
    st.info(
        "**Synthetic Data Notice:** The built-in dataset (`1,000` students) is synthetically generated from an additive "
        "linear formula with noise and `[0, 100]` clipping. Use it to explore the workflow — upload a real CSV in the "
        "sidebar for empirical insights.",
        icon="ℹ️",
    )

# ============================================================
# TABS
# ============================================================

tab_overview, tab_eda, tab_predict, tab_model, tab_report = st.tabs([
    "📊 Overview",
    "🔍 Exploratory Analysis",
    "🔮 Score Predictor",
    "🤖 Model & Data Quality",
    "📄 Report & Charts",
])

# ------------------------------------------------------------
# TAB 1: OVERVIEW
# ------------------------------------------------------------
with tab_overview:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Students Shown", f"{len(filtered):,}")
    k2.metric("Overall Avg Score", f"{filtered['average_score'].mean():.1f} / 100")
    k3.metric("Avg Study Hours / Wk", f"{filtered['study_hours_per_week'].mean():.1f} hrs")
    corr_val = stats["corr_study_avg"]
    k4.metric("Study–Score r", f"{corr_val:.3f}" if not np.isnan(corr_val) else "N/A")
    k5.metric("Test Prep Completed", f"{stats['prep_completed_pct']:.1f}%")

    st.divider()

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("Performance Tier Distribution")
        perf_df = stats["perf_counts"].reset_index()
        perf_df.columns = ["Tier", "Students"]
        perf_df["Share"] = (perf_df["Students"] / len(filtered) * 100).round(1)
        fig_perf = px.bar(
            perf_df,
            x="Tier",
            y="Students",
            color="Tier",
            color_discrete_map=TIER_COLORS,
            text=perf_df.apply(lambda r: f"{int(r['Students'])} ({r['Share']:.1f}%)", axis=1),
            category_orders={"Tier": PERF_ORDER},
        )
        fig_perf.update_traces(textposition="outside")
        fig_perf.update_layout(
            showlegend=False,
            xaxis_title="",
            yaxis_title="Number of Students",
            height=360,
            margin=dict(t=20, b=20),
            yaxis_range=[0, max(1, perf_df["Students"].max()) * 1.22],
        )
        st.plotly_chart(fig_perf, width="stretch")

    with col_right:
        st.subheader("Subject Summary Statistics")
        subj_tbl = stats["subject_stats"].rename(columns=SUBJECT_LABELS)
        st.dataframe(subj_tbl, width="stretch", height=320)
        st.caption("Tiers: Excellent (≥80) · Good (65–79.9) · Average (50–64.9) · Needs Improvement (<50)")

    st.subheader("Dataset Preview")
    display_df = filtered.copy()
    display_df["parental_education"] = display_df["parental_education"].astype(str).map(format_education_label)
    st.dataframe(display_df.head(50), width="stretch", height=300)
    st.download_button(
        "Download Filtered Data (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_student_performance.csv",
        mime="text/csv",
    )

# ------------------------------------------------------------
# TAB 2: EXPLORATORY ANALYSIS (INTERACTIVE PLOTLY)
# ------------------------------------------------------------
with tab_eda:
    st.subheader("1. Study Time vs Scores")
    c1, c2 = st.columns(2)
    with c1:
        scatter_df = filtered.copy()
        scatter_df["Edu Label"] = scatter_df["parental_education"].astype(str).map(format_education_label)
        fig_sc = px.scatter(
            scatter_df,
            x="study_hours_per_week",
            y="average_score",
            color="test_preparation",
            color_discrete_map={"completed": "#55A868", "none": "#4C72B0"},
            hover_data=["gender", "Edu Label", "lunch", "math_score", "reading_score", "writing_score"],
            opacity=0.65,
            labels={
                "study_hours_per_week": "Study Hours / Week",
                "average_score": "Average Score",
                "test_preparation": "Test Prep",
            },
            title=f"Study Hours vs Average Score (r = {stats['corr_study_avg']:.3f})",
        )
        if filtered["study_hours_per_week"].nunique() > 1:
            z = np.polyfit(filtered["study_hours_per_week"], filtered["average_score"], 1)
            xs = np.linspace(filtered["study_hours_per_week"].min(), filtered["study_hours_per_week"].max(), 50)
            fig_sc.add_trace(
                go.Scatter(
                    x=xs, y=np.poly1d(z)(xs), mode="lines",
                    name="Linear Trend", line=dict(color="#C44E52", width=3),
                )
            )
        fig_sc.update_layout(height=400, margin=dict(t=45, b=20))
        st.plotly_chart(fig_sc, width="stretch")

    with c2:
        bin_df = stats["study_bin_means"].reset_index()
        bin_df.columns = ["Study Group", "Average Score"]
        fig_bin = px.bar(
            bin_df, x="Study Group", y="Average Score",
            color="Average Score", color_continuous_scale="Blues",
            text_auto=".1f", title="Average Score by Study Hours Group",
        )
        fig_bin.update_traces(textposition="outside")
        fig_bin.update_layout(height=400, yaxis_range=[0, 105], coloraxis_showscale=False, margin=dict(t=45, b=20))
        st.plotly_chart(fig_bin, width="stretch")

    st.divider()
    st.subheader("2. Gender Comparison Across Subjects")
    melted_g = filtered.melt(
        id_vars="gender",
        value_vars=["math_score", "reading_score", "writing_score"],
        var_name="Subject", value_name="Score",
    )
    melted_g["Subject"] = melted_g["Subject"].map(SUBJECT_LABELS)
    melted_g["Gender"] = melted_g["gender"].str.title()

    c1, c2 = st.columns(2)
    with c1:
        gm_long = melted_g.groupby(["Subject", "Gender"], as_index=False)["Score"].mean()
        fig_gb = px.bar(
            gm_long, x="Subject", y="Score", color="Gender", barmode="group",
            color_discrete_map={"Male": "#4C72B0", "Female": "#DD8452"},
            text_auto=".1f", title="Average Subject Scores by Gender",
        )
        fig_gb.update_traces(textposition="outside")
        fig_gb.update_layout(height=390, yaxis_range=[0, 105], margin=dict(t=45, b=20))
        st.plotly_chart(fig_gb, width="stretch")

    with c2:
        fig_gbox = px.box(
            melted_g, x="Subject", y="Score", color="Gender",
            color_discrete_map={"Male": "#4C72B0", "Female": "#DD8452"},
            title="Score Distribution by Gender",
        )
        fig_gbox.update_layout(height=390, yaxis_range=[0, 105], margin=dict(t=45, b=20))
        st.plotly_chart(fig_gbox, width="stretch")

    st.divider()
    st.subheader("3. Parental Education Impact")
    edu_df = stats["edu_means"].reset_index()
    edu_df.columns = ["raw_edu", "Average Score"]
    edu_df["Education"] = edu_df["raw_edu"].astype(str).map(format_education_label)
    edu_label_order = [format_education_label(e) for e in edu_df["raw_edu"].tolist()]

    c1, c2 = st.columns(2)
    with c1:
        fig_eb = px.bar(
            edu_df, x="Average Score", y="Education", orientation="h",
            color="Average Score", color_continuous_scale="YlOrRd",
            text_auto=".1f", category_orders={"Education": edu_label_order},
            title="Average Score by Parent's Education",
        )
        fig_eb.update_traces(textposition="outside")
        fig_eb.update_layout(height=400, xaxis_range=[0, 105], coloraxis_showscale=False, yaxis_title="", margin=dict(t=45, b=20))
        st.plotly_chart(fig_eb, width="stretch")

    with c2:
        box_edu = filtered.copy()
        box_edu["Education"] = box_edu["parental_education"].astype(str).map(format_education_label)
        fig_ebox = px.box(
            box_edu, x="Education", y="average_score", color="Education",
            category_orders={"Education": edu_label_order},
            labels={"average_score": "Average Score"},
            title="Score Spread by Parent's Education",
        )
        fig_ebox.update_layout(height=400, showlegend=False, xaxis_tickangle=-25, yaxis_range=[0, 105], xaxis_title="", margin=dict(t=45, b=20))
        st.plotly_chart(fig_ebox, width="stretch")

    st.divider()
    st.subheader("4. Subject Score Distributions & Correlations")
    melted_s = filtered[["math_score", "reading_score", "writing_score"]].melt(
        var_name="Subject", value_name="Score"
    )
    melted_s["Subject"] = melted_s["Subject"].map(SUBJECT_LABELS)

    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(
            melted_s, x="Score", color="Subject", facet_col="Subject", nbins=20,
            color_discrete_map={"Math": "#4C72B0", "Reading": "#55A868", "Writing": "#C44E52"},
            title="Subject Score Histograms",
        )
        fig_hist.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig_hist.update_layout(height=380, showlegend=False, margin=dict(t=55, b=20))
        st.plotly_chart(fig_hist, width="stretch")

    with c2:
        fig_vio = px.violin(
            melted_s, x="Subject", y="Score", color="Subject",
            box=True, points="outliers",
            color_discrete_map={"Math": "#4C72B0", "Reading": "#55A868", "Writing": "#C44E52"},
            title="Subject Score Comparison (Violin Plot)",
        )
        fig_vio.update_traces(spanmode="hard")  # Prevent impossible tails past 0–100
        fig_vio.update_layout(height=380, showlegend=False, yaxis_range=[0, 105], margin=dict(t=55, b=20))
        st.plotly_chart(fig_vio, width="stretch")

    c1, c2, c3 = st.columns([1.2, 1, 0.9])
    with c1:
        cm = stats["corr_matrix"].copy()
        cm.index = ["Study Hours", "Math", "Reading", "Writing"]
        cm.columns = ["Study Hours", "Math", "Reading", "Writing"]
        fig_hm = px.imshow(
            cm, text_auto=".2f", color_continuous_scale="RdYlBu_r",
            zmin=-1, zmax=1, aspect="auto",
            title="Correlation Heatmap (excl. derived Average)",
        )
        fig_hm.update_layout(height=360, margin=dict(t=45, b=20))
        st.plotly_chart(fig_hm, width="stretch")

    with c2:
        prep_df = stats["prep_counts"].reset_index()
        prep_df.columns = ["Status", "Count"]
        prep_df["Label"] = prep_df["Status"].map({"completed": "Completed", "none": "No Prep"}).fillna(prep_df["Status"])
        fig_pie = px.pie(
            prep_df, names="Label", values="Count", hole=0.4,
            color="Label", color_discrete_map={"Completed": "#55A868", "No Prep": "#E8A87C"},
            title="Test Prep Participation",
        )
        fig_pie.update_layout(height=360, margin=dict(t=45, b=20))
        st.plotly_chart(fig_pie, width="stretch")

    with c3:
        lunch_df = stats["lunch_means"].sort_values(ascending=False).reset_index()
        lunch_df.columns = ["Lunch", "Average Score"]
        lunch_df["Lunch"] = lunch_df["Lunch"].str.title()
        fig_lunch = px.bar(
            lunch_df, x="Lunch", y="Average Score", color="Lunch",
            color_discrete_sequence=["#4C72B0", "#DD8452"],
            text_auto=".1f", title="Average Score by Lunch",
        )
        fig_lunch.update_traces(textposition="outside")
        fig_lunch.update_layout(height=360, showlegend=False, yaxis_range=[0, 105], margin=dict(t=45, b=20))
        st.plotly_chart(fig_lunch, width="stretch")

# ------------------------------------------------------------
# TAB 3: SCORE PREDICTOR
# ------------------------------------------------------------
with tab_predict:
    st.subheader("Predict a Student's Average Exam Score")
    if not can_train_ml or model_bundle is None:
        st.warning("At least 20 student records are required to train the prediction model.")
    else:
        col_form, col_out = st.columns([1.05, 1.15])
        with col_form:
            with st.form("predict_form"):
                in_gender = st.selectbox("Gender", ["female", "male"], format_func=lambda v: v.title())
                in_edu = st.selectbox(
                    "Parental Education Level",
                    EDUCATION_ORDER,
                    index=4,
                    format_func=format_education_label,
                )
                in_lunch = st.selectbox("Lunch Type", ["standard", "free/reduced"], format_func=lambda v: v.title())
                in_prep = st.selectbox(
                    "Test Preparation Course",
                    ["completed", "none"],
                    format_func=lambda v: "Completed" if v == "completed" else "None",
                )
                in_hours = st.slider("Study Hours per Week", 1, 20, 15)
                submitted = st.form_submit_button("Predict Score", type="primary", width="stretch")

            pred_score = predict_student_score(
                model_bundle, in_gender, in_edu, in_lunch, in_prep, in_hours
            )
            tier = categorize_performance(pred_score)
            badge_color = TIER_COLORS[tier]

        with col_out:
            st.markdown(
                f"""
                <div class="pred-card">
                    <div style="font-size:0.95rem; opacity:0.8;">Predicted Average Score</div>
                    <div style="font-size:3rem; font-weight:800; line-height:1.15; margin:0.2rem 0;">
                        {pred_score:.1f} <span style="font-size:1.3rem; font-weight:500;">/ 100</span>
                    </div>
                    <span class="tier-badge" style="background:{badge_color};">{tier}</span>
                    <div style="font-size:0.85rem; opacity:0.75; margin-top:0.65rem;">
                        Typical error (Test MAE): ±{model_bundle['mae']:.2f} points
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Factor contribution breakdown relative to intercept
            edu_idx = EDUCATION_ORDER.index(in_edu)
            vals = {
                "gender": 1.0 if in_gender == "male" else 0.0,
                "parental_education": float(edu_idx),
                "lunch": 1.0 if in_lunch == "standard" else 0.0,
                "test_preparation": 1.0 if in_prep == "completed" else 0.0,
                "study_hours_per_week": float(in_hours),
            }
            raw_c = model_bundle["raw_coefs"]
            contrib = pd.DataFrame([
                {
                    "Factor": FEATURE_DISPLAY_NAMES[f],
                    "Input Value": vals[f],
                    "Coefficient": round(float(raw_c[f]), 2),
                    "Point Contribution": round(float(raw_c[f] * vals[f]), 2),
                }
                for f in FEATURE_COLS
            ])
            st.markdown("##### Factor Breakdown (vs. baseline intercept)")
            st.caption(f"Model intercept (baseline score with all encoded features = 0): **{model_bundle['intercept']:.2f}** pts")
            st.dataframe(contrib, hide_index=True, width="stretch")

        # What-If study hours curve
        st.divider()
        hours_grid = list(range(1, 21))
        curve_preds = [
            predict_student_score(model_bundle, in_gender, in_edu, in_lunch, in_prep, h)
            for h in hours_grid
        ]
        fig_whatif = go.Figure()
        fig_whatif.add_trace(
            go.Scatter(
                x=hours_grid, y=curve_preds, mode="lines+markers",
                name="Predicted Score", line=dict(color="#2E86AB", width=3),
            )
        )
        fig_whatif.add_trace(
            go.Scatter(
                x=[in_hours], y=[pred_score], mode="markers",
                name="Your Selection", marker=dict(color="#C44E52", size=14, line=dict(color="white", width=2)),
            )
        )
        fig_whatif.update_layout(
            title="What-If Analysis: Impact of Changing Study Hours (other factors held constant)",
            xaxis_title="Study Hours per Week",
            yaxis_title="Predicted Average Score",
            yaxis_range=[0, 105],
            height=340,
            margin=dict(t=45, b=20),
        )
        st.plotly_chart(fig_whatif, width="stretch")

# ------------------------------------------------------------
# TAB 4: MODEL DIAGNOSTICS & DATA QUALITY
# ------------------------------------------------------------
with tab_model:
    st.subheader("Linear Regression Diagnostics (Full Dataset)")
    if not can_train_ml or model_bundle is None:
        st.warning("Need at least 20 rows to evaluate the regression model.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test R² (Variance Explained)", f"{model_bundle['r2']:.3f}")
        m2.metric("Test MAE", f"{model_bundle['mae']:.2f} pts")
        m3.metric(
            f"{model_bundle['cv_folds']}-Fold CV R²",
            f"{model_bundle['cv_r2_mean']:.3f} ± {model_bundle['cv_r2_std']:.3f}",
        )
        m4.metric("Train R²", f"{model_bundle['train_r2']:.3f}")

        st.caption(
            "Using ordinal encoding for `parental_education` (`0–5`) and intuitive binary flags "
            "(`male=1`, `standard=1`, `completed=1`). On the default synthetic dataset this improves Test R² "
            "from `0.818` (old alphabetical `LabelEncoder`) to `0.885` and cuts MAE from `4.41` to `3.49` pts."
        )

        d1, d2, d3 = st.columns(3)
        with d1:
            fig_ap = px.scatter(
                x=model_bundle["y_test"], y=model_bundle["y_pred"], opacity=0.6,
                labels={"x": "Actual Score", "y": "Predicted Score"},
                title=f"Actual vs Predicted (R² = {model_bundle['r2']:.3f})",
            )
            fig_ap.add_trace(
                go.Scatter(x=[20, 100], y=[20, 100], mode="lines", name="Ideal", line=dict(color="#C44E52", dash="dash"))
            )
            fig_ap.update_layout(height=350, xaxis_range=[20, 102], yaxis_range=[20, 102], margin=dict(t=45, b=20))
            st.plotly_chart(fig_ap, width="stretch")

        with d2:
            fig_res = px.scatter(
                x=model_bundle["y_pred"], y=model_bundle["residuals"], opacity=0.6,
                labels={"x": "Predicted Score", "y": "Residual (Actual − Pred)"},
                title="Residuals vs Predicted",
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color="#C44E52")
            fig_res.update_layout(height=350, margin=dict(t=45, b=20))
            st.plotly_chart(fig_res, width="stretch")

        with d3:
            imp = model_bundle["importance_sorted"]
            imp_df = pd.DataFrame({
                "Feature": [FEATURE_DISPLAY_NAMES[f] for f in imp.index],
                "Std Coef": imp.values,
                "Direction": ["Positive" if v >= 0 else "Negative" for v in imp.values],
            })
            fig_imp = px.bar(
                imp_df, x="Std Coef", y="Feature", orientation="h", color="Direction",
                color_discrete_map={"Positive": "#55A868", "Negative": "#C44E52"},
                text_auto="+.2f",
                title="Standardized Importance (pts / 1 SD)",
            )
            fig_imp.update_traces(textposition="outside")
            fig_imp.update_layout(height=350, showlegend=False, yaxis_title="", margin=dict(t=45, b=20))
            st.plotly_chart(fig_imp, width="stretch")

        if st.checkbox("Compare with Random Forest Regressor (non-linear baseline)"):
            rf_res = fit_random_forest_comparison(sig, df_all)
            cmp_df = pd.DataFrame([
                {"Model": "Linear Regression (ordinal + binary)", "Test R²": round(model_bundle["r2"], 4), "Test MAE": round(model_bundle["mae"], 3)},
                {"Model": "Random Forest (200 trees)", "Test R²": round(rf_res["r2"], 4), "Test MAE": round(rf_res["mae"], 3)},
            ])
            st.dataframe(cmp_df, hide_index=True, width="stretch")
            st.caption("Linear Regression wins on the synthetic dataset because the underlying data-generating formula is linear.")

    st.divider()
    st.subheader("Data Quality & Cleaning Audit")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Rows (Initial → Clean)", f"{audit['initial_rows']} → {audit['final_rows']}")
    a2.metric("Missing Values Fixed", f"{audit['total_missing']}")
    a3.metric("Duplicates Removed", f"{audit['duplicates_removed']}")
    total_ceiling = sum(audit["ceiling_counts"].values())
    a4.metric("Scores Clipped at 100", f"{total_ceiling}")

    audit_cols = pd.DataFrame([
        {
            "Column": col,
            "Dtype": audit["dtypes"].get(col, ""),
            "Missing (before clean)": audit["missing_before"].get(col, 0),
            "At Ceiling (100)": str(audit["ceiling_counts"][col]) if col in audit["ceiling_counts"] else "—",
            "At Floor (0)": str(audit["floor_counts"][col]) if col in audit["floor_counts"] else "—",
        }
        for col in REQUIRED_COLUMNS
    ])
    st.dataframe(audit_cols, hide_index=True, width="stretch")

# ------------------------------------------------------------
# TAB 5: REPORT & STATIC CHARTS
# ------------------------------------------------------------
with tab_report:
    st.subheader("Generated Findings Report")
    if model_bundle is not None:
        report_text = build_report_text(df_all, compute_summary_stats(df_all), model_bundle, is_synthetic=is_synthetic)
        st.download_button(
            "Download Report (.txt)",
            data=report_text.encode("utf-8"),
            file_name="student_performance_report.txt",
            mime="text/plain",
        )
        st.code(report_text, language="text")
    else:
        st.info("Upload at least 20 rows to generate the full report including ML evaluation.")

    st.divider()
    st.subheader("Project Flowchart")
    if FLOWCHART_PATH.exists():
        svg_bytes = FLOWCHART_PATH.read_text(encoding="utf-8")
        st.image(svg_bytes, width=680)
    else:
        st.caption("Flowchart SVG not found.")

    st.divider()
    st.subheader("Saved Matplotlib / Seaborn Charts (`charts/`)")
    if CHARTS_DIR.exists():
        pngs = sorted(CHARTS_DIR.glob("*.png"))
        if pngs:
            for i in range(0, len(pngs), 2):
                cols = st.columns(2)
                for col, path in zip(cols, pngs[i : i + 2]):
                    col.image(str(path), caption=path.name, width="stretch")
        else:
            st.caption("No PNGs in charts/. Run `python student_performance_analysis.py` to generate them.")
    else:
        st.caption("`charts/` directory not found. Run `python student_performance_analysis.py` to generate static charts.")
