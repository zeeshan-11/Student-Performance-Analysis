#!/usr/bin/env python3
"""
Student Performance Analysis (EDA & ML Project)
================================================
A clean, modular, beginner-friendly data science pipeline using
Pandas, NumPy, Matplotlib, Seaborn, and Scikit-Learn.

Key fixes & improvements:
  - Proper ordinal encoding for parental_education (0-5) and intuitive
    binary encoding (male=1, standard=1, completed=1)
  - Standardized feature importance (apples-to-apples comparison)
  - 5-fold cross-validation + residual diagnostics
  - Dynamic labels derived from DataFrame indexes (no hardcoded inversion)
  - Pandas 3.x safe cleaning (no inplace chained assignment)
  - UTF-8 report export + prominent synthetic-data disclaimer
  - Reusable functions importable by the Streamlit web app (no side effects)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Safe non-interactive backend for scripts & web servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

# ============================================================
# CONSTANTS & CONFIGURATION
# ============================================================

OUTPUT_DIR = "charts"
DEFAULT_CSV_PATH = "student_performance.csv"
DEFAULT_REPORT_PATH = "student_performance_report.txt"

EDUCATION_ORDER = [
    "some high school",
    "high school",
    "some college",
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]

EDU_DISPLAY_LABELS = {
    "some high school": "Some High School",
    "high school": "High School",
    "some college": "Some College",
    "associate's degree": "Associate's Degree",
    "bachelor's degree": "Bachelor's Degree",
    "master's degree": "Master's Degree",
}

EDU_SHORT_LABELS = {
    "some high school": "Some\nHigh School",
    "high school": "High\nSchool",
    "some college": "Some\nCollege",
    "associate's degree": "Associate's\nDegree",
    "bachelor's degree": "Bachelor's\nDegree",
    "master's degree": "Master's\nDegree",
}

PERF_ORDER = ["Excellent", "Good", "Average", "Needs Improvement"]

REQUIRED_COLUMNS = [
    "gender",
    "parental_education",
    "lunch",
    "test_preparation",
    "study_hours_per_week",
    "math_score",
    "reading_score",
    "writing_score",
]

FEATURE_COLS = [
    "gender",
    "parental_education",
    "lunch",
    "test_preparation",
    "study_hours_per_week",
]

FEATURE_DISPLAY_NAMES = {
    "gender": "Gender (Male = 1)",
    "parental_education": "Parental Education (0–5)",
    "lunch": "Lunch (Standard = 1)",
    "test_preparation": "Test Prep (Completed = 1)",
    "study_hours_per_week": "Study Hours / Week",
}


def configure_plot_style() -> None:
    """Apply consistent visual theme for Matplotlib/Seaborn charts."""
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["axes.titleweight"] = "bold"


# ============================================================
# STEP 1: DATA GENERATION & LOADING
# ============================================================

def generate_synthetic_dataset(n_students: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible synthetic student performance dataset.

    NOTE: Scores are generated from an additive linear formula plus Gaussian
    noise and clipped to [0, 100]. Patterns discovered in this dataset reflect
    those synthetic assumptions rather than empirical school data.
    """
    rng = np.random.default_rng(seed)

    gender = rng.choice(["male", "female"], size=n_students, p=[0.48, 0.52])
    education_probs = [0.12, 0.22, 0.25, 0.20, 0.13, 0.08]
    parental_education = rng.choice(
        EDUCATION_ORDER, size=n_students, p=education_probs
    )
    study_hours = rng.integers(1, 21, size=n_students)
    lunch = rng.choice(["standard", "free/reduced"], size=n_students, p=[0.65, 0.35])
    test_prep = rng.choice(["completed", "none"], size=n_students, p=[0.36, 0.64])

    edu_bonus = {
        "some high school": -5,
        "high school": -2,
        "some college": 0,
        "associate's degree": 3,
        "bachelor's degree": 6,
        "master's degree": 10,
    }

    base_score = 40 + (study_hours * 2.0)
    edu_effect = np.array([edu_bonus[e] for e in parental_education])
    lunch_effect = np.where(lunch == "standard", 5, -3)
    prep_effect = np.where(test_prep == "completed", 7, 0)

    gender_math = np.where(gender == "male", 3, -1)
    math_score = np.clip(
        base_score + edu_effect + lunch_effect + prep_effect + gender_math
        + rng.normal(0, 8, n_students),
        0, 100,
    ).astype(int)

    gender_read = np.where(gender == "female", 5, -2)
    reading_score = np.clip(
        base_score + edu_effect + lunch_effect + prep_effect + gender_read
        + rng.normal(0, 7, n_students),
        0, 100,
    ).astype(int)

    gender_write = np.where(gender == "female", 6, -3)
    writing_score = np.clip(
        base_score + edu_effect + lunch_effect + prep_effect + gender_write
        + rng.normal(0, 7, n_students),
        0, 100,
    ).astype(int)

    return pd.DataFrame({
        "gender": gender,
        "parental_education": parental_education,
        "lunch": lunch,
        "test_preparation": test_prep,
        "study_hours_per_week": study_hours,
        "math_score": math_score,
        "reading_score": reading_score,
        "writing_score": writing_score,
    })


def load_or_create_dataset(
    csv_path: str | Path = DEFAULT_CSV_PATH,
    regenerate: bool = False,
) -> tuple[pd.DataFrame, bool]:
    """Load existing CSV if present; otherwise create the synthetic dataset.

    Returns (dataframe, created_new).
    """
    path = Path(csv_path)
    if path.exists() and not regenerate:
        return pd.read_csv(path), False

    df = generate_synthetic_dataset(n_students=1000, seed=42)
    df.to_csv(path, index=False, encoding="utf-8")
    return df, True


# ============================================================
# STEP 2: DATA CLEANING & FEATURE ENGINEERING
# ============================================================

def format_education_label(value: str) -> str:
    """Return human-friendly label without '.title()' apostrophe bugs."""
    key = str(value).strip().lower()
    return EDU_DISPLAY_LABELS.get(key, str(value).strip())


def categorize_performance(avg: float) -> str:
    """Categorize student performance based on average exam score."""
    if avg >= 80:
        return "Excellent"
    if avg >= 65:
        return "Good"
    if avg >= 50:
        return "Average"
    return "Needs Improvement"


def clean_and_engineer(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, clean, and engineer features without mutating caller data.

    Returns (cleaned_df, audit_dict).
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {', '.join(missing_cols)}")

    df = raw_df[REQUIRED_COLUMNS].copy()
    initial_rows = len(df)

    # Normalize text categories to lowercase stripped strings
    cat_cols = ["gender", "parental_education", "lunch", "test_preparation"]
    for col in cat_cols:
        df[col] = df[col].astype("string").str.strip().str.lower()

    # Coerce numeric columns cleanly
    num_cols = ["study_hours_per_week", "math_score", "reading_score", "writing_score"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}
    total_missing = sum(missing_before.values())

    # Impute missing values safely (avoids pandas chained-assignment warnings)
    for col in num_cols:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(0 if pd.isna(median_val) else median_val)

    for col in cat_cols:
        if df[col].isna().any():
            mode_series = df[col].dropna().mode()
            fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "unknown"
            df[col] = df[col].fillna(fill_val)

    # Clip scores to valid [0, 100] range and track how many sit at ceiling/floor
    score_cols = ["math_score", "reading_score", "writing_score"]
    for col in score_cols:
        df[col] = df[col].clip(0, 100)

    ceiling_counts = {col: int((df[col] == 100).sum()) for col in score_cols}
    floor_counts = {col: int((df[col] == 0).sum()) for col in score_cols}

    # Remove duplicate rows
    duplicates_removed = int(df.duplicated().sum())
    if duplicates_removed > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Keep numeric types tidy
    df["study_hours_per_week"] = df["study_hours_per_week"].clip(lower=0)
    for col in score_cols:
        df[col] = df[col].round().astype(int)

    # Convert parental_education to ordered Categorical for consistent charts
    observed_extra = [
        v for v in df["parental_education"].dropna().unique().tolist()
        if v not in EDUCATION_ORDER
    ]
    edu_categories = EDUCATION_ORDER + sorted(observed_extra)
    df["parental_education"] = pd.Categorical(
        df["parental_education"].astype(str),
        categories=edu_categories,
        ordered=True,
    )

    # Ensure string columns stay plain object/string types (no StringArray quirks)
    for col in ["gender", "lunch", "test_preparation"]:
        df[col] = df[col].astype(str)

    # Feature engineering
    df["average_score"] = (
        (df["math_score"] + df["reading_score"] + df["writing_score"]) / 3.0
    ).round(1)
    df["performance"] = df["average_score"].apply(categorize_performance)

    audit = {
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "missing_before": missing_before,
        "total_missing": total_missing,
        "duplicates_removed": duplicates_removed,
        "ceiling_counts": ceiling_counts,
        "floor_counts": floor_counts,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
    return df, audit


# ============================================================
# STEP 3: SUMMARY STATISTICS
# ============================================================

def compute_summary_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core EDA metrics using safe label-based indexing."""
    corr_study_avg = float(df["study_hours_per_week"].corr(df["average_score"]))

    study_bins = pd.cut(
        df["study_hours_per_week"],
        bins=[-0.01, 5, 10, 15, float("inf")],
        labels=["1-5 hrs", "6-10 hrs", "11-15 hrs", "16-20+ hrs"],
    )
    bin_means = (
        df.groupby(study_bins, observed=False)["average_score"]
        .mean()
        .dropna()
        .round(1)
    )

    gender_means = (
        df.groupby("gender")[["math_score", "reading_score", "writing_score", "average_score"]]
        .mean()
        .round(1)
    )

    edu_means = (
        df.groupby("parental_education", observed=True)["average_score"]
        .mean()
        .dropna()
        .round(1)
    )

    prep_counts = df["test_preparation"].value_counts()
    prep_completed_pct = float(prep_counts.get("completed", 0) / len(df) * 100) if len(df) else 0.0
    prep_means = (
        df.groupby("test_preparation")[["math_score", "reading_score", "writing_score", "average_score"]]
        .mean()
        .round(1)
    )

    lunch_means = df.groupby("lunch")["average_score"].mean().round(1)
    perf_counts = df["performance"].value_counts().reindex(PERF_ORDER, fill_value=0)
    subject_stats = df[["math_score", "reading_score", "writing_score"]].describe().round(1)
    corr_matrix = df[
        ["study_hours_per_week", "math_score", "reading_score", "writing_score"]
    ].corr().round(2)

    return {
        "n_students": len(df),
        "n_columns": len(df.columns),
        "corr_study_avg": corr_study_avg,
        "study_bin_means": bin_means,
        "gender_means": gender_means,
        "edu_means": edu_means,
        "prep_counts": prep_counts,
        "prep_completed_pct": prep_completed_pct,
        "prep_means": prep_means,
        "lunch_means": lunch_means,
        "perf_counts": perf_counts,
        "subject_stats": subject_stats,
        "corr_matrix": corr_matrix,
    }


# ============================================================
# STEP 4: MACHINE LEARNING (PROPER ENCODING + DIAGNOSTICS)
# ============================================================

def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode features using ordinal education order and intuitive binary flags.

    Encoding map:
      - gender:               male = 1, female = 0
      - parental_education:   some high school = 0 ... master's degree = 5
      - lunch:                standard = 1, free/reduced = 0
      - test_preparation:     completed = 1, none = 0
      - study_hours_per_week: numeric (unchanged)
    """
    edu_map = {level: idx for idx, level in enumerate(EDUCATION_ORDER)}
    encoded = pd.DataFrame(index=df.index)
    encoded["gender"] = (df["gender"].astype(str).str.lower() == "male").astype(float)
    encoded["parental_education"] = (
        df["parental_education"].astype(str).str.lower().map(edu_map)
    )
    # Fallback for any unseen custom CSV label
    if encoded["parental_education"].isna().any():
        encoded["parental_education"] = encoded["parental_education"].fillna(
            encoded["parental_education"].median()
            if not encoded["parental_education"].dropna().empty
            else 0.0
        )
    encoded["lunch"] = (df["lunch"].astype(str).str.lower() == "standard").astype(float)
    encoded["test_preparation"] = (
        df["test_preparation"].astype(str).str.lower() == "completed"
    ).astype(float)
    encoded["study_hours_per_week"] = pd.to_numeric(
        df["study_hours_per_week"], errors="coerce"
    ).fillna(0.0)
    return encoded[FEATURE_COLS]


def train_and_evaluate_model(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Linear Regression with proper encoding, CV metrics, and diagnostics."""
    X = encode_features(df)
    y = df["average_score"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    residuals = y_test - y_test_pred

    # Standardized model for apples-to-apples feature importance
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    std_model = LinearRegression()
    std_model.fit(X_train_scaled, y_train)

    raw_coefs = pd.Series(model.coef_, index=FEATURE_COLS)
    std_coefs = pd.Series(std_model.coef_, index=FEATURE_COLS)
    importance = std_coefs.reindex(std_coefs.abs().sort_values(ascending=True).index)

    # 5-fold cross-validation on full dataset (safe fallback for tiny CSVs)
    n_splits = min(5, max(2, len(df) // 10)) if len(df) >= 20 else 0
    if n_splits >= 2:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        cv_r2_scores = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2")
        cv_mae_scores = -cross_val_score(
            LinearRegression(), X, y, cv=cv, scoring="neg_mean_absolute_error"
        )
        cv_r2_mean, cv_r2_std = float(cv_r2_scores.mean()), float(cv_r2_scores.std())
        cv_mae_mean = float(cv_mae_scores.mean())
    else:
        cv_r2_mean, cv_r2_std, cv_mae_mean = float("nan"), float("nan"), float("nan")

    top_feature = str(std_coefs.abs().idxmax())

    return {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "train_r2": float(r2_score(y_train, y_train_pred)),
        "train_mae": float(mean_absolute_error(y_train, y_train_pred)),
        "r2": float(r2_score(y_test, y_test_pred)),
        "mae": float(mean_absolute_error(y_test, y_test_pred)),
        "cv_folds": n_splits,
        "cv_r2_mean": cv_r2_mean,
        "cv_r2_std": cv_r2_std,
        "cv_mae_mean": cv_mae_mean,
        "raw_coefs": raw_coefs,
        "std_coefs": std_coefs,
        "importance_sorted": importance,
        "top_feature": top_feature,
        "intercept": float(model.intercept_),
        "y_test": y_test.reset_index(drop=True),
        "y_pred": pd.Series(y_test_pred),
        "residuals": pd.Series(residuals.to_numpy()),
    }


def predict_student_score(
    model_bundle: dict[str, Any],
    gender: str,
    parental_education: str,
    lunch: str,
    test_preparation: str,
    study_hours_per_week: float,
) -> float:
    """Predict average exam score (clipped to 0-100) for a single student."""
    edu_map = {level: idx for idx, level in enumerate(EDUCATION_ORDER)}
    edu_val = edu_map.get(parental_education.strip().lower(), 2)
    sample = pd.DataFrame([{
        "gender": 1.0 if gender.strip().lower() == "male" else 0.0,
        "parental_education": float(edu_val),
        "lunch": 1.0 if lunch.strip().lower() == "standard" else 0.0,
        "test_preparation": 1.0 if test_preparation.strip().lower() == "completed" else 0.0,
        "study_hours_per_week": float(study_hours_per_week),
    }])[FEATURE_COLS]
    raw_pred = float(model_bundle["model"].predict(sample)[0])
    return float(np.clip(raw_pred, 0.0, 100.0))


# ============================================================
# STEP 5: VISUALIZATION GENERATION (10 CHARTS)
# ============================================================

def generate_all_charts(
    df: pd.DataFrame,
    stats: dict[str, Any],
    model_bundle: dict[str, Any],
    output_dir: str | Path = OUTPUT_DIR,
) -> list[str]:
    """Generate and save all 10 publication-quality PNG charts."""
    configure_plot_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def _save(fig: plt.Figure, filename: str) -> None:
        filepath = out / filename
        fig.tight_layout()
        fig.savefig(filepath, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(filepath))

    # --- CHART 01: Study Hours vs Average Score ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    corr = stats["corr_study_avg"]
    axes[0].scatter(
        df["study_hours_per_week"], df["average_score"],
        alpha=0.35, color="#4C72B0", edgecolors="white", linewidth=0.5, s=40,
    )
    z = np.polyfit(df["study_hours_per_week"], df["average_score"], 1)
    x_line = np.linspace(df["study_hours_per_week"].min(), df["study_hours_per_week"].max(), 100)
    axes[0].plot(x_line, np.poly1d(z)(x_line), color="#C44E52", linewidth=2.5, label=f"Trend (r = {corr:.2f})")
    axes[0].set_xlabel("Study Hours Per Week", fontsize=12)
    axes[0].set_ylabel("Average Score", fontsize=12)
    axes[0].set_title("Study Hours vs Average Score", fontsize=14)
    axes[0].legend(fontsize=11)

    bin_means = stats["study_bin_means"]
    colors = ["#E8A87C", "#85CDCA", "#4C72B0", "#C44E52"][: len(bin_means)]
    bars = axes[1].bar(bin_means.index.astype(str), bin_means.values, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, bin_means.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                     f"{val:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Study Hours Group", fontsize=12)
    axes[1].set_ylabel("Average Score", fontsize=12)
    axes[1].set_title("Average Score by Study Hours Group", fontsize=14)
    axes[1].set_ylim(0, 100)
    _save(fig, "01_study_hours_vs_scores.png")

    # --- CHART 02: Gender Performance Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    gender_means = stats["gender_means"]
    subjects = ["Math", "Reading", "Writing"]
    subj_cols = ["math_score", "reading_score", "writing_score"]
    x = np.arange(len(subjects))
    palette = {"male": "#4C72B0", "female": "#DD8452"}
    genders = list(gender_means.index)
    width = 0.7 / max(1, len(genders))
    for i, g in enumerate(genders):
        offset = (i - (len(genders) - 1) / 2) * width
        vals = gender_means.loc[g, subj_cols].values
        bars = axes[0].bar(
            x + offset, vals, width, label=g.title(),
            color=palette.get(g, "#55A868"), edgecolor="white",
        )
        for bar in bars:
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                         f"{bar.get_height():.1f}", ha="center", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Average Score", fontsize=12)
    axes[0].set_title("Subject Scores by Gender", fontsize=14)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(subjects)
    axes[0].legend(fontsize=11)
    axes[0].set_ylim(0, 100)

    melted = df.melt(id_vars="gender", value_vars=subj_cols, var_name="Subject", value_name="Score")
    melted["Subject"] = melted["Subject"].map({
        "math_score": "Math", "reading_score": "Reading", "writing_score": "Writing"
    })
    sns.boxplot(data=melted, x="Subject", y="Score", hue="gender", palette=palette, ax=axes[1])
    axes[1].set_title("Score Distribution by Gender", fontsize=14)
    axes[1].set_ylabel("Score", fontsize=12)
    axes[1].legend(title="Gender", fontsize=10)
    _save(fig, "02_gender_analysis.png")

    # --- CHART 03: Parental Education Impact ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    edu_means = stats["edu_means"]
    edu_keys = list(edu_means.index)
    colors_edu = sns.color_palette("YlOrRd", n_colors=max(1, len(edu_keys)))
    bars = axes[0].barh(range(len(edu_keys)), edu_means.values, color=colors_edu, edgecolor="white")
    axes[0].set_yticks(range(len(edu_keys)))
    axes[0].set_yticklabels([format_education_label(e) for e in edu_keys], fontsize=10)
    axes[0].set_xlabel("Average Score", fontsize=12)
    axes[0].set_title("Student Score by Parent's Education", fontsize=14)
    axes[0].set_xlim(0, 100)
    for i, val in enumerate(edu_means.values):
        axes[0].text(val + 0.8, i, f"{val:.1f}", va="center", fontweight="bold", fontsize=10)

    sns.boxplot(
        data=df, x="parental_education", y="average_score",
        hue="parental_education", legend=False,
        palette="YlOrRd", order=edu_keys, ax=axes[1],
    )
    axes[1].set_xticks(range(len(edu_keys)))
    axes[1].set_xticklabels(
        [EDU_SHORT_LABELS.get(str(e).lower(), format_education_label(e)) for e in edu_keys],
        fontsize=9,
    )
    axes[1].set_xlabel("Parent's Education Level", fontsize=12)
    axes[1].set_ylabel("Average Score", fontsize=12)
    axes[1].set_title("Score Distribution by Parental Education", fontsize=14)
    _save(fig, "03_parental_education_impact.png")

    # --- CHART 04: Subject Histograms ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    subjects_data = [
        ("math_score", "Math", "#4C72B0"),
        ("reading_score", "Reading", "#55A868"),
        ("writing_score", "Writing", "#C44E52"),
    ]
    for ax, (col, name, color) in zip(axes, subjects_data):
        ax.hist(df[col], bins=20, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(df[col].mean(), color="black", linestyle="--", linewidth=2,
                   label=f"Mean: {df[col].mean():.1f}")
        ax.set_xlabel("Score", fontsize=12)
        ax.set_title(f"{name} Score Distribution", fontsize=14)
        ax.legend(fontsize=10)
    axes[0].set_ylabel("Number of Students", fontsize=12)
    fig.suptitle("How Scores Are Distributed Across Subjects", fontsize=16, y=1.02)
    _save(fig, "04_subject_histograms.png")

    # --- CHART 05: Subject Violin Plot (cut=0 prevents impossible >100 tails) ---
    fig, ax = plt.subplots(figsize=(10, 6))
    melted_all = df[subj_cols].melt(var_name="Subject", value_name="Score")
    melted_all["Subject"] = melted_all["Subject"].map({
        "math_score": "Math", "reading_score": "Reading", "writing_score": "Writing"
    })
    sns.violinplot(
        data=melted_all, x="Subject", y="Score",
        hue="Subject", legend=False,
        palette=["#4C72B0", "#55A868", "#C44E52"],
        inner="box", cut=0, ax=ax,
    )
    ax.set_ylim(0, 105)
    ax.set_title("Score Distribution Comparison (Violin Plot)", fontsize=14)
    ax.set_ylabel("Score", fontsize=12)
    _save(fig, "05_subject_violin.png")

    # --- CHART 06: Correlation Heatmap (raw numeric vars; excludes circular average) ---
    corr_matrix = stats["corr_matrix"]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix, annot=True, fmt=".2f", cmap="RdYlBu_r",
        center=0, vmin=-1, vmax=1, mask=mask,
        square=True, linewidths=1, linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "Pearson r"}, ax=ax,
    )
    labels = ["Study Hours", "Math", "Reading", "Writing"]
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=11)
    ax.set_yticklabels(labels, rotation=0, fontsize=11)
    ax.set_title("Correlation Heatmap\n(Excludes derived Average Score)", fontsize=14)
    _save(fig, "06_correlation_heatmap.png")

    # --- CHART 07: Test Prep Impact (dynamic labels from index) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    prep_counts = stats["prep_counts"]
    prep_label_map = {"completed": "Completed", "none": "No Prep"}
    prep_color_map = {"completed": "#55A868", "none": "#E8A87C"}
    pie_labels = [prep_label_map.get(k, k.title()) for k in prep_counts.index]
    pie_colors = [prep_color_map.get(k, "#4C72B0") for k in prep_counts.index]
    axes[0].pie(
        prep_counts.values, labels=pie_labels, autopct="%1.1f%%",
        colors=pie_colors, startangle=90,
        textprops={"fontsize": 12},
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    axes[0].set_title("Test Prep Course Participation", fontsize=14)

    prep_means = stats["prep_means"][subj_cols]
    prep_means.plot(
        kind="bar", ax=axes[1],
        color=["#4C72B0", "#55A868", "#C44E52"], edgecolor="white", linewidth=1.5,
    )
    axes[1].set_title("Scores: Prep Course vs No Prep", fontsize=14)
    axes[1].set_xlabel("")
    axes[1].set_xticklabels([prep_label_map.get(k, k.title()) for k in prep_means.index], rotation=0, fontsize=11)
    axes[1].set_ylabel("Average Score", fontsize=12)
    axes[1].legend(["Math", "Reading", "Writing"], fontsize=10)
    axes[1].set_ylim(0, 100)
    _save(fig, "07_test_prep_impact.png")

    # --- CHART 08: Performance Categories ---
    fig, ax = plt.subplots(figsize=(8, 6))
    perf_counts = stats["perf_counts"]
    perf_colors = {
        "Excellent": "#2E86AB",
        "Good": "#55A868",
        "Average": "#F6AE2D",
        "Needs Improvement": "#C44E52",
    }
    bars = ax.bar(
        perf_counts.index, perf_counts.values,
        color=[perf_colors[p] for p in perf_counts.index],
        edgecolor="white", linewidth=2,
    )
    total = max(1, len(df))
    for bar, val in zip(bars, perf_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(perf_counts.values) * 0.015,
                f"{int(val)}\n({val / total * 100:.1f}%)", ha="center", fontweight="bold", fontsize=11)
    ax.set_title("Student Performance Categories", fontsize=14)
    ax.set_ylabel("Number of Students", fontsize=12)
    ax.set_ylim(0, max(1, perf_counts.values.max()) * 1.2)
    _save(fig, "08_performance_categories.png")

    # --- CHART 09: Lunch Type Impact ---
    fig, ax = plt.subplots(figsize=(8, 5))
    lunch_means = stats["lunch_means"].sort_values(ascending=False)
    lunch_colors = ["#4C72B0", "#DD8452"][: len(lunch_means)]
    bars = ax.bar(lunch_means.index.str.title(), lunch_means.values,
                  color=lunch_colors, edgecolor="white", linewidth=2, width=0.5)
    for bar, val in zip(bars, lunch_means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{val:.1f}", ha="center", fontweight="bold", fontsize=12)
    ax.set_title("Average Score by Lunch Type", fontsize=14)
    ax.set_ylabel("Average Score", fontsize=12)
    ax.set_ylim(0, 100)
    _save(fig, "09_lunch_impact.png")

    # --- CHART 10: ML Model Results (Actual vs Predicted, Residuals, Standardized Importance) ---
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))

    y_test = model_bundle["y_test"]
    y_pred = model_bundle["y_pred"]
    residuals = model_bundle["residuals"]
    r2 = model_bundle["r2"]
    mae = model_bundle["mae"]

    # Panel 1: Actual vs Predicted
    axes[0].scatter(y_test, y_pred, alpha=0.45, color="#4C72B0", edgecolors="white", s=40)
    axes[0].plot([0, 100], [0, 100], "r--", linewidth=2, label="Perfect prediction")
    axes[0].set_xlabel("Actual Average Score", fontsize=11)
    axes[0].set_ylabel("Predicted Average Score", fontsize=11)
    axes[0].set_title(f"Actual vs Predicted\n(Test R² = {r2:.3f}, MAE = {mae:.2f})", fontsize=13)
    axes[0].legend(fontsize=10)
    axes[0].set_xlim(20, 100)
    axes[0].set_ylim(20, 100)

    # Panel 2: Residual Plot
    axes[1].scatter(y_pred, residuals, alpha=0.45, color="#DD8452", edgecolors="white", s=40)
    axes[1].axhline(0, color="#C44E52", linestyle="--", linewidth=2)
    axes[1].set_xlabel("Predicted Average Score", fontsize=11)
    axes[1].set_ylabel("Residual (Actual - Predicted)", fontsize=11)
    axes[1].set_title("Residual Diagnostics\n(Should center randomly around 0)", fontsize=13)

    # Panel 3: Standardized Feature Importance
    imp = model_bundle["importance_sorted"]
    colors_imp = ["#55A868" if v > 0 else "#C44E52" for v in imp.values]
    axes[2].barh(range(len(imp)), imp.values, color=colors_imp, edgecolor="white", linewidth=1.5)
    axes[2].set_yticks(range(len(imp)))
    axes[2].set_yticklabels([FEATURE_DISPLAY_NAMES.get(f, f) for f in imp.index], fontsize=10)
    axes[2].axvline(0, color="gray", linewidth=1)
    axes[2].set_xlabel("Standardized Coef. (pts per 1 SD)", fontsize=11)
    axes[2].set_title("Standardized Feature Importance\n(Apples-to-apples scale)", fontsize=13)
    for i, val in enumerate(imp.values):
        ha = "left" if val >= 0 else "right"
        offset = 0.25 if val >= 0 else -0.25
        axes[2].text(val + offset, i, f"{val:+.2f}", va="center", ha=ha, fontsize=9, fontweight="bold")
    x_pad = max(1.5, float(imp.abs().max()) * 0.2)
    axes[2].set_xlim(min(-1.0, float(imp.min()) - x_pad), float(imp.max()) + x_pad)

    _save(fig, "10_ml_model_results.png")
    return saved


# ============================================================
# STEP 6: TEXT REPORT GENERATION (UTF-8 SAFE)
# ============================================================

def build_report_text(
    df: pd.DataFrame,
    stats: dict[str, Any],
    model_bundle: dict[str, Any],
    is_synthetic: bool = True,
) -> str:
    """Build a structured, accurate plain-text report from computed metrics."""
    bin_means = stats["study_bin_means"]
    low_bin_label, low_bin_val = str(bin_means.index[0]), float(bin_means.iloc[0])
    high_bin_label, high_bin_val = str(bin_means.index[-1]), float(bin_means.iloc[-1])

    gm = stats["gender_means"]
    edu = stats["edu_means"]
    lunch = stats["lunch_means"]

    # Safely look up education endpoints by semantic label
    low_edu_key = "some high school" if "some high school" in edu.index else edu.index[0]
    high_edu_key = "master's degree" if "master's degree" in edu.index else edu.index[-1]

    # Safely look up lunch values by label
    std_lunch = lunch.get("standard", float("nan"))
    free_lunch = lunch.get("free/reduced", float("nan"))

    cv_line = (
        f"   • {model_bundle['cv_folds']}-Fold CV R²: {model_bundle['cv_r2_mean']:.3f} "
        f"(± {model_bundle['cv_r2_std']:.3f}), CV MAE: {model_bundle['cv_mae_mean']:.2f} pts"
        if model_bundle["cv_folds"] >= 2
        else "   • Cross-validation: skipped (dataset too small)"
    )

    data_note = (
        "NOTE: This report uses a SYNTHETIC dataset generated from an additive linear\n"
        "formula with random noise and [0, 100] clipping. Patterns below reflect the\n"
        "simulated data-generating rules, not empirical school records."
        if is_synthetic
        else "NOTE: This report was generated from a user-supplied CSV dataset."
    )

    top_feat_name = FEATURE_DISPLAY_NAMES.get(model_bundle["top_feature"], model_bundle["top_feature"])

    gender_lines = []
    if "male" in gm.index and "female" in gm.index:
        gender_lines = [
            f"   • Math:    Male {gm.loc['male', 'math_score']:.1f} vs Female {gm.loc['female', 'math_score']:.1f}",
            f"   • Reading: Female {gm.loc['female', 'reading_score']:.1f} vs Male {gm.loc['male', 'reading_score']:.1f}",
            f"   • Writing: Female {gm.loc['female', 'writing_score']:.1f} vs Male {gm.loc['male', 'writing_score']:.1f}",
        ]
    else:
        for g in gm.index:
            gender_lines.append(f"   • {g.title()}: avg {gm.loc[g, 'average_score']:.1f}")

    raw_c = model_bundle["raw_coefs"]
    std_c = model_bundle["std_coefs"]

    return (
        "==============================================================\n"
        "                 STUDENT PERFORMANCE REPORT\n"
        "==============================================================\n\n"
        f"{data_note}\n\n"
        "DATASET OVERVIEW\n"
        f"   • Total students analyzed: {stats['n_students']}\n"
        f"   • Columns (incl. engineered): {stats['n_columns']}\n"
        "   • Score range: 0 to 100 across Math, Reading, and Writing\n\n"
        "KEY FINDING 1 — Study Time\n"
        f"   • Correlation between study hours and average score: r = {stats['corr_study_avg']:.3f}\n"
        f"   • {high_bin_label}: avg {high_bin_val:.1f} vs {low_bin_label}: avg {low_bin_val:.1f}\n"
        f"   • Difference: {high_bin_val - low_bin_val:.1f} points\n\n"
        "KEY FINDING 2 — Gender Comparison\n"
        + "\n".join(gender_lines) + "\n\n"
        "KEY FINDING 3 — Parental Education\n"
        f"   • {format_education_label(str(high_edu_key))}: avg {edu.loc[high_edu_key]:.1f}\n"
        f"   • {format_education_label(str(low_edu_key))}: avg {edu.loc[low_edu_key]:.1f}\n"
        f"   • Gap: {edu.loc[high_edu_key] - edu.loc[low_edu_key]:.1f} points\n\n"
        "KEY FINDING 4 — Test Preparation\n"
        f"   • Completion rate: {stats['prep_completed_pct']:.1f}% of students\n"
        + (
            f"   • Average score: Completed {stats['prep_means'].loc['completed', 'average_score']:.1f} "
            f"vs None {stats['prep_means'].loc['none', 'average_score']:.1f}\n\n"
            if "completed" in stats["prep_means"].index and "none" in stats["prep_means"].index
            else "\n"
        )
        + "KEY FINDING 5 — Lunch Type (Socioeconomic Proxy)\n"
        f"   • Standard lunch: avg {std_lunch:.1f}\n"
        f"   • Free/reduced lunch: avg {free_lunch:.1f}\n\n"
        "ML MODEL RESULTS (Linear Regression — Ordinal + Binary Encoding)\n"
        f"   • Train R²: {model_bundle['train_r2']:.3f} | Train MAE: {model_bundle['train_mae']:.2f} pts\n"
        f"   • Test  R²: {model_bundle['r2']:.3f} ({model_bundle['r2'] * 100:.1f}% variance explained) "
        f"| Test MAE: {model_bundle['mae']:.2f} pts\n"
        f"{cv_line}\n"
        f"   • Top predictor (by standardized coef.): {top_feat_name}\n"
        "   • Coefficients (raw | standardized pts per 1 SD):\n"
        + "\n".join(
            f"     - {FEATURE_DISPLAY_NAMES[f]:<28} {raw_c[f]:+6.2f}  |  {std_c[f]:+6.2f}"
            for f in FEATURE_COLS
        )
        + "\n\n"
        "==============================================================\n"
    )


# ============================================================
# CLI ENTRY POINT
# ============================================================

def main(regenerate_data: bool = False) -> None:
    """Run the full EDA, chart generation, ML training, and report pipeline."""
    print("=" * 60)
    print("STUDENT PERFORMANCE ANALYSIS PIPELINE")
    print("=" * 60)

    raw_df, created = load_or_create_dataset(DEFAULT_CSV_PATH, regenerate=regenerate_data)
    source_msg = "Generated new synthetic dataset" if created else "Loaded existing dataset"
    print(f"[1/5] {source_msg}: {DEFAULT_CSV_PATH} ({len(raw_df)} rows)")

    df, audit = clean_and_engineer(raw_df)
    print(
        f"[2/5] Cleaned data: {audit['total_missing']} missing fixed, "
        f"{audit['duplicates_removed']} duplicates removed, "
        f"ceiling(100) hits={audit['ceiling_counts']}"
    )

    stats = compute_summary_stats(df)
    print(
        f"[3/5] Computed summary stats "
        f"(study-score r={stats['corr_study_avg']:.3f}, "
        f"test prep={stats['prep_completed_pct']:.1f}%)"
    )

    model_bundle = train_and_evaluate_model(df)
    print(
        f"[4/5] Trained Linear Regression: "
        f"Test R²={model_bundle['r2']:.3f} (variance explained), "
        f"Test MAE={model_bundle['mae']:.2f} pts, "
        f"CV R²={model_bundle['cv_r2_mean']:.3f}"
    )

    saved_charts = generate_all_charts(df, stats, model_bundle, OUTPUT_DIR)
    print(f"      Saved {len(saved_charts)} charts to {OUTPUT_DIR}/")

    sample_pred = predict_student_score(
        model_bundle,
        gender="female",
        parental_education="bachelor's degree",
        lunch="standard",
        test_preparation="completed",
        study_hours_per_week=15,
    )
    print(f"      Sample prediction (female, bachelor's, standard, prep, 15h): {sample_pred:.1f}/100")

    report = build_report_text(df, stats, model_bundle, is_synthetic=True)
    Path(DEFAULT_REPORT_PATH).write_text(report, encoding="utf-8")
    print(f"[5/5] Saved UTF-8 report: {DEFAULT_REPORT_PATH}\n")
    print(report)


if __name__ == "__main__":
    main()
