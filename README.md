# Student Performance Analysis (EDA, ML & Interactive Web App)

An end-to-end Exploratory Data Analysis, Machine Learning, and **interactive Streamlit web application** examining how study habits, gender, parental education, test preparation, and socioeconomic indicators (lunch type) relate to Math, Reading, and Writing scores.

Built with **Python**, **Pandas**, **NumPy**, **Matplotlib**, **Seaborn**, **Scikit-Learn**, **Plotly**, and **Streamlit**.

---

## Features

- **Interactive Web App (`app.py`)**
  - Switch between the built-in synthetic dataset (1,000 students) and **your own custom CSV upload** (template downloadable in-app).
  - Sidebar filters for gender, parental education, lunch type, test preparation, and study hours.
  - Interactive Plotly EDA charts (scatter + trend line, box plots, violin plots clipped to `[0, 100]`, correlation heatmap, test prep pie, lunch comparison).
  - **Live Score Predictor** with factor breakdown vs. baseline intercept and a **What-If study hours curve**.
  - **Model Diagnostics** (Train/Test `R²` & `MAE`, 5-Fold Cross-Validation, Residual Plot, Standardized Feature Importance, optional Random Forest comparison) and **Data Quality Audit**.
  - Downloadable filtered CSV and UTF-8 findings report (`.txt`).
- **Modular CLI Pipeline (`student_performance_analysis.py`)**
  - Reusable, side-effect-free functions (`if __name__ == "__main__":`) shared by both CLI and web app.
  - Generates 10 polished PNG charts into `charts/` and writes `student_performance_report.txt` in UTF-8.
  - Does not overwrite an existing `student_performance.csv` unless explicitly requested.

---

## Dataset Disclaimer

> **Important:** The included `student_performance.csv` dataset (`1,000` rows) is **synthetically generated** from an additive linear formula plus Gaussian noise and clipped to `[0, 100]`. Patterns reported on this default dataset reflect those simulated assumptions rather than empirical school data. Upload a real CSV via the web app to analyze genuine student records.

| Column | Type | Description |
|---|---|---|
| `gender` | Categorical | `male` or `female` |
| `parental_education` | Ordinal | 6 levels: `some high school` → `master's degree` |
| `lunch` | Categorical | `standard` (paid) or `free/reduced` (subsidized) |
| `test_preparation` | Categorical | `completed` or `none` |
| `study_hours_per_week` | Numeric | Weekly study hours (`1–20`) |
| `math_score` | Numeric | Math score (`0–100`) |
| `reading_score` | Numeric | Reading score (`0–100`) |
| `writing_score` | Numeric | Writing score (`0–100`) |
| `average_score` | Numeric | Mean of the three subjects *(engineered)* |
| `performance` | Categorical | `Excellent` / `Good` / `Average` / `Needs Improvement` *(engineered)* |

---

## Project Structure

```
Student Performance Analysis/
│
├── app.py                                   # Interactive Streamlit web app
├── student_performance_analysis.py          # Core EDA, ML & chart pipeline
├── student_performance.csv                  # Default synthetic dataset (1,000 rows)
├── student_performance_report.txt           # Generated UTF-8 findings report
├── student_performance_project_flowchart.svg # Standalone architecture flowchart
├── requirements.txt                         # Python dependencies
├── .gitignore
├── README.md
│
└── charts/                                  # 10 saved Matplotlib/Seaborn charts
    ├── 01_study_hours_vs_scores.png
    ├── 02_gender_analysis.png
    ├── 03_parental_education_impact.png
    ├── 04_subject_histograms.png
    ├── 05_subject_violin.png
    ├── 06_correlation_heatmap.png
    ├── 07_test_prep_impact.png
    ├── 08_performance_categories.png
    ├── 09_lunch_impact.png
    └── 10_ml_model_results.png
```

---

## Installation

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

python -m pip install -r requirements.txt
```

---

## How to Run

### 1. Launch the Interactive Web App (Locally)

```bash
streamlit run app.py
```

### 2. Run the CLI Analysis Pipeline (Regenerate Charts & Report)

```bash
python student_performance_analysis.py
```

---

## Host It Online (Free)

### Option A: Streamlit Community Cloud (Recommended)
1. Push this folder to a GitHub repository.
2. Visit [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy** — dependencies in `requirements.txt` are installed automatically.

### Option B: Hugging Face Spaces / Render
- Configure the startup command as:
  ```bash
  streamlit run app.py --server.port $PORT --server.address 0.0.0.0
  ```

---

## Key Improvements Made

1. **Fixed ML Encoding (`parental_education`):** Replaced alphabetical `LabelEncoder` with ordinal `0–5` mapping and intuitive binary flags (`male=1`, `standard=1`, `completed=1`).
   - **Test R² (variance explained):** `0.818` → **`0.885`**
   - **Test MAE:** `4.41` pts → **`3.49` pts**
   - **Parental education coefficient:** `-1.20` (scrambled) → **`+2.74`** (correct direction)
2. **Standardized Feature Importance:** Plots standardized coefficients (`pts per 1 SD`) so `Study Hours / Week` correctly ranks #1 rather than being dwarfed by unscaled binary flags.
3. **Validation & Diagnostics:** Added 5-fold cross-validation (`R²` & `MAE`), train vs. test comparison, and a residual diagnostics plot.
4. **Visualization & Data Fixes:** Dynamic pie/bar labels for test prep (prevents silent inversion), proper `"Master's Degree"` labels with clean wrapped ticks, `cut=0` on violin plots (no tails > 100), excluded derived `average_score` from the correlation heatmap, UTF-8 report export, pandas 3.x safe imputation, and accurate `R²` terminology (`variance explained`, not `accuracy`).

---

## License

Open source for educational and portfolio use.
