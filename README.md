# Employee Attrition Analytics: HR Dashboard and Random Forest Model

**English** | [Português](README.pt-BR.md)

An interactive Streamlit dashboard for exploring employee turnover, plus a scikit-learn pipeline that predicts which employees are likely to leave.

## Overview

Replacing an employee is expensive, so HR teams want to know which factors drive attrition and who is at risk. This project has two parts:

1. **A training script** (`treinar_modelo_attrition.py`). It engineers a tenure feature from hire and exit dates, trains a class-weighted Random Forest in a preprocessing pipeline, tunes the decision threshold and saves the pipeline.
2. **A dashboard** (`dashboard_rh.py`) with dynamic filters, KPIs and Plotly charts that let HR managers and analysts slice turnover by department, role, gender, overtime and salary.

## Dataset

- **Schema:** the columns match the [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) dataset, extended with two date columns, `admission_date` and `resignation_date` (`dd/mm/yyyy`).
- **Synthetic data:** per the Kaggle page, the IBM dataset is *"a fictional data set created by IBM data scientists"*. The repository does not document where the added date columns come from.
- **Size and balance:** the file the dashboard downloads has 1,470 employees and 37 columns. 237 employees (**16.1%**) have `Attrition = Yes`, and only those have a `resignation_date`.
- **Licence:** Kaggle lists the IBM dataset as *Database: Open Database, Contents: Database Contents* (ODbL / DbCL).
- **Location:** the data is **not stored in this repository**. The dashboard downloads a `;`-separated CSV from a Google Drive link set in `dashboard_rh.py`. The training script reads `RH_with_dates.csv` from a Colab path (`/content/drive/MyDrive/Projetos/`).

## Approach

| Step | What the code does |
|---|---|
| Feature engineering | `tenure_in_days` = (resignation date, or the latest date in the file for current employees) minus admission date. Rows with missing or negative tenure are dropped |
| Cleanup | Drops the raw dates, the identifier `EmployeeNumber` and the constant columns `EmployeeCount`, `Over18`, `StandardHours` |
| Target | `Attrition` mapped to 1 (Yes) and 0 (No) |
| Preprocessing | `ColumnTransformer`: `StandardScaler` on numeric columns and `OneHotEncoder(handle_unknown="ignore")` on categorical columns, inside a single `Pipeline` |
| Model | `RandomForestClassifier`, 100 trees, `class_weight="balanced"` |
| Split | Stratified 80/20 train/test split (`random_state=42`) |
| Threshold | Picks the cut-off that maximizes F1 on the precision-recall curve |
| Reporting | Prints accuracy, the confusion matrix and the classification report. Plots the PR curve, a confusion-matrix heatmap, the top 15 feature importances, the ROC curve (with AUC), tenure distribution and attrition by department and by job role |
| Export | Saves the fitted pipeline as `modelo_attrition_pipeline.joblib` and `.pkl` |

### Dashboard (`dashboard_rh.py`)

- **Filters:** department, job role and gender (multi-select).
- **KPIs:** total employees, attrition rate and average tenure in years.
- **Charts:** attrition rate by department, attrition count by overtime, monthly income distribution by attrition status, and attrition rate by job role (top 10).
- **Prediction section:** the dashboard loads the trained pipeline and has a "Ferramenta de Previsão de Attrition" (attrition prediction tool) heading, but **the prediction form is not implemented in the committed version**. The section ends at a placeholder comment.

## Results

No metrics are saved in the repository. The training script prints its metrics and shows its plots interactively (`plt.show()`) without writing them to disk. Run the script to reproduce them, and read them in light of the limitations below.

## Tech stack

Python · pandas · NumPy · scikit-learn (Pipeline, ColumnTransformer, RandomForest) · Streamlit · Plotly Express · Matplotlib / Seaborn (training plots) · joblib / pickle

## Project structure

```
.
├── treinar_modelo_attrition.py        # feature engineering, training, threshold tuning, plots, export
├── dashboard_rh.py                    # Streamlit dashboard (filters, KPIs, charts)
├── modelo_attrition_pipeline.joblib   # fitted preprocessing + Random Forest pipeline
├── modelo_attrition_pipeline.pkl      # same pipeline, pickle format (the dashboard loads this first)
├── requirements.txt                   # dashboard dependencies (unpinned)
└── .gitignore
```

## Getting started

No environment variables are needed. The dashboard needs internet access to download the data.

```bash
git clone https://github.com/anielloheronville/Attrition-HR.git
cd Attrition-HR
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install "scikit-learn==1.7.1"   # version used to save the pipeline
streamlit run dashboard_rh.py
```

To retrain, install the plotting libraries the script imports (they are not in `requirements.txt`), point the `pd.read_csv(...)` call to your copy of the CSV, and run the script:

```bash
pip install matplotlib seaborn
python treinar_modelo_attrition.py
```

## Limitations and next steps

- **Prediction tool missing:** the dashboard does not yet score employees. Add a form that builds a one-row DataFrame with the training columns and calls `predict_proba`. Save the tuned threshold with the pipeline so the app applies the same rule.
- **Threshold tuned on the test set:** the F1-optimal threshold is chosen on the same 20% that is then used to report metrics, so the reported scores are optimistic. Tune the threshold with cross-validation or a separate validation split, and keep the test set untouched.
- **Accuracy on imbalanced data:** with 16% leavers, predicting "No" for everyone already scores about 84% accuracy. Lead with recall and precision for leavers, PR-AUC and the cost of a missed leaver versus an unnecessary retention action.
- **Date parsing mismatch:** the training script parses dates without `dayfirst=True`, while the data and the dashboard use `dd/mm/yyyy`. A check with pandas 2.2.3 on the dashboard's data source kept only 575 of 1,470 rows (89 of 237 leavers) under the training script's parsing. The rest were dropped as unparseable dates or negative tenure. Parse with `dayfirst=True` (or an explicit `format=`) and retrain.
- **Target leakage in `tenure_in_days`:** tenure stops at the resignation date for leavers only, so leavers have shorter tenure by construction. The added dates are also largely unrelated to the dataset's own `YearsAtCompany` (correlation about 0.05), which suggests they were generated separately. Prefer a point-in-time design (features as of a cutoff date, label = left within the next N months), or rely on `YearsAtCompany`.
- **Responsible use:** the model uses `Age`, `Gender` and `MaritalStatus`. Before any HR decision, audit outcomes across groups, consider excluding protected attributes, and use the scores to support retention conversations, not to make automated decisions.
- **Engineering:** the CSV path is hard-coded for Colab, dependencies are unpinned, and the same model is committed twice (`.pkl` and `.joblib`, about 1 MB each). Pickle and joblib files execute code on load, so load only trusted files. Next steps: pin versions, keep one artifact, save metrics and plots, add tests, and add model explanations (for example, SHAP) to the dashboard.
