# Financial Risk Analysis (Credit Risk & Statistical EDA) 🏦📊

An educational Python project for exploring historical credit-risk patterns through disciplined data profiling, portfolio default-rate analysis, statistical association testing, and a leakage-safe baseline Logistic Regression classifier. Styled with an executive charcoal navy, gold/amber, and slate teal **Streamlit** interface.

## Features
- **Custom Branded Navigation:** Glassmorphic gold-and-cyan sidebar with glowing active navigation pills.
- **Target & Cohort Validation:** Explicit binary `default_label` validation, eligible portfolio denominators, missing/unknown label exclusion tracking, and zero-denominator protection.
- **Portfolio Overview & Class Balance:** KPI cards, Default vs Non-Default donut chart, and Debt-to-Income (DTI) ratio distribution by outcome.
- **Data Quality & Schema Profiling:** Tracks total rows, duplicates, missing percentages by column, and unique value counts.
- **Risk Segmentation & Statistical Association:** Calculates group-level default rates with visible denominators and small-sample flags, alongside a Pearson **Chi-Square Test of Independence** with expected cell-count warnings.
- **Leakage-Safe Baseline Model:** Stratified train/test split with training-only `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside a `scikit-learn` `Pipeline` powering `LogisticRegression(class_weight="balanced")`.
- **Imbalanced Evaluation Suite:** Interactive classification threshold slider with **ROC-AUC, PR-AUC, Precision, Recall, F1 Score, Confusion Matrix, ROC Curve, and Precision-Recall Curve**.
- **Reproducible CSV Exports:** Download `financial_risk_data_profile.csv`, `portfolio_summary.csv`, `default_rate_by_group.csv`, and `model_metrics.csv`.
- **Synthetic Sample Data:** Built-in generator (`data/sample_credit_risk.csv`) for safe, de-identified local demos and automated testing.

## Disclaimer
This project is strictly for **educational analysis and portfolio demonstration**. It must **not** be used to approve or reject real loans, set interest rates, recommend investments, or make financial decisions about individuals.

## Tech Stack
- **Python 3.10+**
- **Pandas & NumPy** (Data profiling, validation & risk metrics)
- **SciPy** (Chi-Square hypothesis testing)
- **Scikit-learn** (Leakage-safe `Pipeline`, Logistic Regression & evaluation curves)
- **Matplotlib & Seaborn** (Executive dark-theme visualisations)
- **Streamlit** (Interactive multi-page dashboard)
- **Pytest** (Hand-checked metric, denominator & pipeline tests)

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run automated tests
```bash
python -m pytest
```

### 3. Launch the app
```bash
streamlit run app.py
```

## Project Structure
- `app.py` — Streamlit dashboard UI with custom glassmorphic navigation
- `src/` — Modular backend (`config.py`, `data_loader.py`, `metrics.py`, `model.py`, `exporter.py`)
- `tests/test_risk.py` — Pytest test suite