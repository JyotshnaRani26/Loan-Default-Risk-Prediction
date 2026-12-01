# Loan Default Risk Prediction & Explainable Credit Scoring

An end-to-end machine learning and MLOps system that estimates loan default risk, explains individual predictions using SHAP, and supports portfolio-level risk analysis. Deployed as an interactive Streamlit dashboard and a FastAPI REST API.

[![CI](https://github.com/JyotshnaRani26/Loan-Default-Risk-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/JyotshnaRani26/Loan-Default-Risk-Prediction/actions/workflows/ci.yml)

**148,670 loan applications · 0.9029 ROC-AUC · 47 automated tests passed**

## 1. Live Demo

[**Launch Streamlit App**](https://loan-default-risk-prediction2026.streamlit.app/) | [**Try the API (Swagger)**](https://loan-default-risk-api-026v.onrender.com/docs) | [API Health](https://loan-default-risk-api-026v.onrender.com/health)

Hosted on Streamlit Community Cloud and Render. Free-tier services may take time to wake up after inactivity. Use fictional borrower details when testing.

| Individual risk assessment | Portfolio analytics |
|---|---|
| ![Risk prediction and explanation](docs/images/prediction_results.png) | ![Portfolio dashboard](docs/images/portfolio_analytics.png) |

## 2. Model Performance

Final tuned XGBoost evaluated on 29,734 test applications using a classification threshold of 0.36.

| ROC-AUC | Average precision (PR-AUC) | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| **0.9029** | **0.8550** | 89.96% | 87.88% | 68.76% | 0.7716 |

| Model | ROC-AUC | Recall | F1 |
|---|---:|---:|---:|
| Dummy classifier | 0.5000 | 0.00% | 0.0000 |
| Decision tree | 0.7803 | 68.03% | 0.6650 |
| Logistic regression | 0.8528 | 51.73% | 0.6678 |
| Random forest | 0.8928 | 62.68% | 0.7507 |
| Baseline XGBoost | 0.8992 | 65.37% | 0.7671 |
| **Tuned XGBoost** | **0.9029** | **68.76%** | **0.7716** |

Optuna tuning (60 trials) and validation-based threshold selection improved default detection relative to baseline XGBoost, at the cost of some precision and accuracy. Baselines use a 0.50 threshold. The final model detects 5,039 defaults but misses 2,289.

## 3. Data & ML Pipeline

- **Dataset:** 148,670 records, 34 original columns, 24.64% default rate; stratified 80/20 train/test split.
- **Leakage mitigation:** Removed identifiers, a constant year column and four suspicious predictors, including interest-related fields and credit type.
- **Feature engineering:** Loan-to-income ratio, its log transform and income-to-property ratio.
- **Preprocessing:** Median imputation, missingness indicators, scaling and one-hot encoding via Scikit-learn pipelines; 30 input features transformed into 79 model features.
- **Explainability:** SHAP global and individual feature contributions; property value, LTV and debt-to-income ratio are important predictors.

Dataset reference: [Loan Default Dataset (Kaggle)](https://www.kaggle.com/datasets/yasserh/loan-default-dataset), a matching dataset listing. The original download provenance has not been independently verified. Raw data and full processed train/test files are excluded from Git.

## 4. System Architecture

```mermaid
flowchart LR
    A[Loan dataset] --> B[Cleaning and feature engineering]
    B --> C[Preprocessing and XGBoost training]
    C --> D[Saved model and preprocessor]
    D --> E[Streamlit dashboard]
    D --> F[FastAPI REST API]
    E --> G[SHAP explanations and portfolio analytics]
    F --> H[Risk scores and JSON responses]
    C --> I[MLflow evaluation tracking]
    D --> J[Offline drift monitoring]
```

Both deployed services independently load the saved model and preprocessing artifacts. The API validates inputs using Pydantic and exposes `/health`, `/predict` and `/docs`.

The project-defined risk score is `100 × (1 − predicted default probability)`. Risk bands and illustrative recommendations are separate from the binary classification threshold. The portfolio dashboard analyzes 29,734 test applications, of which 17.08% fall into high or very high risk bands.

## 5. MLOps & Software Engineering

| Component | Implementation |
|---|---|
| Experiment tracking | MLflow: five historical baseline evaluations and one saved-model evaluation |
| Monitoring | Offline PSI-based feature and prediction drift; structured API latency and status logging |
| Stress testing | Six significantly shifted features; prediction PSI increased from 0.0007 to 1.5505 under simulated financial stress |
| Testing | 47 passing tests; 100% API statement coverage (not whole-project coverage) |
| Containerization | Docker and Docker Compose for reproducible local serving |
| CI | GitHub Actions: dependency checks, tests, coverage and Docker builds |
| Deployment | Streamlit Community Cloud and Render |

**Stack:** Python, Pandas, NumPy, Scikit-learn, XGBoost, Optuna, SHAP, Streamlit, FastAPI, Pydantic, MLflow, Pytest, Docker, GitHub Actions.

## 6. Quick Start

Run both services locally using Git, Docker and Docker Compose:

```bash
git clone https://github.com/JyotshnaRani26/Loan-Default-Risk-Prediction.git
cd Loan-Default-Risk-Prediction
docker compose up --build -d
```

Open [Streamlit](http://localhost:8501) or [Swagger UI](http://localhost:8000/docs). Stop with `docker compose down`.

Run tests (Python 3.13.9 tested):

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

Saved artifacts support inference without the original dataset. Recreating training, MLflow evaluations and drift reports requires the corresponding raw/processed data.

## 7. Repository Guide

| Directory | Contents |
|---|---|
| [`Notebooks/`](Notebooks/) | EDA, feature engineering, modeling, tuning and SHAP |
| [`app/`](app/) | Streamlit dashboard and saved model artifacts |
| [`api/`](api/) | FastAPI, validation, preprocessing and risk engine |
| [`experiments/`](experiments/) | MLflow evaluation tracking |
| [`monitoring/`](monitoring/) | PSI drift analysis and reports |
| [`tests/`](tests/) | Automated tests |
| [`docs/`](docs/) | Technical documentation and screenshots |

[**Read the technical documentation**](docs/TECHNICAL_DOCUMENTATION.md) for implementation details.

## 8. Limitations & Responsible Use

- Residual target leakage is possible: property value and LTV missingness are strongly associated with default. Feature availability at prediction time needs verification.
- Evaluation uses a random split, and the test set was used for baseline comparison. Independent temporal/external validation and probability calibration assessment are needed.
- Age and gender require fairness assessment. Risk scores and recommendations are illustrative, not validated lending policies.
- Drift monitoring is offline and does not measure performance against new repayment outcomes. Frontend testing is manual; public demos use free-tier hosting.

**Educational prototype only. Not intended for real lending decisions.**

---

**Author:** [Jaka Jyotshna Rani](https://github.com/JyotshnaRani26) · IIT Kharagpur
