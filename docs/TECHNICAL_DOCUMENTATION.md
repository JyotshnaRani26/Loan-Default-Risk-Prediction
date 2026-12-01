# Technical Documentation

## 1. System Architecture

The system consists of four primary layers:

- **Machine Learning:** Data cleaning, feature engineering, preprocessing, XGBoost training, Optuna optimization and threshold selection.
- **Application:** Streamlit dashboard for individual risk assessment, SHAP explanations and portfolio analytics.
- **API:** FastAPI backend with input validation, automated preprocessing and structured prediction responses.
- **MLOps:** Docker, MLflow, automated testing, GitHub Actions and drift monitoring.

Both Streamlit and FastAPI independently consume the saved model and preprocessing artifacts.

## 2. Model Specification

| Parameter | Value |
|---|---|
| Algorithm | Tuned XGBoost |
| Training samples | 118,936 |
| Test samples | 29,734 |
| Raw application features | 27 |
| Features after engineering | 30 |
| Transformed features | 79 |
| Classification threshold | 0.36 |
| ROC-AUC | 0.9029 |
| PR-AUC (Average Precision) | 0.8550 |
| F1-score | 0.7716 |

Preprocessing includes numerical imputation, missing-value indicators, scaling and categorical one-hot encoding.

Optuna was used for hyperparameter optimization. SHAP provides global and individual model explanations.

## 3. API Reference

| Method | Endpoint | Function |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Model health and compatibility |
| POST | `/predict` | Risk prediction |
| GET | `/docs` | Interactive API documentation |

The prediction endpoint accepts 27 application attributes, validates them using Pydantic and generates three engineered features.

The response includes default probability, binary classification, classification threshold, risk score, risk category and recommendation.

The complete request schema is available through Swagger documentation.

## 4. Risk Assessment

Risk Score = 100 × (1 − Default Probability)

| Probability | Risk category | Recommendation |
|---|---|---|
| Below 20% | Low | Approve |
| 20–50%, excluding 50% | Moderate | Manual review |
| 50–75%, excluding 75% | High | Reject / Manual review |
| 75% and above | Very High | Reject / Manual review |

These illustrative recommendation rules operate independently of the binary classification threshold.

## 5. Experiment Tracking and Monitoring

MLflow records six model evaluation runs, including five historical baselines and the final XGBoost model.

Population Stability Index (PSI) detects feature and prediction distribution shifts.

| PSI | Interpretation |
|---|---|
| Below 0.10 | Stable |
| 0.10 to below 0.25 | Moderate drift |
| 0.25 and above | Significant drift |

The original test portfolio produced a prediction PSI of 0.0007, while the simulated financial stress scenario produced 1.5505.

API request monitoring records timestamps, response status codes and latency without logging raw borrower inputs.

## 6. Testing and Deployment

- 47 automated tests passed.
- 100% API statement coverage in local testing.
- Successful Linux-based GitHub Actions workflow.
- Dockerized Streamlit and FastAPI services.
- Automated dependency checks, testing and Docker builds.

Start both services using:

```bash
docker compose up --build -d
```

- Dashboard: http://localhost:8501
- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

Installation, experiment reproduction and monitoring commands are provided in the main README.

## 7. Limitations and Responsible Use

- Residual target leakage requires further investigation.
- Probability calibration and demographic fairness require additional validation.
- The test dataset was used for baseline comparison.
- Monitoring detects distribution shifts, not confirmed performance degradation.
- Deployment is currently local.
- Risk scores and recommendations are educational demonstrations, not validated lending policies.

The system is intended for machine learning research, education and portfolio demonstration, not real-world automated lending decisions.