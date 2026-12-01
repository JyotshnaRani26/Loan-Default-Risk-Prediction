# Loan Default Risk Prediction & Explainable Credit Scoring System

An end-to-end machine learning and MLOps project for predicting loan default risk, explaining individual predictions, generating credit risk scores, and analyzing loan portfolios.

The system combines predictive modeling, explainable AI, interactive dashboards, REST API development, containerization, experiment tracking, automated testing, continuous integration, and data drift monitoring.

## Live Demo

| Service | Access |
|---|---|
| Interactive Streamlit Application | [Launch Application](https://loan-default-risk-prediction2026.streamlit.app/) |
| FastAPI REST API | [Access API](https://loan-default-risk-api-026v.onrender.com/) |
| Interactive API Documentation | [Swagger UI](https://loan-default-risk-api-026v.onrender.com/docs) |
| API Health Check | [Check Status](https://loan-default-risk-api-026v.onrender.com/health) |

The application and API are deployed using Streamlit Community Cloud and Render, respectively.

**Note:** Free-tier cloud services may experience cold-start delays after inactivity. This project is intended for educational and demonstration purposes, not real-world lending decisions. Use fictional borrower information when testing.






## Project Highlights

| Metric                             |    Result |
| ---------------------------------- | --------: |
| Loan applications analyzed         |   148,670 |
| Original dataset columns           |        34 |
| Final model input features         |        30 |
| Transformed features               |        79 |
| ROC-AUC                            |    0.9029 |
| PR-AUC (Average Precision)         |    0.8550 |
| Accuracy                           |    89.96% |
| Precision                          |    87.88% |
| Recall                             |    68.76% |
| F1-score                           |    0.7716 |
| Optimized classification threshold |      0.36 |
| Automated tests                    | 47 passed |
| API statement coverage             |      100% |

## 1. Problem Statement

Loan defaults expose financial institutions to credit losses and operational risks. Traditional credit assessment approaches may struggle to capture complex relationships between borrower characteristics, financial information, and loan attributes.

This project develops an explainable machine learning system that:

- Estimates the probability of loan default.
- Classifies applications using an optimized decision threshold.
- Explains individual predictions using SHAP.
- Generates interpretable risk scores and risk categories.
- Produces illustrative lending recommendations.
- Supports portfolio-level credit risk analysis.
- Monitors feature and prediction distribution shifts.

The system is an educational credit risk decision-support prototype, not a production lending or regulatory credit scoring system.

## 2. Application Demonstration

### Individual Risk Assessment

The Streamlit application accepts borrower, financial, property, and loan-related information through an interactive interface.



### Explainable Predictions

The application provides predicted default probability, risk classification, risk score, risk category, and recommendation, together with SHAP-based feature contributions.



### Portfolio Analytics

The portfolio dashboard summarizes risk exposure across 29,734 test applications.



## 3. System Architecture

```mermaid
flowchart TD
    A[Loan Default Dataset] --> B[Data Understanding and EDA]
    B --> C[Cleaning and Leakage Screening]
    C --> D[Feature Engineering]
    D --> E[Train-Test Split]
    E --> F[Preprocessing Pipeline]
    F --> G[Baseline Model Comparison]
    G --> H[Optuna Hyperparameter Tuning]
    H --> I[Threshold Optimization]
    I --> J[Final XGBoost Model]
    J --> K[Saved Model Artifacts]
    J --> L[SHAP Explainability]
    J --> M[MLflow Experiment Tracking]
    K --> N[Streamlit Application]
    K --> O[FastAPI Backend]
    N --> P[Risk Assessment and Portfolio Analytics]
    O --> Q[Prediction API and Request Monitoring]
    K --> R[Data Drift Monitoring]
    S[Pytest and GitHub Actions] --> T[Docker Build and Testing]
    T --> N
    T --> O
```

The Streamlit application and FastAPI backend independently use the saved model and preprocessing artifacts.

## 4. Dataset

The project uses the Loan Default Dataset, distributed under a CC0 Public Domain license as indicated on its dataset card.

| Dataset characteristic   |   Value |
| ------------------------ | ------: |
| Total observations       | 148,670 |
| Original columns         |      34 |
| Non-default applications | 112,031 |
| Default applications     |  36,639 |
| Default rate             |  24.64% |
| Training observations    | 118,936 |
| Test observations        |  29,734 |

**Target variable:** `Status`

- `0`: Non-default
- `1`: Default

The dataset includes financial, demographic, credit-related, property, and loan characteristics.

The raw dataset and full processed training and test datasets are excluded from version control.

## 5. Data Preparation and Feature Engineering

### Data Cleaning

Exploratory analysis identified missing values, redundant variables, class imbalance, and potential target leakage.

The following variables were removed:

- `ID`
- `year`
- `rate_of_interest`
- `Interest_rate_spread`
- `Upfront_charges`
- `credit_type`

Several removed variables exhibited suspicious relationships with the target, including strongly target-dependent missingness.

### Engineered Features

Three derived features were incorporated into the final model:

| Feature            | Definition                           |
| ------------------ | ------------------------------------ |
| Loan_to_Income     | Loan amount divided by income        |
| Loan_to_Income_log | Log-transformed loan-to-income ratio |
| Income_to_Property | Income divided by property value     |

Invalid denominators are handled safely to prevent division-by-zero errors.

### Preprocessing Pipeline

The preprocessing workflow uses Scikit-learn's `ColumnTransformer` and `Pipeline`.

Numerical preprocessing:

- Median imputation
- Missing-value indicators
- Standard scaling

Categorical preprocessing:

- Constant-value imputation
- One-hot encoding
- Unknown-category handling

The final preprocessing pipeline transforms 30 input features into 79 model-ready features.

## 6. Model Development and Evaluation

Five baseline classification models were evaluated before selecting XGBoost for further optimization.

### Model Comparison

| Model               |   Accuracy |  Precision |     Recall |         F1 |    ROC-AUC |     PR-AUC |
| ------------------- | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: |
| Dummy Classifier    |     0.7535 |     0.0000 |     0.0000 |     0.0000 |     0.5000 |     0.2465 |
| Decision Tree       |     0.8311 |     0.6504 |     0.6803 |     0.6650 |     0.7803 |     0.5212 |
| Logistic Regression |     0.8732 |     0.9419 |     0.5173 |     0.6678 |     0.8528 |     0.7818 |
| Random Forest       |     0.8974 |     0.9358 |     0.6268 |     0.7507 |     0.8928 |     0.8388 |
| Baseline XGBoost    |     0.9022 |     0.9281 |     0.6537 |     0.7671 |     0.8992 |     0.8510 |
| **Tuned XGBoost**   | **0.8996** | **0.8788** | **0.6876** | **0.7716** | **0.9029** | **0.8550** |

Baseline models use a classification threshold of 0.50, while the final model uses 0.36.

The final model prioritizes improved default detection and ranking performance rather than maximizing accuracy alone.

### Hyperparameter Optimization

Optuna was used to explore XGBoost hyperparameters, including tree depth, learning rate, number of estimators, sampling ratios, and regularization parameters.

The selected configuration was obtained from a 60-trial optimization experiment.

| Hyperparameter   | Selected value |
| ---------------- | -------------: |
| n_estimators     |            550 |
| max_depth        |              7 |
| learning_rate    |       0.038068 |
| subsample        |       0.671612 |
| colsample_bytree |       0.627669 |
| min_child_weight |              2 |
| gamma            |       1.210787 |
| reg_alpha        |       0.000064 |
| reg_lambda       |       0.003197 |

Additional cross-validation and alternative optimization experiments were explored during model development.

### Threshold Optimization

The classification threshold was optimized on validation data to improve the balance between precision and recall.

**Selected threshold: 0.36**

Compared with baseline XGBoost, the final model improves recall from 65.37% to 68.76%, while accepting a reduction in precision.

### Final Confusion Matrix

| Actual / Predicted | Non-default | Default |
| ------------------ | ----------: | ------: |
| Non-default        |      21,711 |     695 |
| Default            |       2,289 |   5,039 |

The model correctly identifies 5,039 default applications in the test portfolio. However, 2,289 defaults remain undetected, highlighting the limitations of automated risk classification.

## 7. Explainable AI

SHAP (SHapley Additive exPlanations) is used to investigate model behavior at both global and individual prediction levels.

The explainability workflow includes:

- Global feature importance
- Feature contribution analysis
- Individual prediction explanations
- Aggregation of transformed feature contributions

Important model predictors include property value, LTV, debt-to-income ratio, loan purpose, loan type, and application submission characteristics.

Missing-value indicators also contribute substantially to predictions, particularly those associated with property value and LTV.

SHAP contributions describe model behavior rather than causal relationships. For the tree model's raw output, these contributions are expressed in log-odds units.

## 8. Risk Scoring and Recommendation Engine

The predicted default probability is converted into a project-defined risk score:

**Risk Score = 100 × (1 − Predicted Default Probability)**

A higher score indicates lower estimated default risk.

| Default probability | Risk category | Illustrative recommendation |
| ------------------- | ------------- | --------------------------- |
| Below 20%           | LOW           | APPROVE                     |
| 20% to below 50%    | MODERATE      | MANUAL REVIEW               |
| 50% to below 75%    | HIGH          | REJECT / MANUAL REVIEW      |
| 75% and above       | VERY HIGH     | REJECT / MANUAL REVIEW      |

The risk categories and recommendation rules are separate from the binary classification threshold of 0.36.

These thresholds are project-defined demonstration rules, not validated institutional lending policies.

### Portfolio Risk Distribution

| Risk category | Applications | Portfolio share |
| ------------- | -----------: | --------------: |
| LOW           |       21,366 |          71.86% |
| MODERATE      |        3,289 |          11.06% |
| HIGH          |          732 |           2.46% |
| VERY HIGH     |        4,347 |          14.62% |
| **Total**     |   **29,734** |        **100%** |

Approximately 17.08% of the test portfolio falls within the high or very high risk categories.

## 9. REST API

The FastAPI backend provides programmatic access to the prediction system.

| Method | Endpoint   | Description                          |
| ------ | ---------- | ------------------------------------ |
| GET    | `/`        | API information                      |
| GET    | `/health`  | Model and preprocessing health check |
| POST   | `/predict` | Loan default risk prediction         |
| GET    | `/docs`    | Interactive Swagger documentation    |



The API includes Pydantic input validation, automated feature engineering, saved preprocessing, probability estimation, risk scoring, and structured JSON responses.

### Example Prediction Response

```json
{
  "default_probability": 0.825963,
  "default_probability_percent": 82.6,
  "prediction": 1,
  "classification_threshold": 0.36,
  "risk_score": 17.4,
  "risk_category": "VERY HIGH",
  "recommendation": "REJECT / MANUAL REVIEW"
}
```

The same sample application produces consistent results in Streamlit and FastAPI.

## 10. MLflow Experiment Tracking

MLflow is used to organize and compare six model evaluation runs:

- Dummy Classifier
- Decision Tree
- Logistic Regression
- Random Forest
- Baseline XGBoost
- Champion Tuned XGBoost



The experiment tracking workflow records model parameters, evaluation metrics, confusion matrix statistics, feature schema, and final model artifacts.

Baseline results are imported from historical experiments, while the champion model is evaluated using its saved artifacts. The recorded run durations therefore do not represent original model training times.

## 11. Data Drift and Prediction Monitoring

Population Stability Index (PSI) is used to detect changes in numerical features, categorical features, and predicted default probabilities.

| PSI value          | Interpretation    |
| ------------------ | ----------------- |
| Below 0.10         | Stable            |
| 0.10 to below 0.25 | Moderate drift    |
| 0.25 and above     | Significant drift |

### Monitoring Experiments

Two scenarios were evaluated:

1. Reference training data compared with the original test dataset.
2. Reference training data compared with a simulated financially stressed test portfolio.

The simulated scenario reduces income by 30%, increases loan amounts by 20%, and reduces credit scores by 40 points, subject to a minimum score of 500. Relevant derived features are recalculated.

| Monitoring metric                     | Original test | Simulated stress |
| ------------------------------------- | ------------: | ---------------: |
| Stable features                       |            30 |               24 |
| Significantly shifted features        |             0 |                6 |
| Prediction PSI                        |        0.0007 |           1.5505 |
| Mean predicted default probability    |        24.72% |           65.03% |
| Predicted default classification rate |        19.28% |           70.63% |
| Very high risk share                  |        14.62% |           53.95% |

The stress experiment demonstrates sensitivity to distribution shifts. It does not establish actual future default rates or real-world model deterioration.

The API also includes structured request logging for prediction endpoint status codes and response latency without recording raw borrower inputs.

## 12. Automated Testing and Continuous Integration

The project contains 47 automated tests covering:

- Feature engineering and input preparation
- Feature ordering and schema compatibility
- Risk category boundaries
- Classification thresholds
- Risk score calculations
- API validation and prediction consistency
- PSI calculations and drift detection
- Prediction monitoring
- API request logging

The API modules achieved 100% statement coverage in the local coverage report. This does not imply complete application-wide coverage.

GitHub Actions automatically performs dependency installation, compatibility checks, automated testing, coverage report generation, Docker testing, and production image builds.



The CI workflow has been successfully executed using Ubuntu 24.04.

## 13. Technology Stack

| Component              | Technologies               |
| ---------------------- | -------------------------- |
| Programming            | Python                     |
| Data Processing        | Pandas, NumPy              |
| Machine Learning       | Scikit-learn, XGBoost      |
| Optimization           | Optuna                     |
| Explainability         | SHAP                       |
| Visualization          | Matplotlib, Seaborn        |
| Frontend               | Streamlit                  |
| Backend                | FastAPI, Pydantic, Uvicorn |
| Experiment Tracking    | MLflow                     |
| Monitoring             | Population Stability Index |
| Testing                | Pytest, pytest-cov, HTTPX  |
| Containerization       | Docker, Docker Compose     |
| Continuous Integration | GitHub Actions             |
| Version Control        | Git, GitHub                |

## 14. Repository Structure

```text
Loan-Default-Risk-Prediction/
├── .github/
│   └── workflows/
│       └── ci.yml
├── Data/
│   └── processed/
│       ├── baseline_model_results.csv
│       ├── portfolio_results.csv
│       └── threshold_results_baseline_xgb.csv
├── Notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_cleaning_feature_engineering.ipynb
│   ├── 03_modeling_evaluation.ipynb
│   ├── 04_tuning_threshold_calibration.ipynb
│   └── 05_explainability_risk_scoring.ipynb
├── app/
│   ├── loan_default_app.py
│   └── models/
│       ├── final_xgb_model.pkl
│       └── preprocessor.pkl
├── api/
│   ├── main.py
│   ├── schemas.py
│   ├── preprocessing.py
│   ├── risk_engine.py
│   └── monitoring.py
├── experiments/
│   └── log_experiments.py
├── monitoring/
│   ├── drift_detector.py
│   ├── prediction_monitor.py
│   ├── run_monitoring.py
│   └── reports/
├── tests/
├── docs/
│   └── images/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── requirements-mlops.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## 15. Installation and Usage

### Option A: Docker (Recommended)

Prerequisites: Git, Docker, and Docker Compose.

```bash
git clone https://github.com/JyotshnaRani26/Loan-Default-Risk-Prediction.git
cd Loan-Default-Risk-Prediction
docker compose up --build -d
```

Access the services:

| Service               | URL                                                          |
| --------------------- | ------------------------------------------------------------ |
| Streamlit dashboard   | [http://localhost:8501](http://localhost:8501)               |
| FastAPI backend       | [http://localhost:8000](http://localhost:8000)               |
| Swagger documentation | [http://localhost:8000/docs](http://localhost:8000/docs)     |
| API health check      | [http://localhost:8000/health](http://localhost:8000/health) |

Check container status:

```bash
docker compose ps
```

Stop the services:

```bash
docker compose down
```

### Option B: Local Python Environment

Python 3.13.9 is the tested runtime version.

```bash
python -m venv .venv
```

Activate the environment.

Windows Git Bash:

```bash
source .venv/Scripts/activate
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch Streamlit:

```bash
python -m streamlit run app/loan_default_app.py
```

Launch FastAPI in a separate terminal:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### Run Automated Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

Generate a coverage report:

```bash
python -m pytest tests/ -v --cov=api --cov=monitoring --cov-report=term-missing
```

Run tests inside Docker:

```bash
docker build --target testing -t loan-default-risk:test .
docker run --rm loan-default-risk:test
```

### Run MLflow Experiment Tracking

Install the optional MLOps dependencies:

```bash
python -m pip install -r requirements-mlops.txt
```

Generate experiment records:

```bash
python -m experiments.log_experiments
```

Launch MLflow:

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open [http://localhost:5000](http://localhost:5000).

### Run Drift Monitoring

```bash
python -m monitoring.run_monitoring
```

Reports are generated under `monitoring/reports/`.

**Reproducibility note:** Regenerating MLflow evaluation runs and drift reports requires the processed datasets produced by the research notebooks. These datasets are intentionally excluded from Git. The saved model, preprocessing artifacts, portfolio results, application, API, and automated tests are included for inference and demonstration.


## 16. Technical Documentation

For system architecture, model specifications, API reference,
monitoring, testing and responsible-use considerations,
see the [Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md).


## 17. Limitations and Responsible Use

- Several obvious leakage-prone variables were removed, but strongly target-associated missingness remains in some retained features. Further investigation is necessary to establish whether all predictors are available at the intended prediction time.
- The dataset uses a random stratified split rather than an out-of-time evaluation.
- The test set was used for baseline model comparison and is not a completely untouched external validation dataset.
- Predicted probabilities have not been independently established as reliably calibrated real-world default probabilities.
- Demographic attributes, including age and gender, require fairness assessment before any real-world credit decision application.
- Risk scoring and recommendation thresholds are illustrative rather than institutionally validated.
- The monitoring system detects distribution shifts but does not continuously evaluate performance against newly observed repayment outcomes.
- Automated testing focuses on backend and monitoring components. Streamlit functionality has been manually verified.
- The system has been deployed locally using Docker. Public cloud deployment is not yet included.

This project must not be used as the sole basis for real lending decisions.

## 18. Future Improvements

- Independent temporal and external validation
- Further target leakage investigation
- Probability calibration assessment
- Fairness and subgroup performance evaluation
- Cost-sensitive decision threshold optimization
- Automated Streamlit integration testing
- Persistent monitoring and alerting
- MLflow model registry integration
- Public cloud deployment

## Author

**Jaka Jyotshna Rani**
Indian Institute of Technology Kharagpur

GitHub: [JyotshnaRani26](https://github.com/JyotshnaRani26)

---

Developed as an end-to-end machine learning engineering and MLOps portfolio project, integrating predictive modeling, explainability, software engineering, deployment, and monitoring.
