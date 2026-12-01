
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "Data" / "processed"
MODEL_DIR = PROJECT_ROOT / "app" / "models"

BASELINE_PATH = DATA_DIR / "baseline_model_results.csv"
TEST_PATH = DATA_DIR / "test_final.csv"

MODEL_PATH = MODEL_DIR / "final_xgb_model.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"

THRESHOLD = 0.36

TRACKING_URI = "sqlite:///mlflow.db"

mlflow.set_tracking_uri(TRACKING_URI)

mlflow.set_experiment(
    "Loan Default Risk Prediction"
)


# ==========================================
# 2. LOG HISTORICAL BASELINE EXPERIMENTS
# ==========================================

baseline_results = pd.read_csv(BASELINE_PATH)

metric_mapping = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1": "f1_score",
    "ROC-AUC": "roc_auc",
    "PR-AUC": "pr_auc"
}

print("\nLogging baseline experiments...\n")

for _, row in baseline_results.iterrows():

    model_name = row["Model"]

    with mlflow.start_run(
        run_name=f"Baseline - {model_name}"
    ):

        mlflow.log_params({
            "model_type": model_name,
            "experiment_stage": "baseline",
            "classification_threshold": 0.50,
            "random_state": 42,
            "training_samples": 118936,
            "test_samples": 29734,
            "input_features": 30,
            "processed_features": 79
        })

        metrics = {
            new_name: float(row[old_name])
            for old_name, new_name
            in metric_mapping.items()
        }

        mlflow.log_metrics(metrics)

        mlflow.set_tags({
            "run_type": "historical_import",
            "model_role": "baseline",
            "dataset": "Loan Default",
            "evaluation_split": "test"
        })

        mlflow.log_artifact(
            str(BASELINE_PATH),
            artifact_path="evaluation"
        )

        print(f"Logged: {model_name}")


# ==========================================
# 3. LOAD FINAL MODEL AND TEST DATA
# ==========================================

print("\nLoading final champion model...\n")

model = joblib.load(MODEL_PATH)

preprocessor = joblib.load(
    PREPROCESSOR_PATH
)

test_data = pd.read_csv(TEST_PATH)

X_test = test_data.drop(columns=["Status"])
y_test = test_data["Status"]

X_test = X_test[
    list(preprocessor.feature_names_in_)
]

X_test_processed = preprocessor.transform(
    X_test
)


# ==========================================
# 4. EVALUATE FINAL MODEL
# ==========================================

probabilities = model.predict_proba(
    X_test_processed
)[:, 1]

predictions = (
    probabilities >= THRESHOLD
).astype(int)

metrics = {
    "accuracy": accuracy_score(
        y_test, predictions
    ),
    "precision": precision_score(
        y_test, predictions
    ),
    "recall": recall_score(
        y_test, predictions
    ),
    "f1_score": f1_score(
        y_test, predictions
    ),
    "roc_auc": roc_auc_score(
        y_test, probabilities
    ),
    "pr_auc": average_precision_score(
        y_test, probabilities
    )
}

cm = confusion_matrix(y_test, predictions)

tn, fp, fn, tp = cm.ravel()


# ==========================================
# 5. LOG CHAMPION MODEL
# ==========================================

with mlflow.start_run(
    run_name="Champion - Tuned XGBoost"
) as run:

    mlflow.log_params({
        "model_type": "XGBClassifier",
        "experiment_stage": "final",
        "classification_threshold": THRESHOLD,
        "optimization_method": "Optuna",
        "optimization_metric": "ROC-AUC",
        "random_state": 42,
        "training_samples": 118936,
        "test_samples": len(y_test),
        "input_features": X_test.shape[1],
        "processed_features": X_test_processed.shape[1]
    })

    model_params = model.get_params()

    selected_params = [
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "gamma",
        "reg_alpha",
        "reg_lambda"
    ]

    mlflow.log_params({
        name: model_params[name]
        for name in selected_params
    })

    mlflow.log_metrics(metrics)

    mlflow.log_metrics({
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    })

    mlflow.set_tags({
        "run_type": "saved_model_evaluation",
        "model_role": "champion",
        "model_version": "1.0",
        "dataset": "Loan Default",
        "evaluation_split": "test",
        "deployment_status": "local_docker",
        "explainability": "SHAP"
    })

    # Preserve the exact deployed artifacts

    mlflow.log_artifact(
        str(MODEL_PATH),
        artifact_path="model"
    )

    mlflow.log_artifact(
        str(PREPROCESSOR_PATH),
        artifact_path="model"
    )

    # Save structured evaluation results

    mlflow.log_dict(
        {
            "metrics": metrics,
            "classification_threshold": THRESHOLD,
            "confusion_matrix": cm.tolist(),
            "test_samples": len(y_test)
        },
        "evaluation/final_metrics.json"
    )

    mlflow.log_dict(
        {
            "input_features": list(
                preprocessor.feature_names_in_
            ),
            "processed_feature_count": int(
                model.n_features_in_
            )
        },
        "model/feature_schema.json"
    )

    portfolio_path = (
        DATA_DIR / "portfolio_results.csv"
    )

    if portfolio_path.exists():

        mlflow.log_artifact(
            str(portfolio_path),
            artifact_path="evaluation"
        )

    champion_run_id = run.info.run_id


# ==========================================
# 6. DISPLAY SUMMARY
# ==========================================

print("\n" + "=" * 50)
print("MLFLOW EXPERIMENT TRACKING COMPLETE")
print("=" * 50)

print("\nChampion Model: Tuned XGBoost")
print(f"Classification Threshold: {THRESHOLD}")

for name, value in metrics.items():

    print(f"{name}: {value:.6f}")

print("\nConfusion Matrix:")
print(cm)

print(f"\nChampion Run ID: {champion_run_id}")

print("\nTotal runs logged: 6")
print(f"Tracking URI: {TRACKING_URI}")

print("\nLaunch the MLflow UI to compare experiments.")
