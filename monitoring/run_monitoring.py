
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from monitoring.drift_detector import (
    detect_feature_drift
)

from monitoring.prediction_monitor import (
    monitor_prediction_drift
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "Data" / "processed"
MODEL_DIR = PROJECT_ROOT / "app" / "models"

REPORT_DIR = PROJECT_ROOT / "monitoring" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. LOAD DATA AND MODEL
# ==========================================

train = pd.read_csv(
    DATA_DIR / "train_final.csv"
)

test = pd.read_csv(
    DATA_DIR / "test_final.csv"
)

model = joblib.load(
    MODEL_DIR / "final_xgb_model.pkl"
)

preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.pkl"
)

features = list(
    preprocessor.feature_names_in_
)

reference = train[features].copy()
current = test[features].copy()

print("Reference dataset:", reference.shape)
print("Current dataset:", current.shape)


# ==========================================
# 2. NATURAL DATA DRIFT
# ==========================================

natural_drift = detect_feature_drift(
    reference,
    current
)

natural_drift.to_csv(
    REPORT_DIR / "natural_feature_drift.csv",
    index=False
)

print("\nNATURAL FEATURE DRIFT")
print(natural_drift.head(10).to_string(index=False))


# ==========================================
# 3. SIMULATE FINANCIAL DATA DRIFT
# ==========================================

simulated = current.copy()

simulated["income"] *= 0.70
simulated["loan_amount"] *= 1.20
simulated["Credit_Score"] = (
    simulated["Credit_Score"] - 40
).clip(lower=500)

# Recalculate dependent engineered features

simulated["Loan_to_Income"] = (
    simulated["loan_amount"]
    / simulated["income"].where(
        simulated["income"] > 0
    )
)

simulated["Loan_to_Income_log"] = np.log1p(
    simulated["Loan_to_Income"]
)

simulated["Income_to_Property"] = (
    simulated["income"]
    / simulated["property_value"].where(
        simulated["property_value"] > 0
    )
)

simulated["LTV"] = (
    simulated["loan_amount"]
    / simulated["property_value"].where(
        simulated["property_value"] > 0
    )
) * 100

simulated_drift = detect_feature_drift(
    reference,
    simulated
)

simulated_drift.to_csv(
    REPORT_DIR / "simulated_feature_drift.csv",
    index=False
)

print("\nSIMULATED FEATURE DRIFT")
print(simulated_drift.head(10).to_string(index=False))


# ==========================================
# 4. PREDICTION MONITORING
# ==========================================

def predict_probabilities(data):

    start = time.perf_counter()

    processed = preprocessor.transform(data)

    probabilities = model.predict_proba(
        processed
    )[:, 1]

    elapsed = time.perf_counter() - start

    return probabilities, elapsed


reference_probs, reference_time = (
    predict_probabilities(reference)
)

current_probs, current_time = (
    predict_probabilities(current)
)

simulated_probs, simulated_time = (
    predict_probabilities(simulated)
)

natural_prediction_drift = monitor_prediction_drift(
    reference_probs,
    current_probs
)

simulated_prediction_drift = monitor_prediction_drift(
    reference_probs,
    simulated_probs
)


# ==========================================
# 5. GENERATE MONITORING REPORT
# ==========================================

report = {
    "reference_samples": len(reference),
    "current_samples": len(current),

    "natural_feature_drift": {
        key: int(value)
        for key, value in
        natural_drift["Drift_Status"]
        .value_counts().items()
    },

    "simulated_feature_drift": {
        key: int(value)
        for key, value in
        simulated_drift["Drift_Status"]
        .value_counts().items()
    },

    "simulation": {
        "income_multiplier": 0.70,
        "loan_amount_multiplier": 1.20,
        "credit_score_reduction": 40,
        "scenario_type": "synthetic_stress_test"
    },

    "natural_prediction_drift":
        natural_prediction_drift,

    "simulated_prediction_drift":
        simulated_prediction_drift,

    "batch_inference_seconds": {
        "reference": reference_time,
        "current": current_time,
        "simulated": simulated_time
    },

    "average_processing_ms_per_record": {
        "reference":
            reference_time / len(reference) * 1000,

        "current":
            current_time / len(current) * 1000,

        "simulated":
            simulated_time / len(simulated) * 1000
    }
}

with open(
    REPORT_DIR / "monitoring_summary.json",
    "w"
) as file:

    json.dump(report, file, indent=4)


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 50)
print("MODEL MONITORING COMPLETE")
print("=" * 50)

print("\nNatural feature drift:")
print(natural_drift["Drift_Status"].value_counts())

print("\nSimulated feature drift:")
print(simulated_drift["Drift_Status"].value_counts())

print("\nNatural prediction PSI:",
      round(
          natural_prediction_drift["prediction_psi"],
          6
      ))

print("Simulated prediction PSI:",
      round(
          simulated_prediction_drift["prediction_psi"],
          6
      ))

print("\nMean predicted default probability:")

print("Reference:",
      round(float(reference_probs.mean()), 4))

print("Current:",
      round(float(current_probs.mean()), 4))

print("Simulated:",
      round(float(simulated_probs.mean()), 4))

print("\nReports saved to:", REPORT_DIR)
