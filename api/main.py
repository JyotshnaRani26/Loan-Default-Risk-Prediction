
from pathlib import Path
from api.monitoring import monitor_requests

import joblib
from fastapi import FastAPI

from api.schemas import LoanApplication
from api.preprocessing import prepare_input
from api.risk_engine import assess_risk


# --------------------------------------------------
# 1. Locate saved model artifacts
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT / "app" / "models" / "final_xgb_model.pkl"
)

PREPROCESSOR_PATH = (
    PROJECT_ROOT / "app" / "models" / "preprocessor.pkl"
)


# --------------------------------------------------
# 2. Load trained artifacts
# --------------------------------------------------

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

print("XGBoost model loaded successfully.")
print("Preprocessing pipeline loaded successfully.")


# --------------------------------------------------
# 3. Initialize FastAPI
# --------------------------------------------------

app = FastAPI(
    title="Loan Default Risk Prediction API",
    description=(
        "Machine learning API for loan default prediction, "
        "risk scoring and recommendation generation."
    ),
    version="1.0.0"
)

app.middleware("http")(monitor_requests)

# --------------------------------------------------
# 4. Root endpoint
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Loan Default Risk Prediction API",
        "status": "running",
        "version": "1.0.0"
    }


# --------------------------------------------------
# 5. Health check endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "model_type": type(model).__name__,
        "input_features": int(preprocessor.n_features_in_),
        "processed_features": int(model.n_features_in_)
    }


# --------------------------------------------------
# 6. Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(application: LoanApplication):

    # Generate engineered features
    input_data = prepare_input(application)



    # Apply trained preprocessing pipeline
    processed_input = preprocessor.transform(input_data)

    # Predict default probability
    probability = float(
        model.predict_proba(processed_input)[0, 1]
    )

    # Generate final risk assessment
    result = assess_risk(probability)

    return result
