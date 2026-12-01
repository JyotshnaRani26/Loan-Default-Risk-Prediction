
import pytest

from fastapi.testclient import TestClient

from api.main import app, preprocessor, model
from api.preprocessing import FEATURE_ORDER


client = TestClient(app)


def test_root_endpoint():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["preprocessor_loaded"] is True
    assert data["input_features"] == 30
    assert data["processed_features"] == 79


def test_model_feature_compatibility():

    assert list(preprocessor.feature_names_in_) == FEATURE_ORDER
    assert model.n_features_in_ == 79


def test_valid_prediction(sample_application):

    response = client.post(
        "/predict",
        json=sample_application
    )

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["default_probability"] <= 1
    assert 0 <= data["risk_score"] <= 100
    assert data["prediction"] in [0, 1]
    assert data["classification_threshold"] == 0.36


def test_prediction_regression(sample_application):

    response = client.post(
        "/predict",
        json=sample_application
    )

    assert response.status_code == 200

    data = response.json()

    assert data["default_probability"] == pytest.approx(
        0.8259627223,
        abs=0.00001
    )

    assert data["risk_category"] == "VERY HIGH"
    assert data["recommendation"] == "REJECT / MANUAL REVIEW"
    assert data["prediction"] == 1


def test_negative_income(sample_application):

    sample_application["income"] = -5000

    response = client.post(
        "/predict",
        json=sample_application
    )

    assert response.status_code == 422


def test_invalid_credit_score(sample_application):

    sample_application["Credit_Score"] = 950

    response = client.post(
        "/predict",
        json=sample_application
    )

    assert response.status_code == 422


def test_invalid_category(sample_application):

    sample_application["loan_type"] = "invalid_type"

    response = client.post(
        "/predict",
        json=sample_application
    )

    assert response.status_code == 422


def test_missing_required_field(sample_application):

    del sample_application["income"]

    response = client.post(
        "/predict",
        json=sample_application
    )

    assert response.status_code == 422


def test_unexpected_field(sample_application):

    sample_application["unknown_feature"] = 100

    response = client.post(
        "/predict",
        json=sample_application
    )

    assert response.status_code == 422


def test_zero_income_prediction(sample_application):

    sample_application["income"] = 0

    response = client.post(
        "/predict",
        json=sample_application
    )

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["default_probability"] <= 1
