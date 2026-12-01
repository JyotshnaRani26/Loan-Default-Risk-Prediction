
import json
import logging

import pandas as pd
import pytest

from fastapi.testclient import TestClient

from api.main import app

from monitoring.drift_detector import (
    calculate_psi,
    numerical_psi,
    categorical_psi,
    interpret_psi
)

from monitoring.prediction_monitor import (
    summarize_predictions
)


client = TestClient(app)


def test_identical_distributions():

    psi = calculate_psi(
        [0.2, 0.3, 0.5],
        [0.2, 0.3, 0.5]
    )

    assert psi == pytest.approx(0)


def test_shifted_distributions():

    psi = calculate_psi(
        [0.8, 0.2],
        [0.2, 0.8]
    )

    assert psi >= 0.25


def test_numerical_drift():

    reference = pd.Series(range(100))
    current = reference + 100

    assert numerical_psi(
        reference, current
    ) >= 0.25


def test_unseen_category():

    reference = pd.Series(["A"] * 100)
    current = pd.Series(["B"] * 100)

    assert categorical_psi(
        reference, current
    ) >= 0.25


@pytest.mark.parametrize(
    "psi, expected",
    [
        (0.0, "STABLE"),
        (0.10, "MODERATE DRIFT"),
        (0.25, "SIGNIFICANT DRIFT")
    ]
)
def test_psi_thresholds(psi, expected):

    assert interpret_psi(psi) == expected


def test_prediction_summary():

    summary = summarize_predictions(
        [0.1, 0.3, 0.6, 0.9]
    )

    assert summary[
        "predicted_default_rate"
    ] == pytest.approx(0.5)

    assert summary[
        "very_high_risk_rate"
    ] == pytest.approx(0.25)


def test_invalid_probability():

    with pytest.raises(ValueError):

        summarize_predictions(
            [-0.1, 1.2]
        )


@pytest.mark.parametrize(
    "valid, expected_status",
    [
        (True, 200),
        (False, 422)
    ]
)
def test_request_monitoring(
    sample_application,
    caplog,
    valid,
    expected_status
):

    if not valid:
        sample_application["income"] = -5000

    with caplog.at_level(
        logging.INFO,
        logger="uvicorn.error"
    ):

        response = client.post(
            "/predict",
            json=sample_application
        )

    assert response.status_code == expected_status

    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.getMessage().startswith("{")
        and "prediction_request"
        in record.getMessage()
    ]

    assert len(events) >= 1

    event = events[-1]

    assert event["status_code"] == expected_status
    assert event["duration_ms"] >= 0
    assert event["endpoint"] == "/predict"
    assert "income" not in event
