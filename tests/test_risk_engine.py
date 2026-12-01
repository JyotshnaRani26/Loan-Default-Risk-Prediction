
import pytest

from api.risk_engine import assess_risk


@pytest.mark.parametrize(
    "probability, expected_category, expected_recommendation",
    [
        (0.00, "LOW", "APPROVE"),
        (0.1999, "LOW", "APPROVE"),
        (0.20, "MODERATE", "MANUAL REVIEW"),
        (0.4999, "MODERATE", "MANUAL REVIEW"),
        (0.50, "HIGH", "REJECT / MANUAL REVIEW"),
        (0.7499, "HIGH", "REJECT / MANUAL REVIEW"),
        (0.75, "VERY HIGH", "REJECT / MANUAL REVIEW"),
        (1.00, "VERY HIGH", "REJECT / MANUAL REVIEW")
    ]
)
def test_risk_categories(
    probability,
    expected_category,
    expected_recommendation
):

    result = assess_risk(probability)

    assert result["risk_category"] == expected_category
    assert result["recommendation"] == expected_recommendation


@pytest.mark.parametrize(
    "probability, expected_prediction",
    [
        (0.00, 0),
        (0.3599, 0),
        (0.36, 1),
        (0.80, 1),
        (1.00, 1)
    ]
)
def test_classification_threshold(
    probability,
    expected_prediction
):

    result = assess_risk(probability)

    assert result["prediction"] == expected_prediction
    assert result["classification_threshold"] == 0.36


@pytest.mark.parametrize(
    "probability, expected_score",
    [
        (0.00, 100.00),
        (0.25, 75.00),
        (0.50, 50.00),
        (0.75, 25.00),
        (1.00, 0.00)
    ]
)
def test_risk_score(probability, expected_score):

    result = assess_risk(probability)

    assert result["risk_score"] == pytest.approx(expected_score)
