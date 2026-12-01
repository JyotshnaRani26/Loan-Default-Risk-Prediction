
CLASSIFICATION_THRESHOLD = 0.36


def assess_risk(probability: float) -> dict:

    # Binary classification
    prediction = int(
        probability >= CLASSIFICATION_THRESHOLD
    )

    # Risk score
    risk_score = 100 * (1 - probability)

    # Risk categorization
    if probability < 0.20:
        risk_category = "LOW"

    elif probability < 0.50:
        risk_category = "MODERATE"

    elif probability < 0.75:
        risk_category = "HIGH"

    else:
        risk_category = "VERY HIGH"

    # Recommendation engine
    if probability < 0.20:
        recommendation = "APPROVE"

    elif probability < 0.50:
        recommendation = "MANUAL REVIEW"

    else:
        recommendation = "REJECT / MANUAL REVIEW"

    # Final response
    return {
        "default_probability": round(probability, 6),
        "default_probability_percent": round(
            probability * 100, 2
        ),
        "prediction": prediction,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "risk_score": round(risk_score, 2),
        "risk_category": risk_category,
        "recommendation": recommendation
    }
