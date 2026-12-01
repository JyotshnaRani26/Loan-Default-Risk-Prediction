
import numpy as np
import pandas as pd

from monitoring.drift_detector import (
    numerical_psi,
    interpret_psi
)


def summarize_predictions(probabilities):

    probabilities = np.asarray(
        probabilities, dtype=float
    )

    if probabilities.size == 0:
        raise ValueError("No predictions provided.")

    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Invalid probabilities.")

    return {
        "total_predictions": len(probabilities),

        "mean_default_probability":
            float(probabilities.mean()),

        "median_default_probability":
            float(np.median(probabilities)),

        "probability_std":
            float(probabilities.std()),

        "predicted_default_rate":
            float((probabilities >= 0.36).mean()),

        "low_risk_rate":
            float((probabilities < 0.20).mean()),

        "moderate_risk_rate":
            float((
                (probabilities >= 0.20)
                & (probabilities < 0.50)
            ).mean()),

        "high_risk_rate":
            float((
                (probabilities >= 0.50)
                & (probabilities < 0.75)
            ).mean()),

        "very_high_risk_rate":
            float((probabilities >= 0.75).mean())
    }


def monitor_prediction_drift(
    reference_probabilities,
    current_probabilities
):

    reference_summary = summarize_predictions(
        reference_probabilities
    )

    current_summary = summarize_predictions(
        current_probabilities
    )

    psi = numerical_psi(
        pd.Series(reference_probabilities),
        pd.Series(current_probabilities)
    )

    return {
        "prediction_psi": psi,
        "drift_status": interpret_psi(psi),
        "reference_summary": reference_summary,
        "current_summary": current_summary
    }
