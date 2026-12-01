
import numpy as np
import pandas as pd


EPSILON = 1e-6


def interpret_psi(psi):

    if psi < 0.10:
        return "STABLE"

    elif psi < 0.25:
        return "MODERATE DRIFT"

    return "SIGNIFICANT DRIFT"


def calculate_psi(expected, actual):

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    expected = np.maximum(expected, EPSILON)
    actual = np.maximum(actual, EPSILON)

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    psi = np.sum(
        (actual - expected)
        * np.log(actual / expected)
    )

    return float(psi)


def numerical_psi(reference, current, bins=10):

    reference = pd.to_numeric(
        reference, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    current = pd.to_numeric(
        current, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    valid_reference = reference.dropna()
    valid_current = current.dropna()

    if valid_reference.empty:
        return categorical_psi(
            reference, current
        )

    breakpoints = np.unique(
        np.quantile(
            valid_reference,
            np.linspace(0, 1, bins + 1)
        )
    )

    if len(breakpoints) < 2:
        return categorical_psi(
            reference, current
        )

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    reference_counts = np.histogram(
        valid_reference,
        bins=breakpoints
    )[0]

    current_counts = np.histogram(
        valid_current,
        bins=breakpoints
    )[0]

    # Monitor missing values separately
    reference_counts = np.append(
        reference_counts,
        reference.isna().sum()
    )

    current_counts = np.append(
        current_counts,
        current.isna().sum()
    )

    expected = reference_counts / len(reference)
    actual = current_counts / len(current)

    return calculate_psi(expected, actual)


def categorical_psi(reference, current):

    reference = reference.astype(
        "string"
    ).fillna("__MISSING__")

    current = current.astype(
        "string"
    ).fillna("__MISSING__")

    categories = sorted(
        set(reference.unique())
        | set(current.unique())
    )

    expected = reference.value_counts(
        normalize=True
    ).reindex(categories, fill_value=0)

    actual = current.value_counts(
        normalize=True
    ).reindex(categories, fill_value=0)

    return calculate_psi(
        expected.values,
        actual.values
    )


def detect_feature_drift(reference, current):

    if reference.empty or current.empty:
        raise ValueError(
            "Monitoring datasets cannot be empty."
        )

    results = []

    for feature in reference.columns:

        if feature not in current.columns:
            raise ValueError(
                f"Missing monitoring feature: {feature}"
            )

        if pd.api.types.is_numeric_dtype(
            reference[feature]
        ):

            psi = numerical_psi(
                reference[feature],
                current[feature]
            )

            feature_type = "Numerical"

        else:

            psi = categorical_psi(
                reference[feature],
                current[feature]
            )

            feature_type = "Categorical"

        results.append({
            "Feature": feature,
            "Feature_Type": feature_type,
            "PSI": psi,
            "Drift_Status": interpret_psi(psi),
            "Reference_Missing_Rate":
                reference[feature].isna().mean(),
            "Current_Missing_Rate":
                current[feature].isna().mean()
        })

    return pd.DataFrame(results).sort_values(
        "PSI",
        ascending=False
    ).reset_index(drop=True)
