
import numpy as np
import pandas as pd
import pytest

from api.schemas import LoanApplication
from api.preprocessing import prepare_input, FEATURE_ORDER


def test_input_shape(sample_application):

    application = LoanApplication(**sample_application)
    result = prepare_input(application)

    assert result.shape == (1, 30)


def test_feature_order(sample_application):

    application = LoanApplication(**sample_application)
    result = prepare_input(application)

    assert list(result.columns) == FEATURE_ORDER


def test_original_column_name(sample_application):

    application = LoanApplication(**sample_application)
    result = prepare_input(application)

    assert "co-applicant_credit_type" in result.columns
    assert "co_applicant_credit_type" not in result.columns


def test_loan_to_income(sample_application):

    application = LoanApplication(**sample_application)
    result = prepare_input(application)

    expected = 296500 / 5760

    assert result["Loan_to_Income"].iloc[0] == pytest.approx(expected)


def test_log_loan_to_income(sample_application):

    application = LoanApplication(**sample_application)
    result = prepare_input(application)

    expected = np.log1p(296500 / 5760)

    assert result["Loan_to_Income_log"].iloc[0] == pytest.approx(expected)


def test_income_to_property(sample_application):

    application = LoanApplication(**sample_application)
    result = prepare_input(application)

    expected = 5760 / 418000

    assert result["Income_to_Property"].iloc[0] == pytest.approx(expected)


def test_zero_income(sample_application):

    sample_application["income"] = 0

    application = LoanApplication(**sample_application)
    result = prepare_input(application)

    assert pd.isna(result["Loan_to_Income"].iloc[0])
    assert pd.isna(result["Loan_to_Income_log"].iloc[0])
    assert result["Income_to_Property"].iloc[0] == 0
