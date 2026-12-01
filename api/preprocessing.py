
import numpy as np
import pandas as pd

from api.schemas import LoanApplication


# Expected feature order used during model training

FEATURE_ORDER = [
    "loan_limit",
    "Gender",
    "approv_in_adv",
    "loan_type",
    "loan_purpose",
    "Credit_Worthiness",
    "open_credit",
    "business_or_commercial",
    "loan_amount",
    "term",
    "Neg_ammortization",
    "interest_only",
    "lump_sum_payment",
    "property_value",
    "construction_type",
    "occupancy_type",
    "Secured_by",
    "total_units",
    "income",
    "Credit_Score",
    "co-applicant_credit_type",
    "age",
    "submission_of_application",
    "LTV",
    "Region",
    "Security_Type",
    "dtir1",
    "Loan_to_Income",
    "Loan_to_Income_log",
    "Income_to_Property"
]


def prepare_input(application: LoanApplication) -> pd.DataFrame:

    # Convert validated Pydantic object into a dictionary
    data = application.model_dump()

    data["co-applicant_credit_type"] = data.pop(
    "co_applicant_credit_type"
    )
    income = data["income"]
    loan_amount = data["loan_amount"]
    property_value = data["property_value"]

    # Feature 1: Loan-to-Income Ratio
    data["Loan_to_Income"] = (
        loan_amount / income
        if income > 0
        else np.nan
    )

    # Feature 2: Log-transformed Loan-to-Income Ratio
    data["Loan_to_Income_log"] = (
        np.log1p(data["Loan_to_Income"])
        if pd.notna(data["Loan_to_Income"])
        else np.nan
    )

    # Feature 3: Income-to-Property Ratio
    data["Income_to_Property"] = (
        income / property_value
        if property_value > 0
        else np.nan
    )

    # Create DataFrame with the correct feature order
    input_df = pd.DataFrame([data], columns=FEATURE_ORDER)

    return input_df
