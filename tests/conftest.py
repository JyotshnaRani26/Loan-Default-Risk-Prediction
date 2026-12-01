
import pytest


@pytest.fixture
def sample_application():

    return {
        "loan_amount": 296500,
        "property_value": 418000,
        "income": 5760,
        "Credit_Score": 699,
        "term": 360,
        "LTV": 75.12,
        "dtir1": 39,
        "loan_limit": "cf",
        "Gender": "Female",
        "approv_in_adv": "nopre",
        "loan_type": "type1",
        "loan_purpose": "p1",
        "Credit_Worthiness": "l1",
        "open_credit": "nopc",
        "business_or_commercial": "b/c",
        "Neg_ammortization": "neg_amm",
        "interest_only": "int_only",
        "lump_sum_payment": "lpsm",
        "construction_type": "mh",
        "occupancy_type": "ir",
        "Secured_by": "home",
        "total_units": "1U",
        "co_applicant_credit_type": "CIB",
        "age": "25-34",
        "submission_of_application": "not_inst",
        "Region": "North",
        "Security_Type": "Indriect"
    }
