
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class LoanApplication(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    # --------------------------------------------------
    # Numerical features
    # --------------------------------------------------

    loan_amount: float = Field(ge=16500, le=3346500)

    property_value: float = Field(ge=8000, le=16508000)

    income: float = Field(ge=0, le=578580)

    Credit_Score: int = Field(ge=500, le=900)

    term: int = Field(ge=96, le=360)

    LTV: float = Field(ge=2.07, le=7831.25)

    dtir1: float = Field(ge=5, le=61)


    # --------------------------------------------------
    # Categorical features
    # --------------------------------------------------

    loan_limit: Literal["cf", "ncf"]

    Gender: Literal[
        "Female", "Joint", "Male", "Sex Not Available"
    ]

    approv_in_adv: Literal["nopre", "pre"]

    loan_type: Literal["type1", "type2", "type3"]

    loan_purpose: Literal["p1", "p2", "p3", "p4"]

    Credit_Worthiness: Literal["l1", "l2"]

    open_credit: Literal["nopc", "opc"]

    business_or_commercial: Literal["b/c", "nob/c"]

    Neg_ammortization: Literal["neg_amm", "not_neg"]

    interest_only: Literal["int_only", "not_int"]

    lump_sum_payment: Literal["lpsm", "not_lpsm"]

    construction_type: Literal["mh", "sb"]

    occupancy_type: Literal["ir", "pr", "sr"]

    Secured_by: Literal["home", "land"]

    total_units: Literal["1U", "2U", "3U", "4U"]

    co_applicant_credit_type: Literal["CIB", "EXP"]

    age: Literal[
        "25-34", "35-44", "45-54",
        "55-64", "65-74", "<25", ">74"
    ]

    submission_of_application: Literal["not_inst", "to_inst"]

    Region: Literal[
        "North", "North-East", "central", "south"
    ]

    Security_Type: Literal["Indriect", "direct"]
