import streamlit as st
import joblib
import shap
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Loan Default Risk Prediction",
    page_icon="💳",
    layout="wide"
)

# --------------------------------------------------
# Load trained ML artifacts
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "final_xgb_model.pkl"
PREPROCESSOR_PATH = APP_DIR / "models" / "preprocessor.pkl"

PORTFOLIO_PATH = (
    APP_DIR.parent / "Data" / "processed" / "portfolio_results.csv"
)


model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

# --------------------------------------------------
# SHAP explainer
# --------------------------------------------------

explainer = shap.TreeExplainer(model)

# --------------------------------------------------
# Prediction function
# --------------------------------------------------

def predict_risk(input_data):
    """
    Generate default probability, classification,
    risk score, risk category, and recommendation.
    """

    
    # Preprocess input
    processed_input = preprocessor.transform(input_data)

    # Predict probability of default
    default_probability = model.predict_proba(
        processed_input
    )[0, 1]

    # Final classification threshold
    classification_threshold = 0.36

    prediction = (
        1
        if default_probability >= classification_threshold
        else 0
    )

    # Risk score
    risk_score = 100 * (1 - default_probability)

    # Risk category
    if default_probability < 0.20:
        risk_category = "LOW"
    elif default_probability < 0.50:
        risk_category = "MODERATE"
    elif default_probability < 0.75:
        risk_category = "HIGH"
    else:
        risk_category = "VERY HIGH"

    # Business recommendation
    if default_probability < 0.20:
        recommendation = "APPROVE"
    elif default_probability < 0.50:
        recommendation = "MANUAL REVIEW"
    else:
        recommendation = "REJECT / MANUAL REVIEW"

    return {
        "processed_input": processed_input,
        "default_probability": default_probability,
        "prediction": prediction,
        "risk_score": risk_score,
        "risk_category": risk_category,
        "recommendation": recommendation
    }

# --------------------------------------------------
# Application
# --------------------------------------------------



# --------------------------------------------------
# Application Navigation
# --------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Individual Risk Assessment",
        "Portfolio Analytics"
    ]
)

if page == "Individual Risk Assessment":

    st.title("Loan Default Risk Prediction")
    st.subheader("Explainable Credit Risk Assessment")

    st.write(
        "Predict the probability of loan default, "
        "understand the applicant's risk, and review "
        "the model's explanations."
    )

    st.success("Model and preprocessing pipeline loaded successfully!")

    # Keep your existing Individual Risk Assessment code here:
    # 1. Numerical loan information
    # 2. Categorical loan information
    # 3. Feature engineering
    # 4. Create model input DataFrame
    # 5. Input validation
    # 6. Preprocessing
    # 7. Prediction button and SHAP explanation

else:

    st.title("Loan Portfolio Analytics")
    st.subheader("Portfolio-Level Credit Risk Overview")

    PORTFOLIO_PATH = (
        APP_DIR.parent / "data" / "processed" / "portfolio_results.csv"
    )

    if not PORTFOLIO_PATH.exists():
        st.error(
            "Portfolio results file not found. "
            "Please generate portfolio_results.csv first."
        )
        st.stop()

    portfolio = pd.read_csv(PORTFOLIO_PATH)

    # Portfolio summary
    total = len(portfolio)

    high_risk = portfolio["Risk_Category"].isin(
        ["HIGH", "VERY HIGH"]
    ).sum()

    approvals = (
        portfolio["Recommendation"] == "APPROVE"
    ).sum()

    manual_reviews = (
        portfolio["Recommendation"] == "MANUAL REVIEW"
    ).sum()

    reject_review = (
        portfolio["Recommendation"] == "REJECT / MANUAL REVIEW"
    ).sum()

    st.markdown("### Portfolio Summary")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Applications", f"{total:,}")
    c2.metric("High / Very High Risk", f"{high_risk:,}")
    c3.metric("High-Risk Share", f"{high_risk / total:.2%}")

    c4, c5, c6 = st.columns(3)

    c4.metric("Approve", f"{approvals:,}")
    c5.metric("Manual Review", f"{manual_reviews:,}")
    c6.metric("Reject / Review", f"{reject_review:,}")

    st.divider()

    # Risk category distribution
    st.markdown("### Risk Category Distribution")

    risk_order = ["LOW", "MODERATE", "HIGH", "VERY HIGH"]

    risk_counts = (
        portfolio["Risk_Category"]
        .value_counts()
        .reindex(risk_order, fill_value=0)
    )

    risk_chart = pd.DataFrame({
        "Risk Category": risk_counts.index,
        "Applications": risk_counts.values
    }).set_index("Risk Category")

    st.bar_chart(risk_chart)

    risk_table = pd.DataFrame({
        "Risk Category": risk_counts.index,
        "Applications": risk_counts.values,
        "Portfolio Share": [
            f"{count / total:.2%}"
            for count in risk_counts.values
        ]
    })

    st.dataframe(risk_table, use_container_width=True, hide_index=True)

    st.divider()

    # Recommendation distribution
    st.markdown("### Recommendation Distribution")

    recommendation_order = [
        "APPROVE",
        "MANUAL REVIEW",
        "REJECT / MANUAL REVIEW"
    ]

    recommendation_counts = (
        portfolio["Recommendation"]
        .value_counts()
        .reindex(recommendation_order, fill_value=0)
    )

    recommendation_chart = pd.DataFrame({
        "Recommendation": recommendation_counts.index,
        "Applications": recommendation_counts.values
    }).set_index("Recommendation")

    st.bar_chart(recommendation_chart)

    st.divider()

    # Probability distribution
    st.markdown("### Default Probability Distribution")

    st.bar_chart(
        portfolio["Default_Probability"].value_counts(
            bins=10, sort=False
        ).sort_index()
    )

    st.write(
        "Each bar represents the number of applications "
        "within a default-probability interval."
    )

    st.divider()

    # Inspect individual portfolio records
    st.markdown("### Portfolio Records")

    selected_category = st.selectbox(
        "Filter by Risk Category",
        ["ALL"] + risk_order
    )

    filtered = portfolio.copy()

    if selected_category != "ALL":
        filtered = filtered[
            filtered["Risk_Category"] == selected_category
        ]

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These are model-generated estimates and project-defined "
        "recommendations, not actual lending decisions or "
        "regulatory credit scores."
    )


# --------------------------------------------------
# Numerical loan information
# --------------------------------------------------

st.header("Loan & Financial Information")

col1, col2 = st.columns(2)

with col1:
    loan_amount = st.number_input(
        "Loan Amount",
        min_value=16500.0,
        max_value=3346500.0,
        value=296500.0,
        step=500.0
    )

    property_value = st.number_input(
        "Property Value",
        min_value=8000.0,
        max_value=16508000.0,
        value=418000.0,
        step=1000.0
    )

    income = st.number_input(
        "Income",
        min_value=0.0,
        max_value=578580.0,
        value=5760.0,
        step=100.0
    )

    Credit_Score = st.number_input(
        "Credit Score",
        min_value=500,
        max_value=900,
        value=699,
        step=1
    )

with col2:
    term = st.number_input(
        "Loan Term",
        min_value=96,
        max_value=360,
        value=360,
        step=12
    )

    LTV = st.number_input(
        "Loan-to-Value (LTV)",
        min_value=2.07,
        max_value=7831.25,
        value=75.12,
        step=0.01
    )

    dtir1 = st.number_input(
        "Debt-to-Income Ratio (DTIR)",
        min_value=5.0,
        max_value=61.0,
        value=39.0,
        step=1.0
    )

    # --------------------------------------------------
# Categorical loan information
# --------------------------------------------------

st.header("Loan & Borrower Information")

col1, col2 = st.columns(2)

with col1:
    loan_limit = st.selectbox(
        "Loan Limit",
        ["cf", "ncf"]
    )

    Gender = st.selectbox(
        "Gender",
        ["Female", "Joint", "Male", "Sex Not Available"]
    )

    approv_in_adv = st.selectbox(
        "Approval in Advance",
        ["nopre", "pre"]
    )

    loan_type = st.selectbox(
        "Loan Type",
        ["type1", "type2", "type3"]
    )

    loan_purpose = st.selectbox(
        "Loan Purpose",
        ["p1", "p2", "p3", "p4"]
    )

    Credit_Worthiness = st.selectbox(
        "Credit Worthiness",
        ["l1", "l2"]
    )

    open_credit = st.selectbox(
        "Open Credit",
        ["nopc", "opc"]
    )

    business_or_commercial = st.selectbox(
        "Business or Commercial Loan",
        ["b/c", "nob/c"]
    )

    Neg_ammortization = st.selectbox(
        "Negative Amortization",
        ["neg_amm", "not_neg"]
    )

    interest_only = st.selectbox(
        "Interest Only",
        ["int_only", "not_int"]
    )

with col2:
    lump_sum_payment = st.selectbox(
        "Lump Sum Payment",
        ["lpsm", "not_lpsm"]
    )

    construction_type = st.selectbox(
        "Construction Type",
        ["mh", "sb"]
    )

    occupancy_type = st.selectbox(
        "Occupancy Type",
        ["ir", "pr", "sr"]
    )

    Secured_by = st.selectbox(
        "Secured By",
        ["home", "land"]
    )

    total_units = st.selectbox(
        "Total Units",
        ["1U", "2U", "3U", "4U"]
    )

    co_applicant_credit_type = st.selectbox(
        "Co-applicant Credit Type",
        ["CIB", "EXP"]
    )

    age = st.selectbox(
        "Age Group",
        ["25-34", "35-44", "45-54", "55-64", "65-74", "<25", ">74"]
    )

    submission_of_application = st.selectbox(
        "Submission of Application",
        ["not_inst", "to_inst"]
    )

    Region = st.selectbox(
        "Region",
        ["North", "North-East", "central", "south"]
    )

    Security_Type = st.selectbox(
        "Security Type",
        ["Indriect", "direct"]
    )

    # --------------------------------------------------
# Feature engineering
# --------------------------------------------------

import numpy as np

Loan_to_Income = (
    loan_amount / income
    if income > 0
    else np.nan
)

Loan_to_Income_log = (
    np.log1p(Loan_to_Income)
    if pd.notna(Loan_to_Income)
    else np.nan
)

Income_to_Property = (
    income / property_value
    if property_value > 0
    else np.nan
)

# --------------------------------------------------
# Create model input DataFrame
# --------------------------------------------------

input_data = pd.DataFrame([{
    "loan_limit": loan_limit,
    "Gender": Gender,
    "approv_in_adv": approv_in_adv,
    "loan_type": loan_type,
    "loan_purpose": loan_purpose,
    "Credit_Worthiness": Credit_Worthiness,
    "open_credit": open_credit,
    "business_or_commercial": business_or_commercial,
    "loan_amount": loan_amount,
    "term": term,
    "Neg_ammortization": Neg_ammortization,
    "interest_only": interest_only,
    "lump_sum_payment": lump_sum_payment,
    "property_value": property_value,
    "construction_type": construction_type,
    "occupancy_type": occupancy_type,
    "Secured_by": Secured_by,
    "total_units": total_units,
    "income": income,
    "Credit_Score": Credit_Score,
    "co-applicant_credit_type": co_applicant_credit_type,
    "age": age,
    "submission_of_application": submission_of_application,
    "LTV": LTV,
    "Region": Region,
    "Security_Type": Security_Type,
    "dtir1": dtir1,
    "Loan_to_Income": Loan_to_Income,
    "Loan_to_Income_log": Loan_to_Income_log,
    "Income_to_Property": Income_to_Property
}])

st.subheader("Model Input Preview")
st.dataframe(input_data)

# --------------------------------------------------
# Input validation
# --------------------------------------------------

expected_features = [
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

if list(input_data.columns) == expected_features:
    st.success("Input structure validated: 30 features ready for preprocessing.")
else:
    st.error("Input structure mismatch detected.")

# --------------------------------------------------
# Apply saved preprocessing pipeline
# --------------------------------------------------

processed_input = preprocessor.transform(input_data)

st.subheader("⚙️ Preprocessing Check")

st.write(
    f"Raw input shape: {input_data.shape}"
)

st.write(
    f"Processed input shape: {processed_input.shape}"
)

st.success("Input successfully transformed by the saved preprocessing pipeline.")

# --------------------------------------------------
# Default prediction
# --------------------------------------------------

st.header("Risk Prediction")

# --------------------------------------------------
# Risk prediction
# --------------------------------------------------

if st.button("Predict Loan Default Risk", type="primary"):

    result = predict_risk(input_data)

    # SHAP explanation for this applicant
    shap_values = explainer(processed_input)

        # --------------------------------------------------
    # Aggregate SHAP values to original features
    # --------------------------------------------------

    transformed_feature_names = preprocessor.get_feature_names_out()

    original_features = input_data.columns.tolist()

    shap_array = shap_values.values[0]

    feature_contributions = {}

    # Match transformed features back to original features
    for original_feature in original_features:
        contribution = 0.0

        for i, transformed_name in enumerate(transformed_feature_names):

            clean_name = transformed_name.split("__", 1)[-1]

            if (
                clean_name == original_feature
                or clean_name.startswith(original_feature + "_")
                or clean_name == f"missingindicator_{original_feature}"
                or clean_name.startswith(
                    f"missingindicator_{original_feature}_"
                )
            ):
                contribution += shap_array[i]

        feature_contributions[original_feature] = contribution

    shap_df = pd.DataFrame(
        list(feature_contributions.items()),
        columns=["Feature", "SHAP"]
    )

    shap_df["Absolute_SHAP"] = shap_df["SHAP"].abs()

    shap_df = shap_df.sort_values(
        "Absolute_SHAP",
        ascending=False
    )

    # --------------------------------------------------
    # Display SHAP explanation
    # --------------------------------------------------
    st.subheader("Why did the model make this prediction?")

    top_features = shap_df.head(8)

    for _, row in top_features.iterrows():

        feature = row["Feature"]
        contribution = row["SHAP"]

        current_value = input_data[feature].iloc[0]

        if contribution > 0:
            st.error(
                f"**{feature}** | "
                f"Current value: `{current_value}` | "
                f"Contribution: +{contribution:.3f}"
            )
        else:
            st.success(
                f"**{feature}** | "
                f"Current value: `{current_value}` | "
                f"Contribution: {contribution:.3f}"
            )

    default_probability = result["default_probability"]
    prediction = result["prediction"]
    risk_score = result["risk_score"]
    risk_category = result["risk_category"]
    recommendation = result["recommendation"]

    st.metric(
        "Predicted Default Probability",
        f"{default_probability:.2%}"
    )

    if prediction == 1:
        st.error("⚠️ Model Classification: DEFAULT RISK")
    else:
        st.success("Model Classification: NON-DEFAULT RISK")

    st.metric(
        "Risk Score",
        f"{risk_score:.2f} / 100"
    )

    st.metric(
        "Risk Category",
        risk_category
    )

    st.subheader("Recommendation")

    if recommendation == "APPROVE":
        st.success(f"Recommendation: {recommendation}")
    elif recommendation == "MANUAL REVIEW":
        st.warning(f"Recommendation: {recommendation}")
    else:
        st.error(f"Recommendation: {recommendation}")