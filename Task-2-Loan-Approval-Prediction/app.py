"""Loan approval demo app.  Run with:  streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import MODEL_FEATURES, build_features

HERE = Path(__file__).parent

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦")


@st.cache_resource  # load the model once, not on every click
def load_model():
    return joblib.load(HERE / "model.joblib")


def describe_check(feature, value, limit, went_left):
    """Put one decision made by the tree into plain words."""
    side = "below" if went_left else "above"
    if feature == "cibil_score":
        return f"Credit score is {value:.0f}, {side} the cut-off of {limit + 0.5:.0f}" \
            if went_left else \
            f"Credit score is {value:.0f}, which meets the cut-off of {limit + 0.5:.0f}"
    if feature == "asset_to_loan_ratio":
        return f"Assets are worth {value:.2f} times the loan, {side} the cut-off of {limit:.2f}"
    if feature == "dti_ratio":
        return f"Loan is {value:.2f} times annual income, {side} the cut-off of {limit:.2f}"
    if feature == "loan_term":
        return f"Loan term is {value:.0f} years, {side} the cut-off of {limit:.0f}"
    return f"{feature} is {value:,.2f}, {side} the cut-off of {limit:,.2f}"


def explain(model, features):
    """List the checks this application passed through in the tree."""
    tree = model.tree_
    checks = []
    for node in model.decision_path(features).indices:
        if tree.children_left[node] == -1:  # a leaf: no more checks
            continue
        name = MODEL_FEATURES[tree.feature[node]]
        value = float(features.iloc[0][name])
        limit = float(tree.threshold[node])
        checks.append(describe_check(name, value, limit, value <= limit))
    return checks


model = load_model()

st.title("Loan Approval Predictor")
st.write(
    "Enter the details of a loan application to see whether the model "
    "would approve it. This is a learning project, not real lending advice."
)

with st.form("application"):
    left, right = st.columns(2)
    with left:
        st.subheader("Applicant and loan")
        cibil = st.slider("Credit score (CIBIL)", 300, 900, 650)
        income = st.number_input("Annual income (₹)", 200_000, 50_000_000, 5_000_000, 100_000)
        loan = st.number_input("Loan amount (₹)", 300_000, 200_000_000, 15_000_000, 100_000)
        term = st.select_slider("Loan term (years)", list(range(2, 21, 2)), 10)
        dependents = st.number_input("Number of dependents", 0, 5, 2)
    with right:
        st.subheader("Assets")
        residential = st.number_input("Residential assets (₹)", 0, None, 7_000_000, 100_000)
        commercial = st.number_input("Commercial assets (₹)", 0, None, 5_000_000, 100_000)
        luxury = st.number_input("Luxury assets (₹)", 0, None, 15_000_000, 100_000)
        bank = st.number_input("Bank assets (₹)", 0, None, 5_000_000, 100_000)
    submitted = st.form_submit_button("Check application", type="primary")

if submitted:
    application = pd.DataFrame([{
        "cibil_score": cibil,
        "income_annum": income,
        "loan_amount": loan,
        "loan_term": term,
        "dependents": dependents,
        "residential_assets_value": residential,
        "commercial_assets_value": commercial,
        "luxury_assets_value": luxury,
        "bank_asset_value": bank,
    }])
    features = build_features(application)

    if model.predict(features)[0] == 1:
        st.success("**Approved**: the model would approve this application.")
    else:
        st.error("**Rejected**: the model would reject this application.")

    st.subheader("Why the model decided this")
    for check in explain(model, features):
        st.markdown(f"- {check}")

    # In the training data, loans were 1.5 to 4 times annual income
    ratio = features.iloc[0]["dti_ratio"]
    if not 1.5 <= ratio <= 4.0 or income > 9_900_000:
        st.warning(
            "This application is unlike the data the model learned from "
            "(income up to ₹9.9 million, loans of 1.5 to 4 times income). "
            "Treat the result with extra caution."
        )

with st.expander("About this model"):
    st.markdown("""
- **Model:** Decision Tree, trained on 3,415 applications from a Kaggle dataset.
- **Test result:** all 854 unseen applications were classified correctly.
- **Why so high?** The approvals in this dataset follow a few fixed rules, and the
  tree found them. Real lending decisions are messier, so expect lower accuracy there.
- **An odd rule:** below a credit score of 550, short loans were approved only when the
  loan was about 3 times income or more. A real lender would usually do the opposite.
- **Dependents** are part of the model's inputs, but the trained tree does not use them.
""")
