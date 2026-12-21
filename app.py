"""Part 8 – Streamlit loan default prediction (academic demo only)."""
from pathlib import Path
import json
import math
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"
FEATURES = ["Age", "Income", "Emp_length", "Amount", "Rate", "Percent_income",
            "Cred_length", "Home", "Intent", "Default"]
HOME = ["RENT", "MORTGAGE", "OWN", "OTHER"]
INTENT = ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"]
HOME_LABELS = {"RENT": "Rent", "MORTGAGE": "Mortgage", "OWN": "Own", "OTHER": "Other"}
INTENT_LABELS = {"PERSONAL": "Personal", "EDUCATION": "Education", "MEDICAL": "Medical",
                 "VENTURE": "Business / venture", "DEBTCONSOLIDATION": "Debt consolidation",
                 "HOMEIMPROVEMENT": "Home improvement"}


def make_customer(age, income, home, employment, intent, amount, rate, history, previous_default):
    """Use the same deterministic feature rules as Part 2 for a valid applicant."""
    if not (18 <= age <= 100):
        raise ValueError("Enter an age between 18 and 100.")
    if not (math.isfinite(income) and math.isfinite(amount) and income > 0 and amount > 0):
        raise ValueError("Income and loan amount must be positive, finite numbers.")
    if employment is not None and not (0 <= employment <= age):
        raise ValueError("Employment length must be between zero and the applicant's age.")
    if not (0 <= history <= age):
        raise ValueError("Credit history length cannot exceed age.")
    if rate is not None and not (math.isfinite(rate) and rate >= 0):
        raise ValueError("The proposed interest rate must be non-negative.")
    if home not in HOME or intent not in INTENT or previous_default not in ["N", "Y"]:
        raise ValueError("Select a valid category.")
    return pd.DataFrame([{
        "Age": age, "Income": income, "Emp_length": np.nan if employment is None else employment,
        "Amount": amount, "Rate": np.nan if rate is None else rate,
        "Percent_income": amount / income, "Cred_length": history,
        "Home": home, "Intent": intent, "Default": previous_default
    }], columns=FEATURES)


def predict_customer(bundle, customer):
    """Use the saved estimator and its validation-selected classification threshold."""
    if list(bundle["features"]) != list(customer.columns):
        raise ValueError("Customer fields do not match the trained model.")
    model = bundle["model"]
    if list(model.classes_) != [0, 1]:
        raise ValueError("Model target labels are unexpected.")
    probability = float(model.predict_proba(customer)[0, 1])
    threshold = float(bundle["threshold"])
    if not (0 <= probability <= 1 and 0 <= threshold <= 1):
        raise ValueError("Model returned an invalid probability or threshold.")
    return {"probability": probability, "threshold": threshold,
            "status": int(probability >= threshold), "name": bundle["name"]}


def main():
    import streamlit as st
    st.set_page_config(page_title="Loan default predictor", layout="wide")
    st.markdown("""
    <style>
    .block-container{max-width:1150px;padding-top:3.8rem}
    .hero{background:#102044;color:white;padding:26px 30px;border-radius:18px;margin-bottom:22px}
    .hero h1{font-size:2rem;color:white;padding:0 0 7px;letter-spacing:-.04em}
    .hero p{color:#dbe6ff;margin:0;font-size:1rem}
    [data-testid="stForm"],[data-testid="stVerticalBlockBorderWrapper"]{background:white;border-radius:16px}
    [data-testid="stForm"]{padding:22px}
    [data-testid="stMetricValue"]{color:#102044;font-weight:700}
    </style>
    <div class="hero"><h1>Loan default predictor</h1>
    <p>Enter a fictional loan application to see the estimated risk of default.</p></div>
    """, unsafe_allow_html=True)
    if not MODEL_PATH.is_file():
        st.error("Run notebooks 01–07 in order to create the model.")
        st.stop()

    @st.cache_resource
    def load(path, modified):
        return joblib.load(path)
    try:
        bundle = load(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    except Exception as error:
        st.error(f"Could not open the saved model. Run notebooks 01–07 in your environment. {error}")
        st.stop()

    form, panel = st.columns([1.45, 1], gap="large")
    with form, st.form("loan"):
        st.subheader("Customer details")
        a, b = st.columns(2)
        age = a.number_input("Age in years", 18, 100, 30)
        home = b.selectbox("Housing", HOME, format_func=HOME_LABELS.get)
        employment = a.number_input("Years employed", 0, 100, 4)
        history = b.number_input("Years of credit history", 0, 100, 5)
        missing_job = a.checkbox("Employment length unknown")
        previous = b.selectbox("Previous default on file", ["N","Y"],
                               format_func=lambda x: "Yes" if x=="Y" else "No")
        st.divider()
        st.subheader("Loan details")
        st.caption("Use the same currency for annual income and loan amount.")
        a, b = st.columns(2)
        income = a.number_input("Annual income", 1.0, 1000000000.0, 48000.0, step=1000.0)
        amount = b.number_input("Loan amount", 1.0, 1000000000.0, 12000.0, step=500.0)
        intent = a.selectbox("Loan purpose", INTENT, format_func=INTENT_LABELS.get)
        rate = b.number_input("Proposed interest rate (%)", 0.0, 100.0, 12.0, step=0.1)
        missing_rate = b.checkbox("Interest rate unknown")
        submit = st.form_submit_button("Estimate default risk", type="primary", use_container_width=True)

    with panel, st.container(border=True):
        st.subheader("Prediction")
        st.caption(bundle["name"] + "  ·  Results reflect the last submitted form.")
        if submit:
            try:
                customer = make_customer(age, income, home, None if missing_job else employment,
                                         intent, amount, None if missing_rate else rate, history, previous)
                result = predict_customer(bundle, customer)
            except ValueError as error:
                st.error(str(error))
            else:
                p, cutoff = result["probability"], result["threshold"]
                st.metric("Estimated probability of default", f"{p:.2%}")
                st.progress(p)
                if result["status"]:
                    st.warning("Class 1 · Predicted default")
                    st.write(f"The estimate meets or exceeds the {cutoff:.0%} threshold.")
                else:
                    st.info("Class 0 · Predicted non-default")
                    st.write(f"The estimate is below the {cutoff:.0%} threshold.")
                st.metric("Loan as a share of annual income", f"{amount/income:.1%}")
                if missing_job or missing_rate:
                    st.caption("The model uses training medians for values marked unknown.")
                if (not 4000<=income<=6000000 or not 500<=amount<=35000 or age<20 or
                    not 2<=history<=30 or (not missing_rate and not 5.42<=rate<=23.22)):
                    st.warning("Some values are outside the original data ranges. Treat this estimate with care.")
        else:
            st.write("Submit the form to see the predicted class and probability.")
            st.metric("Default threshold", f"{bundle['threshold']:.0%}")
        st.divider()
        st.markdown("**How to read the result**")
        st.write("The model predicts class 1 when the estimate reaches the threshold. Below it, the model predicts class 0.")
        st.caption("A prediction can be wrong. Class 0 does not prove that a loan will be fully repaid.")
    st.caption("CADT  ·  Fundamentals of Machine Learning  ·  Classroom demo only. Do not use for real lending decisions.")


if __name__ == "__main__":
    main()
