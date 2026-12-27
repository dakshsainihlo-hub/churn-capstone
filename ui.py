import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Churn predictor")
st.title("Customer churn predictor")
st.caption(
    "Portfolio demo trained on the public IBM Telco sample dataset. "
    "Not a business-ready model and not for real decisions."
)

with st.form("customer"):
    left, right = st.columns(2)
    with left:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12, step=1)
        charges = st.number_input(
            "Monthly charges (USD)", min_value=0.0, max_value=500.0, value=70.0, step=1.0
        )
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    with right:
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        tech = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
        payment = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
    submitted = st.form_submit_button("Predict")

if submitted:
    payload = {
        "tenure_months": int(tenure),
        "monthly_charges_usd": float(charges),
        "contract": contract,
        "internet_service": internet,
        "payment_method": payment,
        "tech_support": tech,
        "paperless_billing": paperless,
    }
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=60)
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API. Is it running?")
    except requests.exceptions.Timeout:
                st.error("The API took too long. It runs on free hosting and may be waking up. Wait 30 seconds and press Predict again.")
    else:
        if r.status_code == 200:
            result = r.json()
            st.metric("Churn probability", f"{result['churn_probability']:.0%}")
            if result["prediction"] == 1:
                st.warning("Predicted to churn: the probability is above the model's cut-off.")
            else:
                st.success("Predicted to stay: the probability is below the model's cut-off.")
            st.caption(
                "The cut-off is about 38%, not 50%. The model is tuned to catch more "
                "churners, which means more false alarms."
            )
            st.caption(f"Model version: {result['model_version']}")
        elif r.status_code == 422:
            st.error("The API rejected the input:")
            for item in r.json().get("detail", []):
                st.write(f"- {item['field']}: {item['message']}")
        else:
            st.error(f"Unexpected server error (status {r.status_code}).")