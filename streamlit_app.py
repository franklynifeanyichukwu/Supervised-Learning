
import streamlit as st
import pandas as pd
import joblib
import zipfile
from pathlib import Path

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
ZIP_PATH = BASE_DIR / "churn_model.zip"


# =====================================
# LOAD RANDOM FOREST MODEL
# =====================================

@st.cache_resource
def load_model():

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not MODEL_PATH.exists():

        if not ZIP_PATH.exists():
            raise FileNotFoundError(
                "churn_model.zip was not found."
            )

        with zipfile.ZipFile(ZIP_PATH, "r") as zip_file:

            model_files = [
                name for name in zip_file.namelist()
                if name.endswith("churn_model.pkl")
            ]

            if not model_files:
                raise FileNotFoundError(
                    "Model file not found inside ZIP."
                )

            with zip_file.open(model_files[0]) as file:
                MODEL_PATH.write_bytes(file.read())

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()


# =====================================
# APPLICATION HEADER
# =====================================

st.title("📊 Customer Churn Prediction")

st.markdown(
    """
    Predict customer churn using a trained
    **Random Forest Machine Learning Model**.

    Enter customer information below to estimate
    the likelihood of customer churn.
    """
)

st.info("Complete the customer information form.")


# =====================================
# CUSTOMER INPUT FORM
# =====================================

with st.form("customer_form"):

    st.subheader("👤 Customer Information")

    gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen", [0, 1]
    )

    partner = st.selectbox(
        "Partner", ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents", ["Yes", "No"]
    )

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

    phone = st.selectbox(
        "Phone Service", ["Yes", "No"]
    )

    multiple = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    paperless = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0
    )

    submit = st.form_submit_button(
        "🔍 Predict Customer Churn",
        use_container_width=True
    )


# =====================================
# RANDOM FOREST PREDICTION
# =====================================

if submit:

    customer = pd.DataFrame([{

        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total

    }])

    try:

        prediction = model.predict(customer)[0]

        st.divider()
        st.subheader("📈 Prediction Results")

        if prediction == 1:

            st.error(
                "⚠️ High Risk: Customer is likely to leave."
            )

        else:

            st.success(
                "✅ Low Risk: Customer is likely to stay."
            )

        # Probability calculation
        probabilities = model.predict_proba(customer)[0]

        # Find the probability belonging to churn class 1
        churn_index = list(model.classes_).index(1)

        probability = probabilities[churn_index]

        st.metric(
            "Customer Churn Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        st.caption(
            "Probability is the model's estimated likelihood "
            "that the customer will churn."
        )

    except Exception as error:

        st.error(
            f"Prediction error: {error}"
)
    
