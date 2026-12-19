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
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "churn_model.pkl"
ZIP_PATH = BASE_DIR / "churn_model(2).zip"

# These are the exact feature names used when training the model.
FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


# =====================================
# LOAD THE SAVED RANDOM FOREST PIPELINE
# =====================================
@st.cache_resource
def load_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Prefer the ZIP archive so a stale or incomplete extracted model
    # cannot take precedence over the uploaded model.
    if ZIP_PATH.is_file():
        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            # Only accept the expected model file; do not extract
            # arbitrary archive paths.
            if "churn_model.pkl" not in archive.namelist():
                raise FileNotFoundError(
                    "The ZIP archive must contain churn_model.pkl "
                    "at its top level."
                )

            model_bytes = archive.read("churn_model.pkl")
            MODEL_PATH.write_bytes(model_bytes)

    elif not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Neither churn_model.zip nor models/churn_model.pkl was found. "
            "Upload churn_model.zip to the repository root."
        )

    loaded_model = joblib.load(MODEL_PATH)

    # Confirm that the saved object supports the expected prediction API.
    if not hasattr(loaded_model, "predict"):
        raise TypeError("The saved file is not a valid prediction model.")

    return loaded_model


try:
    model = load_model()
except Exception as error:
    st.error(f"Model loading error: {error}")
    st.info(
        "Check that churn_model.zip and requirements.txt are in the "
        "GitHub repository root, then reboot the Streamlit app."
    )
    st.stop()


# =====================================
# APPLICATION HEADER
# =====================================
st.title("📊 Customer Churn Prediction")
st.markdown(
    """
    Predict customer churn using a trained
    **Random Forest Machine Learning Model**.

    Enter customer information below to estimate the likelihood
    that a customer may leave the service.
    """
)
st.info("Complete the customer information form.")


# =====================================
# CUSTOMER INPUT FORM
# =====================================
with st.form("customer_form"):
    st.subheader("👤 Customer Information")

    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])

    tenure = st.number_input(
        "Tenure (Months)", min_value=0, max_value=72, value=12
    )

    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox(
        "Multiple Lines", ["Yes", "No", "No phone service"]
    )
    internet = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )
    security = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )
    backup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"]
    )
    device = st.selectbox(
        "Device Protection", ["Yes", "No", "No internet service"]
    )
    support = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )
    tv = st.selectbox(
        "Streaming TV", ["Yes", "No", "No internet service"]
    )
    movies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No internet service"]
    )
    contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

    monthly = st.number_input(
        "Monthly Charges", min_value=0.0, value=70.0
    )
    total = st.number_input(
        "Total Charges", min_value=0.0, value=840.0
    )

    submit = st.form_submit_button(
        "🔍 Predict Customer Churn",
        use_container_width=True
    )


# =====================================
# MAKE PREDICTION
# =====================================
if submit:
    customer = pd.DataFrame(
        [[
            gender,
            senior,
            partner,
            dependents,
            tenure,
            phone,
            multiple,
            internet,
            security,
            backup,
            device,
            support,
            tv,
            movies,
            contract,
            paperless,
            payment,
            monthly,
            total,
        ]],
        columns=FEATURE_COLUMNS,
    )

    try:
        prediction = model.predict(customer)[0]
        probabilities = model.predict_proba(customer)[0]

        # The training notebook maps No -> 0 and Yes -> 1.
        classifier = (
            model.named_steps["classifier"]
            if hasattr(model, "named_steps")
            and "classifier" in model.named_steps
            else model
        )
        classes = list(classifier.classes_)
        if 1 not in classes:
            raise ValueError(
                "The loaded model does not contain churn class 1."
            )
        churn_probability = float(probabilities[classes.index(1)])

        st.divider()
        st.subheader("📈 Prediction Results")

        if int(prediction) == 1:
            st.error("⚠️ High Risk: Customer is likely to leave.")
        else:
            st.success("✅ Low Risk: Customer is likely to stay.")

        st.metric(
            "Customer Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )
        st.progress(churn_probability)
        st.caption(
            "This percentage is the model's estimated probability "
            "that the customer will churn."
        )

    except Exception as error:
        st.error(f"Prediction error: {error}")
