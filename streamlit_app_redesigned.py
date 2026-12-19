import io
import zipfile
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "churn_model.pkl"
ZIP_PATH = BASE_DIR / "churn_model(2).zip"

FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]


# ---------------------------------------------------------
# PROFESSIONAL STYLING
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: #f4f7fb;
    }
    [data-testid="stHeader"] {
        background: rgba(244,247,251,0.92);
    }
    [data-testid="stSidebar"] {
        background: #10243a;
    }
    [data-testid="stSidebar"] * {
        color: #edf4fb !important;
    }
    .brand {
        font-family: 'Manrope', sans-serif;
        font-size: 1.22rem;
        font-weight: 800;
        letter-spacing: -0.4px;
        color: #ffffff;
        padding: 0.4rem 0 0.15rem 0;
    }
    .brand-sub {
        color: #b7c9d9;
        font-size: 0.78rem;
        margin-bottom: 1.6rem;
    }
    .hero {
        background: linear-gradient(120deg, #10243a 0%, #17415b 65%, #087f83 100%);
        padding: 2rem 2.1rem;
        border-radius: 20px;
        color: white;
        margin: 0.4rem 0 1.35rem 0;
        box-shadow: 0 12px 28px rgba(16,36,58,0.13);
    }
    .hero h1 {
        font-family: 'Manrope', sans-serif;
        color: white;
        font-size: clamp(1.8rem, 3vw, 2.55rem);
        font-weight: 800;
        margin: 0.15rem 0 0.45rem 0;
        line-height: 1.15;
    }
    .hero p {
        color: #d8e8f1;
        font-size: 1rem;
        max-width: 760px;
        margin: 0;
    }
    .eyebrow {
        color: #77e0d4;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1.7px;
        text-transform: uppercase;
    }
    .section-title {
        font-family: 'Manrope', sans-serif;
        color: #142b42;
        font-size: 1.22rem;
        font-weight: 800;
        margin: 0.55rem 0 0.15rem 0;
    }
    .section-help {
        color: #64758a;
        font-size: 0.9rem;
        margin-bottom: 0.9rem;
    }
    .panel {
        background: #ffffff;
        border: 1px solid #e4ebf2;
        border-radius: 16px;
        padding: 1.1rem 1.2rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 4px 14px rgba(16,36,58,0.035);
    }
    .small-label {
        color: #708196;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
    }
    .big-number {
        color: #142b42;
        font-family: 'Manrope', sans-serif;
        font-size: 1.55rem;
        font-weight: 800;
        margin-top: 0.15rem;
    }
    .result-card {
        background: white;
        border: 1px solid #e2eaf1;
        border-radius: 18px;
        padding: 1.35rem;
        box-shadow: 0 8px 24px rgba(16,36,58,0.06);
    }
    .result-kicker {
        color: #6c7d90;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 700;
    }
    .result-value {
        font-family: 'Manrope', sans-serif;
        color: #142b42;
        font-size: 1.7rem;
        font-weight: 800;
        margin: 0.25rem 0;
    }
    div.stButton > button, div.stFormSubmitButton > button {
        background: #087f83;
        color: white;
        border: 0;
        border-radius: 10px;
        min-height: 2.8rem;
        font-weight: 700;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        background: #06696d;
        color: white;
        border: 0;
    }
    div[data-testid="stForm"] {
        background: white;
        border: 1px solid #e4ebf2;
        border-radius: 16px;
        padding: 1.2rem 1.25rem 0.8rem 1.25rem;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e4ebf2;
        padding: 1rem;
        border-radius: 14px;
    }
    .footer {
        color: #8795a5;
        font-size: 0.78rem;
        text-align: center;
        padding: 1.6rem 0 0.7rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    """Load the trained sklearn pipeline from the ZIP or model folder."""
    if ZIP_PATH.is_file():
        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            candidates = [
                name for name in archive.namelist()
                if Path(name).name == "churn_model.pkl"
            ]
            if len(candidates) != 1:
                raise FileNotFoundError(
                    "churn_model.zip must contain exactly one churn_model.pkl file."
                )
            model_bytes = archive.read(candidates[0])
            return joblib.load(io.BytesIO(model_bytes))

    if MODEL_PATH.is_file():
        return joblib.load(MODEL_PATH)

    raise FileNotFoundError(
        "Model not found. Upload churn_model.zip to the repository root, "
        "or put churn_model.pkl inside the models folder."
    )


try:
    model = load_model()
    MODEL_READY = True
    MODEL_ERROR = ""
except Exception as exc:
    model = None
    MODEL_READY = False
    MODEL_ERROR = str(exc)


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">📡 Churn Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">CUSTOMER RETENTION ANALYTICS</div>', unsafe_allow_html=True)
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Predict churn", "About the project"],
        label_visibility="visible",
    )
    st.markdown("---")
    if MODEL_READY:
        st.success("Prediction model loaded")
    else:
        st.error("Model unavailable")
    st.caption("Machine Learning • Random Forest")
    st.markdown("---")
    st.caption("Academic project")
    st.caption("Tech4Youth · Tech Quest Academy")


# ---------------------------------------------------------
# REUSABLE HEADER
# ---------------------------------------------------------
def page_hero(title, description, eyebrow="CUSTOMER ANALYTICS"):
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_churn_probability(prediction, probabilities):
    """Find the probability belonging to churn class 1, not a fixed column."""
    classifier = (
        model.named_steps["classifier"]
        if hasattr(model, "named_steps") and "classifier" in model.named_steps
        else model
    )
    classes = list(getattr(classifier, "classes_", []))
    if 1 not in classes:
        raise ValueError("The loaded model does not contain churn class 1.")
    return float(probabilities[classes.index(1)])


# ---------------------------------------------------------
# OVERVIEW PAGE
# ---------------------------------------------------------
if page == "Overview":
    page_hero(
        "Understand churn. Protect relationships.",
        "An interactive machine-learning tool that estimates whether a telecom customer may leave, "
        "helping teams identify customers who may need attention.",
        "PREDICTIVE CUSTOMER RETENTION",
    )

    if not MODEL_READY:
        st.error(f"Model loading error: {MODEL_ERROR}")
        st.info(
            "Check that churn_model.zip and requirements.txt are in the GitHub "
            "repository root, then reboot the Streamlit app."
        )

    st.markdown('<div class="section-title">Your workspace</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-help">Choose an area to continue.</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="panel"><div class="small-label">01 · ANALYSE</div>'
            '<div class="big-number">Customer profile</div>'
            '<p>Enter customer details, services and billing information.</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="panel"><div class="small-label">02 · PREDICT</div>'
            '<div class="big-number">Churn likelihood</div>'
            '<p>Use the trained Random Forest pipeline to estimate churn.</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="panel"><div class="small-label">03 · ACT</div>'
            '<div class="big-number">Retention insight</div>'
            '<p>Review practical suggestions based on the customer profile.</p></div>',
            unsafe_allow_html=True,
        )

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="section-title">About this solution</div>', unsafe_allow_html=True)
        st.write(
            "This project uses a supervised machine-learning classification pipeline. "
            "Customer information is cleaned and transformed by the saved preprocessing "
            "pipeline before the Random Forest classifier makes a prediction."
        )
    with right:
        st.markdown('<div class="section-title">Model information</div>', unsafe_allow_html=True)
        st.metric("Algorithm", "Random Forest")
        st.metric("Input features", "19")
    st.info("Select **Predict churn** in the sidebar to assess an individual customer.")


# ---------------------------------------------------------
# PREDICTION PAGE
# ---------------------------------------------------------
elif page == "Predict churn":
    page_hero(
        "Customer churn assessment",
        "Complete the customer profile below. The model will estimate the likelihood "
        "that this customer will discontinue the service.",
        "PREDICTION WORKSPACE",
    )

    if not MODEL_READY:
        st.error(f"Model loading error: {MODEL_ERROR}")
        st.info("Please check the model ZIP and the dependencies in your GitHub repository.")
        st.stop()

    st.markdown('<div class="section-title">Customer profile</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-help">All fields describe one customer. '
        "Use actual customer account information where available.</div>",
        unsafe_allow_html=True,
    )

    with st.form("customer_churn_form"):
        st.markdown("#### 1. Personal information")
        a, b, c, d = st.columns(4)
        with a:
            gender = st.selectbox("Gender", ["Female", "Male"])
        with b:
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        with c:
            partner = st.selectbox("Has a partner?", ["Yes", "No"])
        with d:
            dependents = st.selectbox("Has dependents?", ["Yes", "No"])

        st.markdown("---")
        st.markdown("#### 2. Service information")
        a, b, c = st.columns(3)
        with a:
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox(
                "Multiple lines",
                ["No", "Yes", "No phone service"],
            )
        with b:
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox(
                "Online security",
                ["No", "Yes", "No internet service"],
            )
        with c:
            backup = st.selectbox(
                "Online backup",
                ["No", "Yes", "No internet service"],
            )
            device = st.selectbox(
                "Device protection",
                ["No", "Yes", "No internet service"],
            )

        a, b, c = st.columns(3)
        with a:
            support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        with b:
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        with c:
            movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])

        st.markdown("---")
        st.markdown("#### 3. Contract and billing")
        a, b, c = st.columns(3)
        with a:
            contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
        with b:
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        with c:
            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        a, b, c = st.columns(3)
        with a:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12, step=1)
        with b:
            monthly = st.number_input("Monthly charges", min_value=0.0, value=70.0, step=1.0)
        with c:
            total = st.number_input("Total charges", min_value=0.0, value=840.0, step=10.0)

        submitted = st.form_submit_button("✦  Analyse customer churn", use_container_width=True)

    if submitted:
        customer = pd.DataFrame(
            [[
                gender, int(senior), partner, dependents, int(tenure),
                phone, multiple, internet, security, backup, device, support,
                tv, movies, contract, paperless, payment, float(monthly), float(total),
            ]],
            columns=FEATURE_COLUMNS,
        )

        try:
            prediction = int(model.predict(customer)[0])
            if not hasattr(model, "predict_proba"):
                raise TypeError("The saved model does not support probability estimates.")
            probabilities = model.predict_proba(customer)[0]
            churn_probability = get_churn_probability(prediction, probabilities)

            st.markdown("---")
            st.markdown('<div class="section-title">Prediction report</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-help">The result below is generated by your trained model '
                'from the information entered above.</div>',
                unsafe_allow_html=True,
            )

            risk = (
                "High" if churn_probability >= 0.60
                else "Moderate" if churn_probability >= 0.30
                else "Low"
            )
            result_col, score_col = st.columns([1.1, 1])
            with result_col:
                if prediction == 1:
                    st.error("⚠️ Model prediction: Customer is likely to churn")
                else:
                    st.success("✓ Model prediction: Customer is likely to stay")
                st.markdown(
                    f'<div class="result-card"><div class="result-kicker">Estimated risk level</div>'
                    f'<div class="result-value">{risk} risk</div>'
                    f'<div style="color:#718096;font-size:0.88rem;">Risk band is based on the estimated probability.</div></div>',
                    unsafe_allow_html=True,
                )
            with score_col:
                st.markdown(
                    f'<div class="result-card"><div class="result-kicker">Churn probability</div>'
                    f'<div class="result-value">{churn_probability:.1%}</div>'
                    f'<div style="color:#718096;font-size:0.88rem;">Estimated likelihood of churn</div></div>',
                    unsafe_allow_html=True,
                )
                st.progress(max(0.0, min(1.0, churn_probability)))

            st.markdown("#### Suggested retention actions")
            suggestions = []
            if contract == "Month-to-month":
                suggestions.append("Consider offering a suitable longer-term contract with clear benefits.")
            if tenure < 12:
                suggestions.append("Provide extra onboarding support during the customer's first year.")
            if payment == "Electronic check":
                suggestions.append("Offer information about convenient automatic payment options.")
            if support == "No":
                suggestions.append("Explain the available technical support options.")
            if internet == "Fiber optic" and monthly >= 80:
                suggestions.append("Review the customer's plan value and whether a better-fitting package is available.")
            if not suggestions:
                suggestions.append("Consider a customer satisfaction check-in and review recent service interactions.")
            for suggestion in suggestions[:4]:
                st.markdown(f"- {suggestion}")

            st.caption(
                "Important: This is a machine-learning estimate, not a guarantee that a customer will leave. "
                "Use it alongside customer feedback and business context."
            )

        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")


# ---------------------------------------------------------
# ABOUT PAGE
# ---------------------------------------------------------
else:
    page_hero(
        "The project behind the prediction",
        "A supervised machine-learning project focused on understanding customer churn "
        "and supporting better customer-retention decisions.",
        "PROJECT INFORMATION",
    )
    st.markdown('<div class="section-title">Project objective</div>', unsafe_allow_html=True)
    st.write(
        "The objective is to predict whether a telecommunications customer is likely to "
        "leave the service using customer demographics, account tenure, subscribed services "
        "and billing information."
    )

    st.markdown('<div class="section-title">Machine-learning workflow</div>', unsafe_allow_html=True)
    steps = [
        ("01", "Data exploration", "Review dataset dimensions, feature types and churn distribution."),
        ("02", "Data preparation", "Convert TotalCharges to numeric and handle missing values in the pipeline."),
        ("03", "Preprocessing", "Impute missing values, scale numerical features and one-hot encode categorical features."),
        ("04", "Model training", "Compare Logistic Regression and Random Forest classifiers."),
        ("05", "Evaluation", "Assess accuracy, precision, recall, F1-score and the confusion matrix."),
        ("06", "Deployment", "Load the saved preprocessing-and-model pipeline in this Streamlit application."),
    ]
    for number, heading, detail in steps:
        st.markdown(
            f'<div class="panel"><span style="color:#087f83;font-weight:800;">{number}</span>'
            f'<span style="color:#142b42;font-weight:800;margin-left:12px;">{heading}</span>'
            f'<div style="color:#64758a;margin:6px 0 0 32px;">{detail}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Model and evaluation</div>', unsafe_allow_html=True)
    st.write(
        "The deployed artifact is the saved Random Forest pipeline. The preprocessing "
        "steps are stored with the classifier so that incoming customer records receive "
        "the same transformations used during training."
    )
    st.info(
        "The notebook contains the model comparison and evaluation results. "
        "The deployed application uses the selected saved pipeline for predictions."
    )

st.markdown(
    '<div class="footer">Customer Churn Intelligence · Supervised Machine Learning Project · Tech4Youth</div>',
    unsafe_allow_html=True,
)
