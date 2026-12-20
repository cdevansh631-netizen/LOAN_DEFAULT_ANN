from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
CLEANED_DATA_PATH = APP_DIR / "cleaned.csv"

st.set_page_config(page_title="Loan Default Predictor", page_icon="🏦")
st.markdown(
    """
    <style>
    .stApp {
        background-color: #eaf3ff;
        color: #102a43;
        font-weight: 700;
    }
    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp p,
    .stApp label,
    .stApp [data-testid="stMarkdownContainer"] *,
    .stApp [data-testid="stWidgetLabel"] *,
    .stApp [data-baseweb="select"] *,
    .stApp input {
        color: #102a43 !important;
        font-weight: 700 !important;
    }
    .stApp input {
        color: #000 !important;
        -webkit-text-fill-color: #000 !important;
        background-color: #f8fafc !important;
        font-weight: 800 !important;
    }
    .stApp [data-testid="stNumberInput"] input,
    .stApp input[type="number"] {
        color: #000 !important;
        -webkit-text-fill-color: #000 !important;
        font-size: 1.05rem !important;
        font-weight: 800 !important;
        opacity: 1 !important;
    }
    .stApp [data-testid="stFormSubmitButton"] button,
    .stApp form button[type="submit"] {
        background: #dbeafe !important;
        background-color: #dbeafe !important;
        border: 1px solid #93c5fd !important;
    }
    .stApp [data-testid="stFormSubmitButton"] button *,
    .stApp form button[type="submit"] * {
        background: transparent !important;
        background-color: transparent !important;
        border: 0 !important;
    }
    .stApp [data-testid="stFormSubmitButton"] button,
    .stApp [data-testid="stFormSubmitButton"] button *,
    .stApp form button[type="submit"],
    .stApp form button[type="submit"] * {
        color: #000 !important;
        -webkit-text-fill-color: #000 !important;
        font-weight: 800 !important;
    }
    .stApp [data-testid="stFormSubmitButton"] button:hover,
    .stApp form button[type="submit"]:hover {
        background: #bfdbfe !important;
        background-color: #bfdbfe !important;
    }
    .stApp .prediction-result,
    .stApp .prediction-result * {
        background: #f8fafc !important;
        background-color: #f8fafc !important;
        color: #000 !important;
        -webkit-text-fill-color: #000 !important;
        font-weight: 800 !important;
    }
    .stApp .prediction-result {
        border: 1px solid #94a3b8 !important;
        border-radius: 0.5rem !important;
        padding: 0.9rem 1rem !important;
    }
    .stApp [data-testid="stAlert"] {
        background: #f8fafc !important;
        background-color: #f8fafc !important;
        border: 1px solid #94a3b8 !important;
    }
    .stApp [data-testid="stAlert"] > div {
        background: transparent !important;
        background-color: transparent !important;
    }
    .stApp [data-testid="stAlert"] [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stAlert"] [data-testid="stMarkdownContainer"] * {
        color: #000 !important;
        -webkit-text-fill-color: #000 !important;
        font-weight: 800 !important;
    }
    .stApp [data-testid="stCaptionContainer"] {
        color: #000 !important;
        font-weight: 700 !important;
    }
    .stApp [data-testid="stMetric"] {
        background: #f8fafc !important;
        border: 1px solid #cbd5e1 !important;
        padding: 0.75rem !important;
        border-radius: 0.5rem !important;
    }
    .stApp [data-testid="stMetric"] * {
        color: #000 !important;
        -webkit-text-fill-color: #000 !important;
        font-weight: 800 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Loan Default Predictor")
st.write(
    "Enter the loan details below to get a prediction from the trained model."
)

required_files = [
    MODEL_DIR / "scaler.pkl",
    MODEL_DIR / "encoder.pkl",
    MODEL_DIR / "preprocessing_columns.pkl",
    MODEL_DIR / "logistic_regression.pkl",
]

if not CLEANED_DATA_PATH.is_file():
    st.error(f"cleaned.csv was not found next to app.py: {CLEANED_DATA_PATH}")
    st.stop()

if not all(path.exists() for path in required_files):
    st.error("The model files are missing. Run the last code cell in Train.ipynb first.")
    st.stop()


@st.cache_resource
def load_model_files():
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    encoder = joblib.load(MODEL_DIR / "encoder.pkl")
    columns = joblib.load(MODEL_DIR / "preprocessing_columns.pkl")
    model = joblib.load(MODEL_DIR / "logistic_regression.pkl")
    return scaler, encoder, columns, model


scaler, encoder, columns, model = load_model_files()
numeric_columns = columns["numeric_columns"]
categorical_columns = columns["categorical_columns"]

# Use the training data to show reasonable example values and dropdown choices.
data = pd.read_csv(CLEANED_DATA_PATH)
input_values = {}

with st.form("loan_details"):
    st.subheader("Loan details")

    for column in numeric_columns:
        minimum = float(data[column].min())
        maximum = float(data[column].max())
        value = float(data[column].median())
        step = 1.0 if pd.api.types.is_integer_dtype(data[column]) else 0.01

        input_values[column] = st.number_input(
            column.replace("_", " "),
            min_value=minimum,
            max_value=maximum,
            value=value,
            step=step,
        )

    for column in categorical_columns:
        choices = sorted(data[column].dropna().unique().tolist())
        input_values[column] = st.selectbox(
            column.replace("_", " "), choices
        )

    submitted = st.form_submit_button("Predict")

if submitted:
    # Turn the answers into the same format used when training the model.
    input_row = pd.DataFrame([input_values])
    scaled_numbers = scaler.transform(input_row[numeric_columns])
    encoded_categories = encoder.transform(input_row[categorical_columns])

    feature_names = list(numeric_columns) + list(
        encoder.get_feature_names_out(categorical_columns)
    )
    prepared_input = pd.DataFrame(
        [list(scaled_numbers[0]) + list(encoded_categories[0])],
        columns=feature_names,
    )

    prediction = model.predict(prepared_input)[0]
    default_class_index = list(model.classes_).index(1)
    default_probability = model.predict_proba(prepared_input)[0][
        default_class_index
    ]

    st.subheader("Prediction")
    if prediction == 1:
        result_message = "The model predicts that this loan may default."
    else:
        result_message = "The model predicts that this loan may not default."
    st.markdown(
        f'<div class="prediction-result">{result_message}</div>',
        unsafe_allow_html=True,
    )

    st.metric("Estimated default probability", f"{default_probability:.1%}")
    st.caption("This is a machine-learning estimate, not financial advice.")
