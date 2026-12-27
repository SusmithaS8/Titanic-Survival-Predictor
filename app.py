
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Model features in the same order as Project 04
FEATURES = ["pclass", "sex", "age", "fare"]

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

# Application title
st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details below to predict the probability "
    "of survival using a trained Decision Tree model."
)

st.caption(
    "Educational project using the historical Titanic dataset. "
    "Predictions are estimates, not real-world decisions."
)

# Load model
try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Please add model.joblib to the project folder.")
    st.stop()
except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()

# Input fields
pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex_choice = st.radio(
    "Gender",
    ["Female", "Male"]
)

sex = 1 if sex_choice == "Female" else 0

age = st.slider(
    "Age",
    min_value=1,
    max_value=80,
    value=25
)

fare = st.slider(
    "Ticket Fare",
    min_value=0.0,
    max_value=500.0,
    value=30.0,
    step=1.0
)

# Prediction
if st.button("Predict Survival", type="primary"):

    input_data = pd.DataFrame(
        [[pclass, sex, age, fare]],
        columns=FEATURES
    )

    try:
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        survived_index = list(model.classes_).index(1)
        survival_probability = probabilities[survived_index] * 100

        st.subheader("Prediction Result")

        st.metric(
            "Survival Probability",
            f"{survival_probability:.2f}%"
        )

        if prediction == 1:
            st.success("The model predicts: Likely to Survive")
        else:
            st.warning("The model predicts: Unlikely to Survive")

    except Exception as e:
        st.error(f"Prediction error: {e}")
