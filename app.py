import streamlit as st
import joblib
import numpy as np

st.set_page_config(
    page_title="Healthcare Disease Prediction Platform",
    page_icon="🏥",
    layout="wide"
)

model = joblib.load("diabetes_model.pkl")

st.title("🏥 Healthcare Disease Prediction Platform")
st.markdown("### Diabetes Risk Prediction Using Machine Learning")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0,
        max_value=20,
        value=0
    )

    glucose = st.number_input(
        "Glucose",
        min_value=0.0,
        value=120.0
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=0.0,
        value=70.0
    )

    skin_thickness = st.number_input(
        "Skin Thickness",
        min_value=0.0,
        value=20.0
    )

with col2:
    insulin = st.number_input(
        "Insulin",
        min_value=0.0,
        value=80.0
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        value=25.0
    )

    dpf = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        value=0.5
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=30
    )

st.markdown("---")

if st.button("Predict Diabetes Risk", use_container_width=True):

    data = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age
    ]])

    prediction = model.predict(data)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk of Diabetes")

st.markdown("---")

st.markdown(
    """
    ### Project Information
    
    - Machine Learning Model: Decision Tree Classifier
    - Dataset: Pima Indians Diabetes Dataset
    - Techniques Used:
        - Data Cleaning
        - Missing Value Handling
        - SMOTE
        - Classification
        - Model Evaluation
        - Streamlit Deployment
    """
)