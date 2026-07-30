import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load artifacts
preprocessor = joblib.load('preprocessor.pkl')
model = joblib.load('heart_disease_model.pkl')

st.title("❤️ Heart Disease Risk Predictor")
st.write("Enter patient metrics below to evaluate risk:")

# User Inputs
age = st.slider("Age", 20, 90, 50)
sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
cp = st.selectbox("Chest Pain Type (1: Typical, 2: Atypical, 3: Non-anginal, 4: Asymptomatic)", [1, 2, 3, 4])
trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
chol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.selectbox("Resting ECG Results", [0, 1, 2])
exang = st.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.slider("ST Depression Induced by Exercise", 0.0, 6.0, 1.0)
slope = st.selectbox("Slope of Peak Exercise ST Segment", [1, 2, 3])
ca = st.selectbox("Number of Major Vessels (0-3)", [0.0, 1.0, 2.0, 3.0])
thal = st.selectbox("Thalassemia (3: Normal, 6: Fixed Defect, 7: Reversable Defect)", [3.0, 6.0, 7.0])

if st.button("Predict Risk"):
    raw_input = pd.DataFrame([{
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
        'fbs': fbs, 'restecg': restecg, 'exang': exang, 'oldpeak': oldpeak,
        'slope': slope, 'ca': ca, 'thal': thal
    }])

    processed_input = preprocessor.transform(raw_input)
    prediction = model.predict(processed_input)[0]
    prob = model.predict_proba(processed_input)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk Detected! Estimated Probability: {prob*100:.1f}%")
    else:
        st.success(f"✅ Low Risk Detected. Estimated Probability: {prob*100:.1f}%")
