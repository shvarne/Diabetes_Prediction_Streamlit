# Diabetes_Prediction_web_app.py
# -*- coding: utf-8 -*-

import numpy as np
import pickle
import streamlit as st

# Load trained model
loaded_model = pickle.load(open(
    'D:/Generative AI (Ml, Dl, etc)/Machine Learning Algos and Practice/Diabetes prediction Project/trained_model.sav','rb'))

# OPTIONAL: load scaler if used during training
scaler = pickle.load(open('D:/Generative AI (Ml, Dl, etc)/Machine Learning Algos and Practice/Diabetes prediction Project/scaler.sav','rb'))

# Prediction function
def diabetes_prediction(input_data):
    # Convert input to NumPy array and reshape
    input_data = np.asarray(input_data).reshape(1, -1)

    # OPTIONAL: apply scaler if used
    input_data = scaler.transform(input_data)

    # Predict
    prediction = loaded_model.predict(input_data)

    if prediction[0] == 0:
        return 'The person is Non-Diabetic'
    else:
        return 'The person is Diabetic'

# Main app
def main():
    st.title('Diabetes Prediction Web App')

    # User input fields with realistic defaults
    Pregnancies = st.number_input('Number of Pregnancies', min_value=0, value=2)
    Glucose = st.number_input('Glucose level', min_value=0, value=120)
    BloodPressure = st.number_input('Blood Pressure value', min_value=0, value=70)
    SkinThickness = st.number_input('Skin Thickness value', min_value=0, value=20)
    Insulin = st.number_input('Insulin level', min_value=0, value=80)
    BMI = st.number_input('BMI value', min_value=0.0, value=25.0)
    DiabetesPedigreeFunction = st.number_input('Diabetes Pedigree function', min_value=0.0, value=0.5)
    Age = st.number_input('Age of person', min_value=0, value=30)

    diagnosis = None

    # Button for prediction
    if st.button('Diabetes test result'):
        diagnosis = diabetes_prediction([
            Pregnancies, Glucose, BloodPressure, SkinThickness,
            Insulin, BMI, DiabetesPedigreeFunction, Age
        ])

    if diagnosis:
        st.success(diagnosis)

# Run app
if __name__ == '__main__':
    main()
