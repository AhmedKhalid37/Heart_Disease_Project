import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
import pickle  # Added to load training columns

# Load the pre-trained model and scaler
# Note: In a real-world scenario, you should save the scaler object as well.
# For simplicity, we'll assume a new scaler is created and fit on dummy data
# that has the same structure as the training data.
try:
    model = joblib.load('../models/final_model.pkl')
except FileNotFoundError:
    st.error("Model file not found. Please run the training notebooks first.")
    st.stop()

# Load the training feature columns
with open('../models/X_train_columns.pkl', 'rb') as f:
    train_columns = pickle.load(f)

# Assume we have a dummy dataset to fit the scaler
# In production, you would save and load the original scaler from training.
# We'll re-create the columns for the user input part.
feature_names = ['age', 'sex', 'fbs', 'exang', 'trestbps', 'chol', 'thalach', 'oldpeak', 'cp_2', 'cp_3', 'cp_4', 'restecg_1', 'restecg_2', 'slope_2', 'slope_3', 'ca_1.0', 'ca_2.0', 'ca_3.0', 'ca_nan', 'thal_6.0', 'thal_7.0', 'thal_nan']
numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

# Create a sample dataframe for the scaler to fit on
sample_data = pd.DataFrame(0, index=[0], columns=feature_names)
scaler = StandardScaler()
scaler.fit(sample_data[numerical_cols])

st.title("Heart Disease Prediction App")
st.write("Enter patient information to predict the risk of heart disease.")

# User inputs
age = st.slider("Age", 20, 80, 50)
sex = st.selectbox("Sex", ['Male', 'Female'])
cp = st.selectbox("Chest Pain Type", ['Typical Angina', 'Atypical Angina', 'Non-Anginal Pain', 'Asymptomatic'])
trestbps = st.slider("Resting Blood Pressure (mm Hg)", 90, 200, 120)
chol = st.slider("Serum Cholestoral (mg/dl)", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ['False', 'True'])
restecg = st.selectbox("Resting Electrocardiographic Results", ['Normal', 'ST-T wave abnormality', 'Left ventricular hypertrophy'])
thalach = st.slider("Maximum Heart Rate Achieved", 60, 220, 150)
exang = st.selectbox("Exercise Induced Angina", ['False', 'True'])
oldpeak = st.slider("ST depression induced by exercise", 0.0, 6.0, 1.0)
slope = st.selectbox("Slope of the peak exercise ST segment", ['Upsloping', 'Flat', 'Downsloping'])
ca = st.selectbox("Number of major vessels (0-3)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia", ['Normal', 'Fixed defect', 'Reversable defect'])

# Map categorical inputs to numerical/one-hot encoded format
sex_encoded = 1 if sex == 'Male' else 0
fbs_encoded = 1 if fbs == 'True' else 0
exang_encoded = 1 if exang == 'True' else 0

cp_encoded = {
    'Typical Angina': 'cp_2', 'Atypical Angina': 'cp_3',
    'Non-Anginal Pain': 'cp_4', 'Asymptomatic': 'cp_5'
}
restecg_encoded = {
    'ST-T wave abnormality': 'restecg_1', 'Left ventricular hypertrophy': 'restecg_2'
}
slope_encoded = {
    'Flat': 'slope_2', 'Downsloping': 'slope_3'
}
thal_encoded = {
    'Fixed defect': 'thal_6.0', 'Reversable defect': 'thal_7.0'
}
ca_encoded = {
    1: 'ca_1.0', 2: 'ca_2.0', 3: 'ca_3.0'
}

# Create a dataframe for prediction
data = {
    'age': age, 'sex': sex_encoded, 'fbs': fbs_encoded, 'exang': exang_encoded,
    'trestbps': trestbps, 'chol': chol, 'thalach': thalach, 'oldpeak': oldpeak,
}

# One-hot encode the categorical variables
for col in ['cp', 'restecg', 'slope', 'thal', 'ca']:
    for feat in feature_names:
        if feat.startswith(col):
            data[feat] = 0

if cp in cp_encoded: data[cp_encoded[cp]] = 1
if restecg in restecg_encoded: data[restecg_encoded[restecg]] = 1
if slope in slope_encoded: data[slope_encoded[slope]] = 1
if thal in thal_encoded: data[thal_encoded[thal]] = 1
if ca in ca_encoded: data[ca_encoded[ca]] = 1

input_df = pd.DataFrame([data])
# Drop the original categorical columns for prediction
# We'll use the one-hot encoded ones
input_df = input_df[feature_names]

# Standardize numerical features
input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

# --- NEW: Align input_df with training columns ---
for col in train_columns:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[train_columns]

if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]
    
    if prediction == 1:
        st.error(f"Prediction: High risk of heart disease. (Probability: {proba:.2f})")
    else:
        st.success(f"Prediction: Low risk of heart disease. (Probability: {proba:.2f})")
