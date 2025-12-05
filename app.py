import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Set page config

# Set page config with a custom icon and layout
st.set_page_config(page_title="Low Birth Weight Risk", page_icon="👶", layout="wide")

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        background-color: #ff4b4b;
        color: white;
        height: 3em;
        border-radius: 10px;
    }
    .reportview-container .main .block-container{
        padding-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

st.title("👶 Low Birth Weight Risk Prediction")
st.markdown("### AI-Powered Maternal Health Risk Assessment")
st.markdown("---")

# Load and process data
@st.cache_data
def load_and_train_model():
    try:
        df = pd.read_csv('final_dataset.csv')
    except FileNotFoundError:
        st.error("⚠️ Error: 'final_dataset.csv' not found. Please place the dataset in the correct directory.")
        return None, None

    # Preprocessing
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].mean(), inplace=True)

    # Encode target
    le = LabelEncoder()
    if 'risk_level' in df.columns:
        df['risk_level'] = le.fit_transform(df['risk_level'])
        target_names = le.classes_
    else:
        st.error("Target column 'risk_level' not found in dataset.")
        return None, None

    # features and target
    X = df.drop('risk_level', axis=1)
    y = df['risk_level']

    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, target_names, accuracy

model, target_names, accuracy = load_and_train_model()

if model:
    # Sidebar for Model Info
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3063/3063321.png", width=100) # Placeholder medical icon
        st.header("Model Performance")
        st.metric(label="Model Accuracy", value=f"{accuracy*100:.1f}%")
        st.info("This model uses a Decision Tree Classifier trained on maternal health data.")
        st.markdown("---")
        st.markdown("By **Harsha Vardhan**")

    # Main Input Area
    with st.container():
        st.subheader("📝 Patient Vitals Entry")
        st.write("Please enter the following details accurately.")
        
        col1, col2, col3 = st.columns(3, gap="medium")
        
        with col1:
            st.markdown("##### 👤 Personal Info")
            age = st.slider("Age", 10, 70, 30)
            bmi = st.number_input("BMI", 0.0, 60.0, 22.0, step=0.1)
            blood_pressure = st.slider("Blood Pressure (Systolic)", 60, 200, 120)
            glucose = st.number_input("Blood Glucose", 50, 300, 100)

        with col2:
            st.markdown("##### ❤️ Vitals")
            heart_rate = st.slider("Heart Rate (bpm)", 40, 150, 80)
            body_temp = st.number_input("Body Temperature (°C)", 30.0, 42.0, 37.0, step=0.1)
            oxygen_saturation = st.slider("Oxygen Saturation (%)", 50, 100, 98)
            hemoglobin = st.number_input("Hemoglobin (g/dL)", 5.0, 20.0, 12.0, step=0.1)

        with col3:
            st.markdown("##### 🤰 Pregnancy Details")
            gestational_age_weeks = st.slider("Gestational Age (Weeks)", 0, 42, 20)
            parity = st.number_input("Parity (No. of previous births)", 0, 10, 0)
            insulin = st.number_input("Insulin Levels", 0.0, 100.0, 10.0, step=1.0)

    st.markdown("---")
    
    # Prediction Section
    col_submit, col_result = st.columns([1, 2])
    
    with col_submit:
        st.write("") # Spacing
        st.write("")
        predict_btn = st.button("🔍 Predict Risk Level")
        
    if predict_btn:
        input_data = np.array([[age, bmi, blood_pressure, glucose, heart_rate, body_temp, 
                                hemoglobin, insulin, oxygen_saturation, gestational_age_weeks, parity]])
        
        prediction_index = model.predict(input_data)[0]
        prediction_label = target_names[prediction_index]
        
        with col_result:
            if prediction_label == 'at_risk' or str(prediction_label) == '1': # Adjust based on dataset
                st.error(f"⚠️ **Prediction: AT RISK**")
                st.write("This patient requires immediate medical attention and careful monitoring.")
            else:
                st.success(f"✅ **Prediction: Low Risk / Normal**")
                st.write("This patient appears to be in a safe range.")

else:
    st.warning("Model training failed. Please check your data.")
