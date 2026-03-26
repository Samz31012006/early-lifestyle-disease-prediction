import streamlit as st
import requests
import json

# Set page config
st.set_page_config(
    page_title="Early Lifestyle Disease Risk Predictor",
    page_icon="🏥",
    layout="wide"
)

# Title and description
st.title("Early Lifestyle Disease Risk Prediction")
st.markdown("""
This app predicts your risk for diabetes and hypertension based on lifestyle factors 
and provides personalized preventive health recommendations.
""")

# Sidebar for model selection
st.sidebar.header("Model Selection")
model_type = st.sidebar.selectbox(
    "Select Prediction Model",
    options=["random_forest", "gradient_boosting", "logistic_regression"],
    index=0,
    help="Choose the machine learning model for risk prediction"
)

# Input form
st.header("Enter Your Lifestyle Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=120, value=45)
    bmi = st.number_input("BMI (Body Mass Index)", min_value=10.0, max_value=50.0, value=28.5, step=0.1)
    physically_active = st.selectbox("Physically Active", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    fruit_vegetable_consumption = st.slider("Fruit & Vegetable Consumption (1-5)", min_value=1, max_value=5, value=3)
    smoking = st.selectbox("Smoking", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

with col2:
    alcohol_consumption = st.slider("Alcohol Consumption (1-5)", min_value=1, max_value=5, value=2)
    sleep_hours = st.number_input("Sleep Hours per Night", min_value=0.0, max_value=24.0, value=7.0, step=0.5)
    stress_level = st.slider("Stress Level (1-5)", min_value=1, max_value=5, value=3)
    family_history_diabetes = st.selectbox("Family History of Diabetes", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    family_history_hypertension = st.selectbox("Family History of Hypertension", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# Prepare input data
input_data = {
    "age": age,
    "bmi": bmi,
    "physically_active": physically_active,
    "fruit_vegetable_consumption": fruit_vegetable_consumption,
    "smoking": smoking,
    "alcohol_consumption": alcohol_consumption,
    "sleep_hours": sleep_hours,
    "stress_level": stress_level,
    "family_history_diabetes": family_history_diabetes,
    "family_history_hypertension": family_history_hypertension
}

# Predict button
if st.button("Predict Risk & Get Recommendations", type="primary"):
    with st.spinner("Analyzing your data..."):
        try:
            # Call the backend API for combined assessment
            response = requests.post(
                "http://localhost:8000/combined",
                json=input_data,
                params={"model_type": model_type},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # Display risk predictions
                st.header("Risk Prediction Results")
                
                risk_pred = result["risk_prediction"]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Diabetes Risk")
                    diabetes_risk = risk_pred["diabetes_risk"]
                    diabetes_category = risk_pred["diabetes_risk_category"]
                    
                    # Display risk score with color coding
                    if diabetes_risk < 0.3:
                        st.success(f"**{diabetes_risk:.3f}** ({diabetes_category})")
                    elif diabetes_risk < 0.7:
                        st.warning(f"**{diabetes_risk:.3f}** ({diabetes_category})")
                    else:
                        st.error(f"**{diabetes_risk:.3f}** ({diabetes_category})")
                    
                    st.progress(diabetes_risk)
                
                with col2:
                    st.subheader("Hypertension Risk")
                    hypertension_risk = risk_pred["hypertension_risk"]
                    hypertension_category = risk_pred["hypertension_risk_category"]
                    
                    # Display risk score with color coding
                    if hypertension_risk < 0.3:
                        st.success(f"**{hypertension_risk:.3f}** ({hypertension_category})")
                    elif hypertension_risk < 0.7:
                        st.warning(f"**{hypertension_risk:.3f}** ({hypertension_category})")
                    else:
                        st.error(f"**{hypertension_risk:.3f}** ({hypertension_category})")
                    
                    st.progress(hypertension_risk)
                
                st.caption(f"Model used: {risk_pred['model_used'].replace('_', ' ').title()}")
                
                # Display recommendations
                st.header("Personalized Recommendations")
                
                recommendations = result["recommendations"]
                
                tab1, tab2 = st.tabs(["Diabetes Prevention", "Hypertension Prevention"])
                
                with tab1:
                    st.subheader(f"Risk Level: {recommendations['diabetes']['risk_category']}")
                    st.write(f"Risk Score: {recommendations['diabetes']['risk_score']:.3f}")
                    
                    st.write("**Recommendations:**")
                    for i, rec in enumerate(recommendations['diabetes']['recommendations'], 1):
                        st.write(f"{i}. {rec}")
                
                with tab2:
                    st.subheader(f"Risk Level: {recommendations['hypertension']['risk_category']}")
                    st.write(f"Risk Score: {recommendations['hypertension']['risk_score']:.3f}")
                    
                    st.write("**Recommendations:**")
                    for i, rec in enumerate(recommendations['hypertension']['recommendations'], 1):
                        st.write(f"{i}. {rec}")
                
            else:
                st.error(f"Error from API: {response.status_code} - {response.text}")
                
        except requests.exceptions.ConnectionError:
            st.error("""
            **Connection Error**: Cannot connect to the backend API.
            
            Please make sure the backend server is running:
            1. Open a new terminal
            2. Navigate to the project directory
            3. Run: `cd backend && python main.py`
            4. Then try again
            """)
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
**Disclaimer**: This tool is for informational purposes only and does not constitute medical advice. 
Please consult with a healthcare professional for proper diagnosis and treatment.
""")