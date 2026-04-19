import streamlit as st
import requests

st.set_page_config(page_title="Titanic Survival Predictor")

st.title("🚢 Titanic Survival Prediction")

st.write("Enter passenger details:")

# Input fields
Pclass = st.selectbox("Passenger Class", [1, 2, 3])
Sex = st.selectbox("Sex", ["male", "female"])
Age = st.slider("Age", 0, 100, 25)
SibSp = st.number_input("Siblings/Spouses aboard", min_value=0, max_value=10, value=0)
Parch = st.number_input("Parents/Children aboard", min_value=0, max_value=10, value=0)
Fare = st.number_input("Fare", min_value=0, max_value=1000, value=10, step=1)
Embarked = st.selectbox("Embarked", ["C", "Q", "S"])

# Convert inputs
Sex_val = 0 if Sex == "male" else 1
Embarked_Q = 1 if Embarked == "Q" else 0
Embarked_S = 1 if Embarked == "S" else 0

# Predict button
if st.button("Predict"):
    url = "http://127.0.0.1:8000/predict"

    payload = {
        "Pclass": Pclass,
        "Sex": Sex_val,
        "Age": Age,
        "SibSp": SibSp,
        "Parch": Parch,
        "Fare": Fare,
        "Embarked_Q": Embarked_Q,
        "Embarked_S": Embarked_S
    }

    
    try:
        response = requests.post(url, json=payload)
        result = response.json()

        if result["prediction"] == "Survived":
            st.success("🟢 Passenger Survived")
        else:
            st.error("🔴 Passenger Did Not Survive")

        if "prediction" in result:
            st.success(f"Prediction: {result['prediction']}")
            
            if "confidence" in result:
                st.info(f"Confidence: {result['confidence']:.2f}")
        else:
            st.error(result)

    except Exception as e:
        st.error(f"Error: {e}")