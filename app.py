import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>
.main {
    background-color: #F8F9FA;
}

.stButton>button{
    background-color:#FF4B4B;
    color:white;
    border-radius:10px;
    height:3em;
    width:100%;
    font-size:18px;
}

.stButton>button:hover{
    background-color:#E63946;
    color:white;
}

h1,h2,h3{
    color:#C1121F;
}

.metric-card{
    padding:15px;
    border-radius:10px;
    background:#ffffff;
    box-shadow:2px 2px 10px lightgrey;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("model/heart_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("❤️ Navigation")

page = st.sidebar.radio(
    "Go To",
    ["Home", "Prediction", "About"]
)

# =============================
# HOME PAGE
# =============================
if page == "Home":

    st.title("❤️ Heart Disease Prediction System")

    st.image(
        "https://images.unsplash.com/photo-1576091160550-2173dba999ef?w=900",
        use_container_width=True
    )

    st.write("""
    ## Welcome!

    This project predicts whether a patient is likely to have heart disease using
    **Logistic Regression**.

    ### Technologies Used

    - Python
    - Pandas
    - Scikit-learn
    - Logistic Regression
    - Streamlit

    ### Features

    ✔ Disease Prediction

    ✔ Probability Score

    ✔ Interactive GUI

    ✔ Fast Prediction
    """)

# =============================
# PREDICTION PAGE
# =============================
elif page == "Prediction":

    st.title("🩺 Patient Information")

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input("Age", 20, 100)

        sex = st.selectbox(
            "Sex",
            [0,1],
            format_func=lambda x:"Female" if x==0 else "Male"
        )

        cp = st.selectbox(
            "Chest Pain Type",
            [0,1,2,3]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure",
            80,
            220
        )

        chol = st.number_input(
            "Cholesterol",
            100,
            600
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar",
            [0,1]
        )

        restecg = st.selectbox(
            "Rest ECG",
            [0,1,2]
        )

    with col2:

        thalach = st.number_input(
            "Maximum Heart Rate",
            60,
            250
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0,1]
        )

        oldpeak = st.number_input(
            "Old Peak",
            0.0,
            10.0
        )

        slope = st.selectbox(
            "Slope",
            [0,1,2]
        )

        ca = st.selectbox(
            "Major Vessels",
            [0,1,2,3,4]
        )

        thal = st.selectbox(
            "Thal",
            [0,1,2,3]
        )

    if st.button("Predict Heart Disease"):

        data = np.array([[
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]])

        scaled = scaler.transform(data)

        prediction = model.predict(scaled)

        probability = model.predict_proba(scaled)

        if prediction[0] == 1:

            st.error("⚠️ Heart Disease Detected")

        else:

            st.success("✅ No Heart Disease")

        st.subheader("Prediction Probability")

        st.write(
            "Heart Disease Probability:",
            round(probability[0][1]*100,2),
            "%"
        )

        st.progress(
            int(probability[0][1]*100)
        )

# =============================
# ABOUT PAGE
# =============================
else:

    st.title("📖 About Project")

    st.write("""
    ## Heart Disease Prediction

    This project uses a Logistic Regression Machine Learning model
    to predict whether a patient is likely to have heart disease.

    ### Dataset

    Heart Disease UCI Dataset

    ### Algorithm

    Logistic Regression

    ### Developed Using

    - Python
    - Pandas
    - Scikit-learn
    - Streamlit

    ### Model Accuracy

    Around 85–90% (depends on dataset and preprocessing).
    """)

    st.success("Project Successfully Developed")