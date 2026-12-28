# Heart Disease Prediction

A Streamlit application that uses a Logistic Regression machine-learning model to estimate the likelihood of heart disease from patient input features.

## Project structure

```text
Heart_Disease_Prediction/
├── app.py
├── heart.csv
├── requirements.txt
├── model/
│   ├── heart_model.pkl
│   └── scaler.pkl
└── notebooks/
    ├── Heart_Disease_Prediction.ipynb
    └── Heart_Disease_Prediction_Additional.ipynb
```

## Run locally

1. Create and activate a Python virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the app from the project root:

   ```bash
   streamlit run app.py
   ```

The app expects the model files at `model/heart_model.pkl` and `model/scaler.pkl`.

## Deployment

Push the **contents of this extracted project folder** to a GitHub repository, then deploy `app.py` with Streamlit Community Cloud.

## Note

The model and scaler are serialized with Joblib. Use a compatible scikit-learn version with the environment used to train them. This project is for educational purposes and is not a medical diagnostic tool.
