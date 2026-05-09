import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ==============================
# FILE PATHS
# ==============================
BASE_PATH = r"C:\Users\sownd\OneDrive\Desktop\Network_jamming_ubdate\Network Jamming"
MODEL_PATH = os.path.join(BASE_PATH, "model", "xgboost_network_security.pkl")
ENCODER_PATH = os.path.join(BASE_PATH, "model", "label_encoders.pkl")
PLOT_FOLDER = os.path.join(BASE_PATH, "plots")

# ==============================
# LOAD MODEL & ENCODERS
# ==============================
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    return model

@st.cache_resource
def load_encoders():
    encoders = joblib.load(ENCODER_PATH)
    return encoders

model = load_model()
label_encoders = load_encoders()

# ==============================
# STREAMLIT APP
# ==============================
st.title("Network Security Status Prediction")
st.write("Predict the Security Status of the network using XGBoost model")

# Load feature names from training data
feature_names = [col for col in model.get_booster().feature_names]

# Input form for features
st.subheader("Enter Feature Values")
input_data = {}
for feature in feature_names:
    # Check if feature is categorical (encoded in label_encoders)
    if feature in label_encoders:
        # Create dropdown with all known labels
        le = label_encoders[feature]
        options = list(le.classes_)
        input_data[feature] = st.selectbox(f"{feature}:", options)
    else:
        # Numeric input
        input_data[feature] = st.number_input(f"{feature}:", value=0.0, format="%.4f")

# Predict button
if st.button("Predict Security Status"):
    try:
        # Convert input to DataFrame
        input_df = pd.DataFrame([input_data])

        # Apply label encoders for categorical columns
        for col, le in label_encoders.items():
            if col in input_df.columns:
                input_df[col] = le.transform(input_df[col])

        # Ensure correct column order
        input_df = input_df[feature_names]

        # Convert all columns to float (for numeric compatibility)
        input_df = input_df.astype(float)

        # Predict
        prediction = model.predict(input_df)[0]

        # Decode target if encoded
        if "Security_Status" in label_encoders:
            prediction_label = label_encoders["Security_Status"].inverse_transform([prediction])[0]
        else:
            prediction_label = prediction

        st.success(f"Predicted Security Status: {prediction_label}")

    except Exception as e:
        st.error(f"Error in prediction: {e}")

# # ==============================
# # Display plots
# # ==============================
# st.subheader("Feature Importance")
# feature_plot_path = os.path.join(PLOT_FOLDER, "feature_importance.png")
# if os.path.exists(feature_plot_path):
#     st.image(feature_plot_path, caption="Feature Importance", use_column_width=True)

# st.subheader("Confusion Matrix")
# cm_plot_path = os.path.join(PLOT_FOLDER, "confusion_matrix.png")
# if os.path.exists(cm_plot_path):
#     st.image(cm_plot_path, caption="Confusion Matrix", use_column_width=True)

# st.subheader("Training vs Validation Loss")
# loss_plot_path = os.path.join(PLOT_FOLDER, "loss_curve.png")
# if os.path.exists(loss_plot_path):
#     st.image(loss_plot_path, caption="Loss Curve", use_column_width=True)
