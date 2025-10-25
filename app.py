import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
import os

# Load the trained model
model = joblib.load('model/maintenance_model.pkl')

# File to store history
HISTORY_FILE = 'data/prediction_history.csv'

# Load history if file exists
if os.path.exists(HISTORY_FILE):
    history = pd.read_csv(HISTORY_FILE)
else:
    history = pd.DataFrame(columns=['Timestamp', 'Temperature', 'Pressure', 'Vibration', 'Speed', 'Prediction'])

# Streamlit app title
st.title("🧠 AutoMaintainer — Predictive Maintenance System")

# Input fields for sensor readings
temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=200.0, value=70.0)
pressure = st.number_input("Pressure (bar)", min_value=0.0, max_value=500.0, value=30.0)
vibration = st.number_input("Vibration (mm/s)", min_value=0.0, max_value=50.0, value=5.0)
speed = st.number_input("Speed (RPM)", min_value=0.0, max_value=10000.0, value=1500.0)

# Predict button
if st.button("Predict Maintenance"):
    # Prepare input for the model
    input_data = pd.DataFrame([[temperature, pressure, vibration, speed]],
                              columns=['Temperature', 'Pressure', 'Vibration', 'Speed'])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    
    # Display result with color-coded alert
    if prediction == 1:
        st.error("⚠️ Maintenance Required!")
        prediction_text = "Maintenance Required"
    else:
        st.success("✅ Machine is Operating Normally.")
        prediction_text = "Operating Normally"
    
    # Add new prediction to history
    new_record = pd.DataFrame([[datetime.now(), temperature, pressure, vibration, speed, prediction_text]],
                              columns=['Timestamp', 'Temperature', 'Pressure', 'Vibration', 'Speed', 'Prediction'])
    history = pd.concat([history, new_record], ignore_index=True)
    
    # Save updated history to CSV
    history.to_csv(HISTORY_FILE, index=False)

# Display prediction history
if not history.empty:
    st.subheader("📊 Prediction History")
    st.dataframe(history)

    # Show charts for sensor trends
    st.subheader("📈 Sensor Trends")
    st.line_chart(history[['Temperature', 'Pressure', 'Vibration', 'Speed']])
