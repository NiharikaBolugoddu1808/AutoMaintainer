# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the generated dataset
data = pd.read_csv('data/sensor.csv')

# Convert labels into numbers (Normal = 0, Failure = 1)
data['machine_status'] = data['machine_status'].map({'Normal': 0, 'Failure': 1})

# Split into features (X) and target (y)
X = data[['temperature', 'pressure', 'vibration', 'speed']]
y = data['machine_status']

# Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save trained model
joblib.dump(model, 'model/maintenance_model.pkl')
print("✅ Model trained and saved in model/maintenance_model.pkl")
import joblib

# 'model' is your trained model
joblib.dump(model, 'model/maintenance_model.pkl')
print("✅ Model saved successfully!")
