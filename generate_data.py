# generate_data.py
import pandas as pd
import numpy as np

# Set random seed for consistency
np.random.seed(42)

# Generate synthetic data (1000 samples)
rows = 1000
data = pd.DataFrame({
    'temperature': np.random.normal(70, 10, rows),
    'pressure': np.random.normal(30, 5, rows),
    'vibration': np.random.normal(5, 2, rows),
    'speed': np.random.normal(1500, 200, rows)
})

# Add target column (failure or normal)
data['machine_status'] = np.where(
    (data['temperature'] > 85) | (data['vibration'] > 8) | (data['pressure'] > 40),
    'Failure',
    'Normal'
)

# Save to CSV inside data/ folder
data.to_csv('data/sensor.csv', index=False)
print("✅ Synthetic dataset created and saved to data/sensor.csv")
