import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

# Paths
CURR_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(os.path.dirname(CURR_DIR), "datasets")
MODEL_DIR = CURR_DIR

def load_csv(path, encoding='utf-8'):
    try:
        return pd.read_csv(path, encoding=encoding, low_memory=False)
    except:
        return pd.read_csv(path, encoding='latin1', low_memory=False)

print("--- Loading Datasets ---")
# 1. Core Dataset
df_master = load_csv(os.path.join(BASE_DIR, "mumbai_master_dataset_v3.csv"))

print("--- Preprocessing ---")
# Feature Selection
# Removed temp, humidity, windspeed, precipprob, holiday_type, line_density:
# the weather (2016-2020) and holiday (2018-2021) files never overlap the 2025 crowd
# data, and zone names never match train line names, so those columns were all
# empty or one constant value and taught the model nothing.
features = [
    'day_of_week', 'hour', 'is_weekend', 'is_workday', 'zone',
    'category', 'area_type', 'weather_condition', 'is_monsoon_season',
    'is_public_holiday'
]
target = 'crowd_score_0_to_100'

X = df_master[features].copy()
y = df_master[target]

print("--- Saving Encoders ---")
encoders = {}
categorical_cols = X.select_dtypes(include=['object']).columns
for col in categorical_cols:
    le = LabelEncoder()
    # Refit because we need separate encoders for each column if we want to save them
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

encoder_path = os.path.join(MODEL_DIR, "encoders.joblib")
joblib.dump(encoders, encoder_path)
print(f"Encoders saved to {encoder_path}")

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("--- Training Random Forest (Reduced Complexity for Pilot) ---")
model = RandomForestRegressor(n_estimators=10, random_state=42) # Reduced for quick integration
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: {mae:.2f}")
print(f"R2 Score: {r2:.2f}")

# Save Model
model_path = os.path.join(MODEL_DIR, "crowd_model.pkl")
joblib.dump(model, model_path)
print(f"Model saved to {model_path}")
print("--- Training Pipeline Complete ---")
