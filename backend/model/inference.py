import os
import re
import joblib
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# Paths
CURR_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(CURR_DIR, "crowd_model.pkl")
ENCODER_PATH = os.path.join(CURR_DIR, "encoders.joblib")

# Global variables for caching
_model = None
_encoders = None

def load_resources():
    global _model, _encoders
    if _model is None and os.path.exists(MODEL_PATH):
        _model = joblib.load(MODEL_PATH)
    if _encoders is None and os.path.exists(ENCODER_PATH):
        _encoders = joblib.load(ENCODER_PATH)
    return _model, _encoders


def _confidence_from_ml(score: float, tree_std: float, loc: str, loc_type: str) -> float:
    """
    Spread confidence across locations: label-margin clarity, forest disagreement,
    stable per-location jitter, and venue-type priors (transit vs leisure).
    """
    d_boundary = min(abs(score - 30), abs(score - 55), abs(score - 80))
    margin_clarity = min(1.0, d_boundary / 24.0)
    spread_norm = min(1.0, max(0.0, tree_std) / 18.0)
    agreement = 1.0 - spread_norm
    h = hash(loc) & 0xFFFFFFFF
    jitter = ((h % 2003) / 2003.0) * 0.16 - 0.08
    type_mod = {
        "railway": 0.05,
        "metro": 0.04,
        "transit_hub": 0.06,
        "bus_stop": 0.02,
        "beach": -0.07,
        "tourism": -0.06,
        "religious": 0.02,
        "office_zone": 0.03,
        "mall": 0.0,
        "market": 0.01,
        "auto_zone": -0.04,
        "airport": 0.04,
        "stadium": 0.02,
        "hospital": -0.02,
    }.get(loc_type, 0.0)
    conf = 0.45 + 0.32 * margin_clarity + 0.20 * agreement + jitter + type_mod
    if 38 <= score <= 62:
        conf -= 0.07
    return round(max(0.41, min(0.96, conf)), 2)


# Every string below must exist in the training CSV, or the encoder cannot read it.
# ponytail: religious/stadium/hospital have no training class, nearest one used. Retrain to fix properly.
AREA_TYPE = {
    "railway": "transit", "metro": "transit", "transit_hub": "transit", "bus_stop": "transit",
    "auto_zone": "transit", "airport": "transit", "mall": "retail", "market": "market",
    "office_zone": "office", "beach": "beach", "tourism": "tourism", "religious": "tourism",
    "stadium": "tourism", "hospital": "office",
}
DEFAULT_CATEGORY = {
    "transit": "Transit Hub + Residential", "retail": "Retail + Residential",
    "market": "Market/Wholesale", "office": "Commercial/Business District",
    "beach": "Residential + Beach + Entertainment", "tourism": "Tourism + Commercial + Market",
}
# (name, zone, category, area_type) for the areas the model was trained on
TRAINED_AREAS = [
    ("nariman point", "South Mumbai", "Commercial/Business District", "office"),
    ("bkc", "Central Mumbai", "Commercial/Financial Hub", "office"),
    ("lower parel", "Central Mumbai", "Commercial/Mixed-Use", "office"),
    ("andheri", "Western Suburbs", "Commercial + Residential + Transit Hub", "transit"),
    ("dadar", "Central Mumbai", "Transit Hub + Residential + Market", "transit"),
    ("csmt", "South Mumbai", "Transit Hub + Heritage", "transit"),
    ("powai", "Eastern Suburbs", "Commercial/IT Hub + Residential", "office"),
    ("churchgate", "South Mumbai", "Transit Hub + Commercial", "transit"),
    ("crawford market", "South Mumbai", "Market/Wholesale", "market"),
    ("juhu", "Western Suburbs", "Residential + Beach + Entertainment", "beach"),
    ("marine drive", "South Mumbai", "Tourism + Promenade + Residential", "beach"),
    ("kurla", "Central Mumbai", "Transit Hub + Residential", "transit"),
    ("borivali", "Western Suburbs", "Residential + Transit", "transit"),
    ("linking road", "Western Suburbs", "Retail + Residential", "retail"),
]
# In the training data the weather label depends only on the month
MONTH_WEATHER = {
    1: "Clear/Cool", 2: "Clear/Warm", 3: "Hot", 4: "Hot/Humid", 5: "Hot/Humid", 6: "Monsoon",
    7: "Heavy Monsoon", 8: "Monsoon", 9: "Monsoon/Clearing", 10: "Post-Monsoon/Pleasant",
    11: "Pleasant/Cool", 12: "Cool/Clear",
}


def location_profile(name: str, loc_type: str, lat: float, lon: float):
    """Returns (zone, category, area_type) using only words seen in training."""
    area_type = AREA_TYPE.get(loc_type, "transit")
    for key, zone, category, trained_type in TRAINED_AREAS:
        if trained_type == area_type and re.search(rf"\b{key}\b", name.lower()):
            return zone, category, area_type
    if lat < 19.0:
        zone = "South Mumbai"
    elif lat < 19.08:
        zone = "Central Mumbai"
    elif lon < 72.88:
        zone = "Western Suburbs"
    else:
        zone = "Eastern Suburbs"
    return zone, DEFAULT_CATEGORY[area_type], area_type


def predict_crowd(state: dict, location_metadata: dict = None):
    """
    Predicts crowd score using the trained Random Forest model.
    Maps AgentState to model features with proper location-specific context.
    Returns: (label, score, feature_values_array, confidence)
    """
    model, encoders = load_resources()
    if model is None or encoders is None:
        print("Model or Encoders not loaded. Using fallback.")
        return None, 0.0, None, None

    # Features expected by the model
    features = [
        'day_of_week', 'hour', 'is_weekend', 'is_workday', 'zone', 
        'category', 'area_type', 'weather_condition', 'is_monsoon_season', 
        'is_public_holiday', 'temp', 'humidity', 'windspeed', 'precipprob', 
        'holiday_type', 'line_density'
    ]

    # Extract from state
    loc = state.get("location", "Dadar Station")
    try:
        hour = int(state.get("hour", 12))  # 0 is midnight, so no "or 12"
    except (ValueError, TypeError):
        hour = 12
        
    # day_type in AgentState is 0: Weekday, 1: Weekend
    dt_val = state.get("day_type", 0)
    is_weekend = 1 if isinstance(dt_val, str) and "weekend" in dt_val.lower() else (1 if str(dt_val) == "1" else 0)
    is_workday = 1 if is_weekend == 0 else 0
    
    meta = location_metadata or {}
    loc_type = meta.get("type", "railway")
    zone, category, area_type = location_profile(
        loc, loc_type, meta.get("lat", 19.0760), meta.get("lon", 72.8777)
    )
    line_density = {
        "railway": 85, "metro": 70, "transit_hub": 90, "bus_stop": 60,
        "auto_zone": 45, "mall": 55, "office_zone": 65, "market": 75,
        "beach": 40, "religious": 50, "tourism": 35, "airport": 80,
        "stadium": 70, "hospital": 60
    }.get(loc_type, 50)

    # Determine current month for monsoon season (June-September)
    from datetime import datetime
    current_month = datetime.now().month
    is_monsoon = 1 if current_month in [6, 7, 8, 9] else 0
    
    # Day of week mapping
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    current_day = datetime.now().weekday()
    day_of_week = day_names[current_day]
    
    # ponytail: no holiday calendar yet; a weekend is not a public holiday
    holiday_type = "None"
    
    # Raw data for prediction
    raw_data = {
        'day_of_week': day_of_week,
        'hour': hour,
        'is_weekend': is_weekend,
        'is_workday': is_workday,
        'zone': zone,
        'category': category,
        'area_type': area_type,
        'weather_condition': MONTH_WEATHER[current_month],
        'is_monsoon_season': is_monsoon,
        'is_public_holiday': 1 if holiday_type != "None" else 0,
        'temp': 28.0,
        'humidity': 60.0,
        'windspeed': 10.0,
        'precipprob': 0.0,
        'holiday_type': holiday_type,
        'line_density': line_density
    }

    # Update with actual signals if available in state - WEATHER
    if state.get("weather"):
        w = state["weather"]
        if isinstance(w, dict):
            raw_data['temp'] = w.get('temp', 28.0)
            raw_data['humidity'] = w.get('humidity', 60.0)
            raw_data['windspeed'] = w.get('wind', 10.0) or w.get('windspeed', 10.0)
            raw_data['precipprob'] = w.get('rain', 0.0)

    # Convert to DataFrame
    df = pd.DataFrame([raw_data])

    # Encode categorical features
    for col, le in encoders.items():
        if col in df.columns:
            val = str(df[col].iloc[0])
            if val in le.classes_:
                df[col] = le.transform([val])
            else:
                print(f"[inference] WARNING: unknown {col} value {val!r}")
                df[col] = le.transform([le.classes_[0]])

    # Reorder columns to match model training
    try:
        # Extract the exact feature values that go into the model
        feature_values = df[features].iloc[0].tolist()
        
        Xf = df[features].values
        base_score = float(model.predict(Xf)[0])
        score = base_score

        ests = getattr(model, "estimators_", None)
        if ests is not None and len(ests) > 0:
            tree_preds = np.array([float(est.predict(Xf)[0]) for est in ests])
            tree_std = float(np.std(tree_preds))
        else:
            tree_std = 10.0

        # --- AI SIGNAL AUGMENTATION ---
        # 1. Macro-Traffic Bias (Google Maps)
        if state.get("traffic"):
            ratio = float(state["traffic"].get("congestion_ratio", 1.0))
            score += (ratio - 1.0) * 15.0  

        # 2. Micro-Traffic Bias & Incidents (TomTom)
        if state.get("tomtom"):
            tt = state["tomtom"]
            if "incidents" in tt:
                incs = tt["incidents"].get("count", 0)
                score += (incs * 5.0)  # +5 density per active accident
            if "flow" in tt:
                flow_ratio = float(tt["flow"].get("congestion_ratio", 1.0))
                score += (flow_ratio - 1.0) * 10.0

        # Bound the score
        score = max(0.0, min(100.0, score))

        # Map augmented score to label
        if score < 30: label = "Low"
        elif score < 55: label = "Moderate"
        elif score < 80: label = "High"
        else: label = "Very High"

        confidence = _confidence_from_ml(score, tree_std, loc, loc_type)

        return label, score, feature_values, confidence
    except Exception as e:
        print(f"Prediction error: {e}")
        return None, 0.0, None, None
