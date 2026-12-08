import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

keys = [
    ("OPENROUTER_API_KEY", "LLM Reasoning & Agent Suggestions"),
    ("GROQ_API_KEY", "LLM Reasoning (Fast Groq)"),
    ("GEMINI_API_KEY", "LLM Reasoning (Google Gemini)"),
    ("OPENWEATHER_API_KEY", "Real-Time Weather (Rain, Temp, Wind)"),
    ("GOOGLE_MAPS_API_KEY", "Traffic Congestion & Interactive Map"),
    ("TOMTOM_API_KEY", "Live Traffic Speeds & Congestion Ratio"),
    ("AIRVISUAL_API_KEY", "Live Mumbai Air Quality Index (AQI)"),
    ("WORLD_TIDES_API_KEY", "Arabian Sea Tidal Surges & Coastal Flooding"),
    ("PREDICT_HQ_API_KEY", "Public Events & Concerts"),
    ("X_BEARER_TOKEN", "Civic Social Signals"),
    ("SUPABASE_URL", "Cloud Incident Logging & DB"),
]

print("=" * 70)
print(f"{'API KEY NAME':<24} | {'STATUS':<14} | {'PURPOSE'}")
print("=" * 70)

for key_name, purpose in keys:
    val = os.getenv(key_name, "").strip()
    if not val:
        status = "EMPTY"
    elif "your_" in val.lower():
        status = "PLACEHOLDER"
    else:
        status = "CONFIGURED"
    print(f"{key_name:<24} | {status:<14} | {purpose}")

print("=" * 70)
