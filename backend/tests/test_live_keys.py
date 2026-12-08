import os
from pathlib import Path
import requests
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

results = {}

# 1. OpenRouter
openrouter_key = os.getenv("OPENROUTER_API_KEY")
if openrouter_key and not "your_" in openrouter_key:
    try:
        r = requests.get(
            "https://openrouter.ai/api/v1/auth/key",
            headers={"Authorization": f"Bearer {openrouter_key}"},
            timeout=8
        )
        if r.status_code == 200:
            data = r.json().get("data", {})
            results["OPENROUTER_API_KEY"] = (True, f"SUCCESS (Active key: limit={data.get('limit')}, usage={data.get('usage')})")
        else:
            results["OPENROUTER_API_KEY"] = (False, f"FAILED (HTTP {r.status_code}: {r.text[:100]})")
    except Exception as e:
        results["OPENROUTER_API_KEY"] = (False, f"ERROR: {str(e)[:100]}")
else:
    results["OPENROUTER_API_KEY"] = (None, "NOT CONFIGURED")

# 2. OpenWeather
weather_key = os.getenv("OPENWEATHER_API_KEY")
if weather_key and not "your_" in weather_key:
    try:
        r = requests.get(
            f"https://api.openweathermap.org/data/2.5/weather?lat=19.0760&lon=72.8777&appid={weather_key}&units=metric",
            timeout=8
        )
        if r.status_code == 200:
            wdata = r.json()
            temp = wdata.get("main", {}).get("temp")
            desc = wdata.get("weather", [{}])[0].get("description")
            results["OPENWEATHER_API_KEY"] = (True, f"SUCCESS (Live Mumbai: {temp} C, {desc})")
        else:
            results["OPENWEATHER_API_KEY"] = (False, f"FAILED (HTTP {r.status_code}: {r.text[:100]})")
    except Exception as e:
        results["OPENWEATHER_API_KEY"] = (False, f"ERROR: {str(e)[:100]}")
else:
    results["OPENWEATHER_API_KEY"] = (None, "NOT CONFIGURED")

# 3. TomTom
tomtom_key = os.getenv("TOMTOM_API_KEY")
if tomtom_key and not "your_" in tomtom_key:
    try:
        r = requests.get(
            f"https://api.tomtom.com/traffic/services/4/flowSegmentData/relative0/10/json?point=19.0760,72.8777&key={tomtom_key}",
            timeout=8
        )
        if r.status_code == 200:
            tdata = r.json().get("flowSegmentData", {})
            spd = tdata.get("currentSpeed")
            ff_spd = tdata.get("freeFlowSpeed")
            results["TOMTOM_API_KEY"] = (True, f"SUCCESS (Live Mumbai Flow: {spd} km/h, freeFlow: {ff_spd} km/h)")
        else:
            results["TOMTOM_API_KEY"] = (False, f"FAILED (HTTP {r.status_code}: {r.text[:100]})")
    except Exception as e:
        results["TOMTOM_API_KEY"] = (False, f"ERROR: {str(e)[:100]}")
else:
    results["TOMTOM_API_KEY"] = (None, "NOT CONFIGURED")

# 4. Google Maps (Routes API & Maps JS)
gmaps_key = os.getenv("GOOGLE_MAPS_API_KEY")
if gmaps_key and not "your_" in gmaps_key:
    try:
        url = "https://routes.googleapis.com/directions/v2:computeRoutes"
        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": gmaps_key,
            "X-Goog-FieldMask": "routes.duration,routes.staticDuration"
        }
        body = {
            "origin": {"address": "Dadar Station Mumbai"},
            "destination": {"address": "Andheri Station Mumbai"},
            "travelMode": "DRIVE",
            "routingPreference": "TRAFFIC_AWARE"
        }
        r = requests.post(url, json=body, headers=headers, timeout=8)
        if r.status_code == 200:
            results["GOOGLE_MAPS_API_KEY"] = (True, "SUCCESS (Active Maps JS & Routes API live)")
        else:
            results["GOOGLE_MAPS_API_KEY"] = (False, f"FAILED (HTTP {r.status_code}: {r.text[:80]})")
    except Exception as e:
        results["GOOGLE_MAPS_API_KEY"] = (False, f"ERROR: {str(e)[:100]}")
else:
    results["GOOGLE_MAPS_API_KEY"] = (None, "NOT CONFIGURED")

# 5. PredictHQ
phq_key = os.getenv("PREDICT_HQ_API_KEY")
if phq_key and not "your_" in phq_key:
    try:
        r = requests.get(
            "https://api.predicthq.com/v1/events/?location_around.origin=19.0760,72.8777&location_around.scale=10km",
            headers={"Authorization": f"Bearer {phq_key}", "Accept": "application/json"},
            timeout=8
        )
        if r.status_code == 200:
            pdata = r.json()
            count = len(pdata.get("results", []))
            results["PREDICT_HQ_API_KEY"] = (True, f"SUCCESS (Found {count} live Mumbai events)")
        else:
            results["PREDICT_HQ_API_KEY"] = (False, f"FAILED (HTTP {r.status_code}: {r.text[:100]})")
    except Exception as e:
        results["PREDICT_HQ_API_KEY"] = (False, f"ERROR: {str(e)[:100]}")
else:
    results["PREDICT_HQ_API_KEY"] = (None, "NOT CONFIGURED")

print("\n" + "="*80)
print(f"{'API KEY NAME':<22} | {'STATUS':<12} | {'LIVE DETAILS'}")
print("="*80)
for k, (ok, msg) in results.items():
    status_str = "[WORKING]" if ok is True else ("[FAILED]" if ok is False else "[PENDING]")
    print(f"{k:<22} | {status_str:<12} | {msg}")
print("="*80 + "\n")
