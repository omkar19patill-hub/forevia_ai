import os
import requests
from datetime import timedelta
from clock import now_ist
from dotenv import load_dotenv

load_dotenv()

PREDICT_HQ_API_KEY = os.getenv("PREDICT_HQ_API_KEY")

def get_events(lat: float = 19.0760, lon: float = 72.8777, radius_km: float = 10.0):
    """
    Fetches public events and festivals in Mumbai using PredictHQ API.
    Returns [] when there is no key, no event or an error: never made-up events.
    """
    if not PREDICT_HQ_API_KEY or PREDICT_HQ_API_KEY == "your_predicthq_key_here":
        return []

    # Define Mumbai bounding box or lat/lon
    url = "https://api.predicthq.com/v1/events/"
    headers = {
        "Authorization": f"Bearer {PREDICT_HQ_API_KEY}",
        "Accept": "application/json"
    }
    params = {
        "location_around.origin": f"{lat},{lon}",
        "location_around.scale": f"{int(radius_km)}km",
        "category": "festivals,concerts,public-holidays,sports",
        "active.gte": now_ist().strftime("%Y-%m-%d"),
        "active.lte": (now_ist() + timedelta(days=1)).strftime("%Y-%m-%d")
    }

    try:
        response = requests.get(url, headers=headers, params=params, timeout=7)
        response.raise_for_status()
        data = response.json()
        
        events = []
        for e in data.get("results", []):
            events.append({
                "name": e.get("title"),
                "category": e.get("category"),
                "impact": e.get("phq_attendance", "unknown")
            })
        
        return events
    except Exception as e:
        print(f"Event API Error: {type(e).__name__}")
        return []

if __name__ == "__main__":
    print(get_events())
