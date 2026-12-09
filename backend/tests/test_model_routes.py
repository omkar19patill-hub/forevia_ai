"""
Checks that every crowd-score URL uses the trained model, not the hand-written fallback.

Run from backend/:  .venv/bin/python tests/test_model_routes.py

How it proves it:
- The fallback function is replaced with one that raises, so any URL that falls back errors.
- predict_crowd is wrapped to record what it returned; each URL's score must equal it exactly.
- Live APIs are stubbed (rain = 0) so the rain boost adds nothing and the test runs offline.
- The clock is faked to a Wednesday and then a Saturday: the model must get the right weekend flag.
"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.routes as routes
import model.inference as inference
import tools.weather_tool, tools.traffic_tool, tools.tide_tool
import tools.event_tool, tools.aqi_tool, tools.x_tool
import database.models

# --- offline stubs for live APIs (rain 0 => no rain boost) ---
tools.weather_tool.get_weather = lambda *a, **k: {"condition": "Clear", "rain": 0, "temp": 28.0, "humidity": 70.0, "windspeed": 10.0, "source": "stub"}
tools.traffic_tool.get_traffic = lambda *a, **k: {"congestion_ratio": 1.0, "traffic_level": 1, "source": "stub"}
tools.tide_tool.get_tides = lambda *a, **k: {"tide_level": "Low", "height": 1.0, "source": "stub"}
tools.tide_tool.get_tide_height = lambda *a, **k: 1.0
tools.event_tool.get_events = lambda *a, **k: []
tools.aqi_tool.get_aqi = lambda *a, **k: {"aqi": 85, "source": "stub"}
tools.x_tool.get_x_signals = lambda *a, **k: {"sentiment": "Neutral", "status": "stub"}
database.models.get_recent_reports = lambda *a, **k: []


def no_fallback(*a, **k):
    raise AssertionError(f"fallback used for {a}")


routes.get_mock_crowd_score = no_fallback

# --- record every model call made by the routes ---
calls = {}
real_predict = inference.predict_crowd


def spy(state, meta=None):
    result = real_predict(state, meta)
    assert result[0] is not None, f"model failed for {state}"
    calls[state["location"]] = (state, result)
    return result


routes.predict_crowd = spy


def fake_clock(when):
    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return when
    routes.datetime = FakeDatetime
    inference.datetime = FakeDatetime


def score_of(location):
    return int(round(calls[location][1][1]))


def check_all_urls(when):
    calls.clear()
    fake_clock(when)
    is_weekend = 1 if when.weekday() >= 5 else 0
    client = TestClient(app)

    r = client.get("/predict-detailed", params={"location": "Dadar Station", "hour": 9}).json()
    _, (label, score, features, _) = calls["Dadar Station"]
    assert r["prediction"]["model_used"] == "Random Forest (ML)"
    assert r["prediction"]["crowd_score"] == int(round(score))
    assert r["prediction"]["crowd_label"] == label
    assert r["ml_model_features"]["features_array"] == features
    assert "class_probabilities" not in r["prediction"]

    r = client.get("/debug-signals", params={"location": "Dadar Station", "hour": 9}).json()
    assert r["ml_model_features"]["feature_array"] == calls["Dadar Station"][1][2]

    r = client.get("/compare", params={"hour": 9}).json()
    for row in r["ranked_locations"]:
        assert row["crowd_score"] == score_of(row["location"]), row

    r = client.get("/pulse").json()
    for row in r["top_crowded"] + r["most_clear"]:
        assert row["score"] == score_of(row["location"]), row

    r = client.get("/safety-score", params={"location": "Andheri Station"}).json()
    assert r["crowd_score"] == score_of("Andheri Station")

    r = client.get("/cascade", params={"origin": "Dadar Station", "hour": 18}).json()
    assert r["origin_score"] == score_of("Dadar Station")

    r = client.get("/cascade-all", params={"hour": 18}).json()
    for c in r["cascades"]:
        assert c["origin_score"] == score_of(c["origin"]), c

    # Every model call got the right day, weekend flag and no holiday
    day_code = int(inference.load_resources()[1]["day_of_week"].transform([when.strftime("%A")])[0])
    for state, (_, _, f, _) in calls.values():
        assert state["day_type"] == is_weekend
        assert f[0] == day_code and f[2] == is_weekend and f[3] == 1 - is_weekend
        assert f[9] == 0, "weekend must not be sent as a public holiday"
    print(f"OK {when:%A}: {len(calls)} locations scored by the model, weekend={is_weekend}")


app = FastAPI()
app.include_router(routes.router)

if __name__ == "__main__":
    assert routes.crowd_model is not None, "crowd_model.pkl not loaded"
    check_all_urls(datetime(2026, 12, 9, 9))   # Wednesday
    check_all_urls(datetime(2026, 12, 12, 9))  # Saturday
