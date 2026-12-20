"""
Checks that every crowd-score URL uses the trained model, not the hand-written fallback.

Run from backend/:  .venv/bin/python tests/test_model_routes.py

How it proves it:
- The fallback function is replaced with one that raises, so any URL that falls back errors.
- predict_crowd is wrapped to record what it returned; each URL's score must equal it exactly.
- Live APIs are stubbed (rain = 0) so the rain boost adds nothing and the test runs offline.
- The clock is faked to a Wednesday and then a Saturday: the model must get the right weekend flag.
- The process clock is faked as UTC: now_ist() must still give the Mumbai hour and weekday.
"""
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.testclient import TestClient

import clock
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


def day_code(name):
    return int(inference.load_resources()[1]["day_of_week"].transform([name])[0])


def spy(state, meta=None, day_name=None):
    result = real_predict(state, meta, day_name)
    assert result[0] is not None, f"model failed for {state}"
    if day_name:  # heatmap / best-time: the asked day and its weekend flag reach the model
        f = result[2]
        assert f[0] == day_code(day_name), (day_name, f)
        assert f[2] == (1 if day_name in ("Saturday", "Sunday") else 0), (day_name, f)
    else:
        calls[state["location"]] = (state, result)
    return result


def expected(location, hour, day_name):
    weekend = 1 if day_name in ("Saturday", "Sunday") else 0
    meta = routes.MUMBAI_LOCATIONS[location]
    return real_predict({"location": location, "hour": hour, "day_type": weekend}, meta, day_name)[1]


routes.predict_crowd = spy


def fake_clock(when):
    """Pretend the process clock reads `when` (timezone-aware); now(tz) converts it like the real one."""
    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return when.astimezone(tz)
    clock.datetime = FakeDatetime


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
    today = day_code(when.strftime("%A"))
    for state, (_, _, f, _) in calls.values():
        assert state["day_type"] == is_weekend
        assert f[0] == today and f[2] == is_weekend and f[3] == 1 - is_weekend
        assert f[9] == 0, "weekend must not be sent as a public holiday"
    print(f"OK {when:%A}: {len(calls)} locations scored by the model, weekend={is_weekend}")


def check_heatmap_and_best_time():
    client = TestClient(app)
    days = routes.WEEKDAYS + routes.WEEKEND

    r = client.get("/heatmap", params={"location": "Dadar Station"}).json()
    for d, day in enumerate(days):  # rows Monday..Sunday
        for i, hour in enumerate(range(5, 23)):
            assert r["heatmap"][d][i] == int(round(expected("Dadar Station", hour, day))), (day, hour)

    for day_type, group in (("weekday", routes.WEEKDAYS), ("weekend", routes.WEEKEND)):
        r = client.get("/best-time", params={"location": "Juhu Beach", "day_type": day_type}).json()
        for slot in r["best_times"]:
            mean = sum(int(round(expected("Juhu Beach", slot["hour"], d))) for d in group) / len(group)
            assert slot["crowd_score"] == int(round(mean)), (day_type, slot)
    print("OK heatmap (Mon..Sun) and best-time (weekday/weekend) use the model")


def check_crowd_label_boundaries():
    cases = {29.9: "Low", 30: "Moderate", 54.9: "Moderate", 55: "High", 79.9: "High", 80: "Very High"}
    for score, label in cases.items():
        assert inference.crowd_label(score) == label, (score, inference.crowd_label(score))
    for _, (label, score, _, _) in calls.values():  # predict_crowd's label comes from crowd_label
        assert label == inference.crowd_label(score), (label, score)
    print("OK crowd_label boundaries (29.9, 30, 54.9, 55, 79.9, 80)")


def check_now_ist_on_utc_server():
    fake_clock(datetime(2026, 12, 20, 7, 49, tzinfo=timezone.utc))  # Sunday 13:19 IST
    assert clock.now_ist().hour == 13, clock.now_ist()
    assert TestClient(app).get("/pulse").json()["hour"] == 13
    fake_clock(datetime(2026, 12, 19, 20, 0, tzinfo=timezone.utc))  # Saturday 20:00 UTC
    assert clock.now_ist().strftime("%A") == "Sunday", clock.now_ist()
    print("OK now_ist on a UTC clock: 07:49 UTC -> hour 13, Saturday 20:00 UTC -> Sunday")


app = FastAPI()
app.include_router(routes.router)

if __name__ == "__main__":
    assert routes.crowd_model is not None, "crowd_model.pkl not loaded"
    check_all_urls(datetime(2026, 12, 9, 9, tzinfo=clock.IST))   # Wednesday
    check_all_urls(datetime(2026, 12, 12, 9, tzinfo=clock.IST))  # Saturday
    check_heatmap_and_best_time()
    check_crowd_label_boundaries()
    check_now_ist_on_utc_server()
