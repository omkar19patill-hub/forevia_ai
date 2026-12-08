"""Run from backend/:  python test_fix.py"""
from agents.langgraph_flow import AgentState
from model.inference import MONTH_WEATHER, load_resources, location_profile
from tools.mumbai_context import MUMBAI_LOCATIONS

_, encoders = load_resources()
known = {col: set(enc.classes_) for col, enc in encoders.items()}

for name, meta in MUMBAI_LOCATIONS.items():
    values = location_profile(name, meta["type"], meta["lat"], meta["lon"])
    for col, value in zip(("zone", "category", "area_type"), values):
        assert value in known[col], f"{name}: unknown {col} {value!r}"

assert set(MONTH_WEATHER.values()) <= known["weather_condition"]
assert location_profile("Infinity Mall Andheri", "mall", 19.14, 72.83)[2] == "retail"
assert {"ml_features", "crowd_pattern", "pattern_based_score"} <= set(AgentState.__annotations__)
print(f"OK: all {len(MUMBAI_LOCATIONS)} locations use words the model knows")
