"""
Checks that made-up signals never pass as real ones.

Run from backend/:  .venv/bin/python tests/test_honest_signals.py

Runs offline: requests is stubbed, .env is not loaded, and the LLM is replaced by a prompt recorder.
"""
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dotenv
dotenv.load_dotenv = lambda *a, **k: False
import requests


def blocked(*a, **k):
    raise requests.exceptions.ConnectionError("offline test")


requests.get = requests.post = blocked

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import agents.langgraph_flow as flow
import database.models
import tools.event_tool as event_tool
from tools.x_tool import get_x_signals

database.models.log_prediction = lambda state: None
prompts = []


def record(prompt):
    prompts.append(prompt.to_string())
    return AIMessage(content="A long enough line written by the model", response_metadata={"source": "llm"})


flow.llm = RunnableLambda(record)


def build_prompts(live, events):
    """Both text prompts for a coastal place in the given signal state."""
    source = "live" if live else "simulated"
    state = {
        "query": "q", "location": "Juhu Beach", "hour": 18, "day_type": 0, "prediction": "High",
        "reasoning_trace": [], "ml_features": [0] * 10, "crowd_pattern": {}, "events": events,
        "weather": {"temp": 36.7, "humidity": 83, "windspeed": 13.3, "rain": 4.4, "condition": "Rain", "source": source},
        "traffic": {"congestion_ratio": 1.77, "sources": ["TomTom Live" if live else "TomTom Simulated", "simulated"]},
        "aqi": {"aqi": 177, "source": source},
        "tides": {"tide_level": "High", "height": 3.99, "source": source},
        "social_signals": get_x_signals("Juhu Beach") | {"sentiment": "High", "recent_reports": 39},
    }
    prompts.clear()
    flow.generate_suggestions_node(flow.build_explanation_node(state))
    assert len(prompts) == 2, "a node failed before calling the LLM"
    return prompts


if __name__ == "__main__":
    # Events: no key, API error, empty result -> always []
    event_tool.PREDICT_HQ_API_KEY = None
    assert event_tool.get_events() == []
    event_tool.PREDICT_HQ_API_KEY = "dummy"
    with contextlib.redirect_stdout(io.StringIO()):
        assert event_tool.get_events() == []
    reply = requests.Response()
    reply.status_code = 200
    reply.json = lambda: {"results": []}
    event_tool.requests.get = lambda *a, **k: reply
    assert event_tool.get_events() == []
    print("OK events are [] without a key, on an error and on an empty result")

    assert get_x_signals("Dadar Station")["status"] == "Simulated"
    print("OK social data is marked Simulated")

    fake = ("36.7", "83%", "13.3", "4.4", "1.77", "congestion ratio", "177", "3.99", "39 reports", "Social sentiment")
    for prompt in build_prompts(live=False, events=[]):
        for value in fake + ("events within 5km of this", "No events within 5km"):
            assert value not in prompt, f"simulated value {value!r} in the prompt"
    print("OK simulated values stay out of both AI prompts")

    explain, suggest = build_prompts(live=True, events=[{"name": "Juhu Beach Festival", "category": "festivals"}])
    for value in ("36.7", "83%", "13.3", "4.4", "1.77", "177", "Juhu Beach Festival"):
        assert value in explain, value
    for value in ("36.7", "4.4", "1.77", "Events nearby"):
        assert value in suggest, value
    for prompt in (explain, suggest):
        assert "39 reports" not in prompt and "Social sentiment" not in prompt  # always simulated
    print("OK live values still reach the prompts")

    # The pattern score is in the prompt too: simulated weather and traffic must not move it
    flow.get_weather = lambda **k: {"rain": 9, "source": "simulated"}
    import tools.traffic_tool as traffic_tool
    scores = []
    for sources in (["TomTom Simulated"], ["TomTom Live"]):
        traffic_tool.get_comprehensive_traffic_for_location = lambda *a: {"congestion_ratio": 1.9, "sources": sources}
        state = flow.fetch_signals_node({"location": "Andheri Station", "hour": 14, "day_type": 0, "reasoning_trace": []})
        assert state["events"] == []
        scores.append(state["pattern_based_score"])
        log = "\n".join(state["reasoning_trace"])
        assert ("Traffic (sample): 1.9x" in log) == (sources == ["TomTom Simulated"]), log
        assert "Traffic" in log and "Scraping" not in log and "simulated social" in log, log
    assert scores[1] == scores[0] + 15, scores
    print("OK only live traffic moves the pattern score")
    print("OK the agent log marks sample traffic and simulated social data")

    # Crowd score: simulated traffic = no traffic, live traffic still counts
    def predict(traffic):
        """(ML score line, rule-based score line) from the agent log for the same place and hour."""
        lines = []
        for model in (real_predict, lambda *a: (None, 0.0, None, None)):
            flow.predict_crowd = model
            state = flow.run_prediction_node({"location": "Andheri Station", "hour": 14, "day_type": 0,
                                              "traffic": traffic, "reasoning_trace": []})
            lines.append(next(x for x in state["reasoning_trace"] if "Primary Model" in x or "Heuristic Result" in x))
        return lines

    real_predict = flow.predict_crowd
    none = predict(None)
    simulated = predict({"congestion_ratio": 1.9, "sources": ["TomTom Simulated", "simulated"]})
    live = predict({"congestion_ratio": 1.9, "sources": ["TomTom Live", "simulated"]})
    assert "Primary Model" in none[0] and "Heuristic Result" in none[1], none
    assert simulated == none, (simulated, none)
    assert live[0] != none[0] and live[1] != none[1], (live, none)
    print("OK simulated traffic does not change the crowd score, live traffic does")
