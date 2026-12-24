"""
Checks that an unusable LLM reply gives the fallback answer, that no log line prints the API key,
and that every answer says whether it came from the LLM or the fallback.

Run from backend/:  .venv/bin/python tests/test_llm_provider.py

Runs offline: requests.post is stubbed, .env is not loaded, and the key is a dummy.
"""
import asyncio
import contextlib
import io
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dotenv
dotenv.load_dotenv = lambda *a, **k: False
import requests

import agents.llm_provider as provider

KEY = "sk-or-dummy-key-for-tests"
os.environ["OPENROUTER_API_KEY"] = f"  {KEY}\n"  # pasted with stray whitespace
os.environ["OPENROUTER_MODEL"] = "openrouter/free"
sent = {}


def ask(status=200, content=None, finish_reason="stop", text="", error=None):
    """One llm call against a stubbed reply; returns (answer, log)."""
    def fake_post(url, json, headers, timeout):
        sent.update(headers)
        if error:
            raise error
        resp = requests.Response()
        resp.status_code = status
        resp._content = text.encode()
        if status == 200:
            resp.json = lambda: {"model": "some/reasoning-model", "choices": [
                {"finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}]}
        return resp

    provider.requests.post = fake_post
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        msg = provider.llm.invoke("hello")
    answer = msg.content
    assert msg.response_metadata["source"] == ("llm" if answer == content else "fallback")
    assert KEY not in log.getvalue(), "API key printed in the log"
    return answer, log.getvalue()


def check_concurrent():
    """Mixed good and failed calls in parallel: each answer keeps its own tag."""
    def fake_post(url, json, headers, timeout):
        prompt = json["messages"][0]["content"]
        time.sleep(random.random() / 50)
        resp = requests.Response()
        resp.status_code = 200 if prompt.startswith("good") else 500
        resp._content = b""
        resp.json = lambda: {"choices": [{"message": {"content": prompt}}]}
        return resp

    provider.requests.post = fake_post
    prompts = [f"{'good' if i % 2 else 'bad'} {i}" for i in range(40)]
    with contextlib.redirect_stdout(io.StringIO()), ThreadPoolExecutor(20) as pool:
        msgs = list(pool.map(provider.llm.invoke, prompts))
    for prompt, msg in zip(prompts, msgs):
        good = prompt.startswith("good")
        assert msg.response_metadata["source"] == ("llm" if good else "fallback"), prompt
        assert (msg.content == prompt) == good


def check_callers():
    """The graph (/query, /predict/stream) and /report-ai pass the tag on."""
    import agents.langgraph_flow as flow
    import api.routes as routes
    import database.models
    database.models.log_prediction = lambda state: None

    def run(status, content, node_input):
        def fake_post(url, json, headers, timeout):
            resp = requests.Response()
            resp.status_code = status
            resp._content = b""
            resp.json = lambda: {"choices": [{"message": {"content": content}}]}
            return resp
        provider.requests.post = fake_post
        with contextlib.redirect_stdout(io.StringIO()):
            return node_input()

    # A graph of just the two text nodes, so keys missing from AgentState would be dropped here too
    graph = flow.StateGraph(flow.AgentState)
    graph.add_node("explain", flow.build_explanation_node)
    graph.add_node("suggest", flow.generate_suggestions_node)
    graph.set_entry_point("explain")
    graph.add_edge("explain", "suggest")
    graph.add_edge("suggest", flow.END)
    graph = graph.compile()
    state = {"query": "q", "location": "Dadar Station", "hour": 18, "day_type": 0, "prediction": "High",
             "confidence": 0.9, "events": [], "reasoning_trace": [], "weather": {}, "traffic": {}, "aqi": {},
             "tides": {}, "social_signals": {}, "ml_features": [0] * 10, "crowd_pattern": {}}
    line = "A long enough line written by the model"
    report = json.dumps({"location": "Dadar Station", "title": "T", "description": "D", "severity": "high", "crowd": 70})
    report_ai = lambda: asyncio.run(routes.parse_report_ai(routes.ReportAIRequest(text="crowd at dadar")))
    for status, source in ((200, "llm"), (500, "fallback")):
        out = run(status, line, lambda: graph.invoke({**state, "reasoning_trace": []}))
        assert out["reasons_source"] == out["suggestions_source"] == source, out
        assert (line in out["reasons"]) == (line in out["suggestions"]) == (source == "llm"), out
        out = run(status, report, report_ai)
        assert (out["status"], out["source"]) == ("success", source), out
    # LLM answered, but no suggestion survived: only templates are shown
    assert run(200, "short", lambda: graph.invoke({**state, "reasoning_trace": []}))["suggestions_source"] == "fallback"
    out = run(200, "not json", report_ai)
    assert (out["status"], out["source"]) == ("fallback", "fallback"), out


if __name__ == "__main__":
    fallback = provider.llm._generate_fallback("hello")

    assert ask(content="real answer") == ("real answer", "")
    assert sent["Authorization"] == f"Bearer {KEY}"
    print("OK normal reply is returned, key is stripped")

    for empty in (None, "", "  \n"):
        answer, log = ask(content=empty, finish_reason="length")
        assert answer == fallback
        assert "some/reasoning-model" in log and "finish_reason=length" in log, log
    print("OK empty content logs model and finish_reason, then falls back")

    answer, log = ask(status=401, text=f"Incorrect API key provided: {KEY}")
    assert answer == fallback and "401" in log, log
    answer, log = ask(error=requests.exceptions.InvalidHeader(f"bad header value: 'Bearer {KEY}'"))
    assert answer == fallback and "InvalidHeader" in log, log
    print("OK HTTP errors and exceptions fall back without printing the key")

    check_concurrent()
    print("OK concurrent calls each keep their own source tag")

    check_callers()
    print("OK graph and /report-ai responses carry the source tag")
