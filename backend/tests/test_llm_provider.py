"""
Checks that an unusable LLM reply gives the fallback answer, and that no log line prints the API key.

Run from backend/:  .venv/bin/python tests/test_llm_provider.py

Runs offline: requests.post is stubbed, .env is not loaded, and the key is a dummy.
"""
import contextlib
import io
import os
import sys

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
        answer = provider.llm.invoke("hello").content
    assert KEY not in log.getvalue(), "API key printed in the log"
    return answer, log.getvalue()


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
