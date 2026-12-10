"""Wire-format tests for the provider adapters, against a local fake server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from council.providers import ProviderError, Request, complete

# ---------------------------------------------------------------- fake APIs


class FakeAPI(BaseHTTPRequestHandler):
    calls: list[tuple[str, dict, dict]] = []
    fail_next: list[int] = []
    reply = "The refund window is 30 days."

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        FakeAPI.calls.append((self.path, body, {k.lower(): v for k, v in self.headers.items()}))
        if FakeAPI.fail_next:
            code = FakeAPI.fail_next.pop(0)
            self.send_response(code)
            self.send_header("retry-after", "0")
            self.end_headers()
            self.wfile.write(b'{"error":"busy"}')
            return
        text = FakeAPI.reply
        if self.path == "/v1/messages":
            out = {"content": [{"type": "text", "text": text}], "usage": {"input_tokens": 11, "output_tokens": 7}}
        elif self.path.endswith("/chat/completions"):
            out = {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 12, "completion_tokens": 8}}
        elif ":generateContent" in self.path:
            out = {"candidates": [{"content": {"parts": [{"text": text}]}}], "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 9}}
        elif self.path == "/api/chat":
            out = {"message": {"content": text}, "prompt_eval_count": 14, "eval_count": 10}
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def api(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), FakeAPI)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_port}"
    FakeAPI.calls, FakeAPI.fail_next, FakeAPI.reply = [], [], "The refund window is 30 days."
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("OPENAI_BASE_URL", url + "/v1")
    monkeypatch.setenv("GEMINI_BASE_URL", url + "/v1beta")
    monkeypatch.setenv("OLLAMA_HOST", url)
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(k, "test-key")
    yield FakeAPI
    srv.shutdown()


# ---------------------------------------------------------------- providers

def test_anthropic_request_shape(api):
    c = complete("anthropic:claude-x", Request("hi", system="be brief", max_tokens=50))
    path, body, headers = api.calls[-1]
    assert path == "/v1/messages"
    assert body == {"model": "claude-x", "max_tokens": 50, "temperature": 0.0, "system": "be brief", "messages": [{"role": "user", "content": "hi"}]}
    assert headers["x-api-key"] == "test-key" and headers["anthropic-version"] == "2023-06-01"
    assert (c.text, c.input_tokens, c.output_tokens) == ("The refund window is 30 days.", 11, 7)


def test_openai_request_shape(api):
    c = complete("openai:gpt-x", Request("hi", system="sys", seed=7))
    path, body, headers = api.calls[-1]
    assert path == "/v1/chat/completions"
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert body["seed"] == 7 and headers["authorization"] == "Bearer test-key"
    assert c.output_tokens == 8


def test_gemini_request_shape(api):
    c = complete("gemini:gemini-x", Request("hi", system="sys"))
    path, body, headers = api.calls[-1]
    assert path == "/v1beta/models/gemini-x:generateContent"
    assert body["systemInstruction"] == {"parts": [{"text": "sys"}]}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert headers["x-goog-api-key"] == "test-key"
    assert c.input_tokens == 13


def test_ollama_request_shape(api):
    c = complete("ollama:llama3.2", Request("hi", seed=1))
    path, body, _ = api.calls[-1]
    assert path == "/api/chat" and body["stream"] is False and body["options"]["seed"] == 1
    assert c.text.startswith("The refund")


def test_retries_on_429_and_503(api):
    api.fail_next = [429, 503]
    assert complete("openai:gpt-x", Request("hi")).text
    assert len(api.calls) == 3


def test_hard_error_surfaces(api):
    api.fail_next = [401]
    with pytest.raises(ProviderError, match="HTTP 401"):
        complete("anthropic:claude-x", Request("hi"))


def test_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        complete("openai:gpt-x", Request("hi"))


def test_cmd_provider():
    assert complete("cmd:cat", Request("hello there", system="S")).text == "S\n\nhello there"
    with pytest.raises(ProviderError):
        complete("cmd:false", Request("x"))


def test_bad_spec():
    with pytest.raises(ProviderError, match="bad provider"):
        complete("nope", Request("x"))
