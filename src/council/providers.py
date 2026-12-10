"""Model providers (shared design with prompt-regress). Each one turns a Request into a Completion.

Only the standard library is used (urllib), so there's nothing to install
and nothing that changes underneath you. Base URLs can be overridden with
environment variables, which is also how the tests point them at a local
fake server.

    anthropic:<model>   ANTHROPIC_API_KEY   ANTHROPIC_BASE_URL
    openai:<model>      OPENAI_API_KEY      OPENAI_BASE_URL   (any OpenAI-compatible server)
    gemini:<model>      GEMINI_API_KEY      GEMINI_BASE_URL
    ollama:<model>      -                   OLLAMA_HOST
    cmd:<shell command> prompt on stdin, completion on stdout (e.g. `cmd:claude -p`)
    mock:<name>         deterministic, for tests and dry runs
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


class ProviderError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    raw: dict = field(default_factory=dict)


@dataclass
class Request:
    prompt: str
    system: str = ""
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int | None = None


def _post(url: str, body: dict, headers: dict, timeout: float = 120.0, retries: int = 4) -> dict:
    data = json.dumps(body).encode()
    delay = 1.0
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code in (408, 409, 429, 500, 502, 503, 504, 529) and attempt < retries:
                retry_after = e.headers.get("retry-after")
                time.sleep(float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else delay + random.random() * 0.25)
                delay = min(delay * 2, 30)
                continue
            raise ProviderError(f"HTTP {e.code} from {url.split('?')[0]}: {detail}") from None
        except urllib.error.URLError as e:
            if attempt < retries:
                time.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            raise ProviderError(f"cannot reach {url.split('?')[0]}: {e.reason}") from None
    raise ProviderError("unreachable")  # pragma: no cover


def _key(var: str) -> str:
    v = os.environ.get(var)
    if not v:
        raise ProviderError(f"{var} is not set")
    return v


def anthropic(model: str, r: Request) -> Completion:
    base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    body: dict = {"model": model, "max_tokens": r.max_tokens, "temperature": r.temperature,
                  "messages": [{"role": "user", "content": r.prompt}]}
    if r.system:
        body["system"] = r.system
    out = _post(f"{base}/v1/messages", body, {"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"})
    text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
    u = out.get("usage", {})
    return Completion(text, "anthropic", model, u.get("input_tokens", 0), u.get("output_tokens", 0), raw=out)


def openai(model: str, r: Request) -> Completion:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    msgs = ([{"role": "system", "content": r.system}] if r.system else []) + [{"role": "user", "content": r.prompt}]
    body: dict = {"model": model, "messages": msgs, "temperature": r.temperature, "max_completion_tokens": r.max_tokens}
    if r.seed is not None:
        body["seed"] = r.seed
    out = _post(f"{base}/chat/completions", body, {"authorization": f"Bearer {_key('OPENAI_API_KEY')}"})
    choice = (out.get("choices") or [{}])[0]
    u = out.get("usage", {})
    return Completion(choice.get("message", {}).get("content") or "", "openai", model,
                      u.get("prompt_tokens", 0), u.get("completion_tokens", 0), raw=out)


def gemini(model: str, r: Request) -> Completion:
    base = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    body: dict = {"contents": [{"role": "user", "parts": [{"text": r.prompt}]}],
                  "generationConfig": {"temperature": r.temperature, "maxOutputTokens": r.max_tokens}}
    if r.system:
        body["systemInstruction"] = {"parts": [{"text": r.system}]}
    if r.seed is not None:
        body["generationConfig"]["seed"] = r.seed
    out = _post(f"{base}/models/{model}:generateContent", body, {"x-goog-api-key": _key("GEMINI_API_KEY")})
    cands = out.get("candidates") or []
    if not cands:
        reason = (out.get("promptFeedback") or {}).get("blockReason", "no candidates")
        raise ProviderError(f"gemini returned no output ({reason})")
    text = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))
    u = out.get("usageMetadata", {})
    return Completion(text, "gemini", model, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0), raw=out)


def ollama(model: str, r: Request) -> Completion:
    base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if not base.startswith("http"):
        base = "http://" + base
    msgs = ([{"role": "system", "content": r.system}] if r.system else []) + [{"role": "user", "content": r.prompt}]
    opts: dict = {"temperature": r.temperature, "num_predict": r.max_tokens}
    if r.seed is not None:
        opts["seed"] = r.seed
    out = _post(f"{base}/api/chat", {"model": model, "messages": msgs, "stream": False, "options": opts}, {})
    return Completion(out.get("message", {}).get("content", ""), "ollama", model,
                      out.get("prompt_eval_count", 0), out.get("eval_count", 0), raw=out)


def command(cmd: str, r: Request) -> Completion:
    """Run any CLI. The prompt (with the system prompt above it) goes to stdin."""
    stdin = (r.system + "\n\n" if r.system else "") + r.prompt
    try:
        p = subprocess.run(shlex.split(cmd), input=stdin, capture_output=True, text=True, timeout=600)
    except FileNotFoundError:
        raise ProviderError(f"command not found: {cmd.split()[0]}") from None
    except subprocess.TimeoutExpired:
        raise ProviderError(f"command timed out: {cmd}") from None
    if p.returncode != 0:
        raise ProviderError(f"`{cmd}` exited {p.returncode}: {p.stderr.strip()[:300]}")
    return Completion(p.stdout.strip(), "cmd", cmd)


def mock(name: str, r: Request) -> Completion:
    """Deterministic fake. `mock:echo` echoes, `mock:upper` shouts, `mock:hash`
    returns a stable digest, `mock:json` wraps the prompt in JSON."""
    if name == "echo":
        text = r.prompt
    elif name == "upper":
        text = r.prompt.upper()
    elif name == "json":
        text = json.dumps({"answer": r.prompt, "ok": True})
    else:
        text = hashlib.sha256((r.system + r.prompt + name).encode()).hexdigest()[:16]
    return Completion(text, "mock", name, len(r.prompt.split()), len(text.split()))


PROVIDERS = {"anthropic": anthropic, "openai": openai, "gemini": gemini, "ollama": ollama, "cmd": command, "mock": mock}

# USD per million tokens (input, output). Only used for the cost column;
# override with [pricing] in the test file. Unknown models show no cost.
PRICES: dict[str, tuple[float, float]] = {}


def complete(spec: str, r: Request) -> Completion:
    kind, _, model = spec.partition(":")
    if kind not in PROVIDERS or not model:
        raise ProviderError(f"bad provider `{spec}`; use one of {', '.join(p + ':<model>' for p in PROVIDERS)}")
    t0 = time.perf_counter()
    c = PROVIDERS[kind](model, r)
    c.latency_ms = (time.perf_counter() - t0) * 1000
    return c
