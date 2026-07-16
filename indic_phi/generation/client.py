"""Unified chat client over OpenAI-compatible backends with route fallback.

Hosted NIM, local NIM, vLLM/SGLang/llama.cpp servers, Sarvam, and Gemini all
expose chat.completions, so infrastructure choice lives entirely in
configs/models.yaml. Routes are tried in order; a backend without its API key
set (or that errors) falls through to the next. `backend: mock` runs offline.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

from .. import config
from . import mock

log = logging.getLogger(__name__)


class AllRoutesFailed(RuntimeError):
    pass


@dataclass
class ChatResult:
    text: str
    backend: str
    model: str


class ChatClient:
    def __init__(self, role: str):
        cfg = config.models()
        self.role = role
        self.role_cfg = cfg["roles"][role]
        self.backends = cfg["backends"]
        self._clients: dict[str, object] = {}
        self.usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._usage_lock = threading.Lock()

    def _client_for(self, backend: str):
        if backend not in self._clients:
            import openai

            b = self.backends[backend]
            api_key = os.environ.get(b.get("api_key_env") or "", "") or "not-needed"
            self._clients[backend] = openai.OpenAI(
                base_url=b["base_url"], api_key=api_key, timeout=120, max_retries=1
            )
        return self._clients[backend]

    def _route_available(self, backend: str) -> bool:
        b = self.backends[backend]
        if b["base_url"] == "mock":
            return True
        if b["base_url"].startswith("http://localhost"):
            return True  # local servers need no key; connection errors fall through
        key_env = b.get("api_key_env") or ""
        return bool(key_env and os.environ.get(key_env))

    RATE_LIMIT_ATTEMPTS = 4          # tries per route on 429 before falling through
    RATE_LIMIT_BASE_SLEEP = 10.0     # seconds; grows linearly per retry

    def _is_rate_limit(self, exc: Exception) -> bool:
        if getattr(exc, "status_code", None) != 429:
            return False
        # a daily-quota 429 (e.g. Gemini free tier "…PerDay…" violations) won't
        # clear within any sane backoff — fall through to the next route instead
        return "PerDay" not in str(exc)

    def complete(self, messages: list[dict], json_mode: bool = False) -> ChatResult:
        errors: list[str] = []
        for route in self.role_cfg["routes"]:
            backend, model = route["backend"], route["model"]
            if not self._route_available(backend):
                errors.append(f"{backend}: no API key")
                continue
            if self.backends[backend]["base_url"] == "mock":
                return ChatResult(mock.respond(self.role, messages), "mock", model)
            for attempt in range(self.RATE_LIMIT_ATTEMPTS):
                try:
                    return self._complete_route(route, messages, json_mode)
                except Exception as exc:
                    # transient rate limits deserve a same-route backoff;
                    # daily-quota exhaustion (RetryInfo of minutes) does not,
                    # but linear backoff caps the wait either way
                    if self._is_rate_limit(exc) and attempt < self.RATE_LIMIT_ATTEMPTS - 1:
                        sleep_s = self.RATE_LIMIT_BASE_SLEEP * (attempt + 1)
                        log.warning("route %s/%s rate-limited; retrying in %.0fs",
                                    backend, model, sleep_s)
                        time.sleep(sleep_s)
                        continue
                    log.warning("route %s/%s failed: %s", backend, model, exc)
                    errors.append(f"{backend}/{model}: {exc}")
                    break
        raise AllRoutesFailed(f"all {self.role} routes failed: {'; '.join(errors)}")

    def _complete_route(self, route: dict, messages: list[dict], json_mode: bool) -> ChatResult:
        backend, model = route["backend"], route["model"]
        kwargs: dict = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if route.get("extra_body"):
            kwargs["extra_body"] = route["extra_body"]
        resp = self._client_for(backend).chat.completions.create(
            model=model,
            messages=messages,
            temperature=self.role_cfg.get("temperature", 0.7),
            max_tokens=self.role_cfg.get("max_tokens", 2048),
            **kwargs,
        )
        text = resp.choices[0].message.content or ""
        if not text.strip():
            raise ValueError("empty completion")
        u = getattr(resp, "usage", None)
        with self._usage_lock:
            self.usage["requests"] += 1
            if u is not None:
                self.usage["prompt_tokens"] += u.prompt_tokens or 0
                self.usage["completion_tokens"] += u.completion_tokens or 0
        return ChatResult(text, backend, model)


def mock_client(role: str) -> ChatClient:
    """A ChatClient whose only route is the offline mock backend."""
    client = ChatClient(role)
    client.role_cfg = dict(client.role_cfg)
    client.role_cfg["routes"] = [{"backend": "mock", "model": "mock"}]
    return client
