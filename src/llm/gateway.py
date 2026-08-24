from __future__ import annotations

import json
import random
import re
import time
from typing import Any, Optional

import httpx

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str | None) -> Optional[dict[str, Any]]:
    if text is None:
        return None
    text = str(text).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK_RE.search(text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return None


class LLMError(RuntimeError):
    pass


class LLMProvider:
    def __init__(self, name: str, base_url: str, api_key: str, model: str):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    @property
    def available(self) -> bool:
        return bool(self.api_key)


class LLMGateway:
    def __init__(self, providers: list[LLMProvider], timeout_ms: int = 800, max_attempts: int = 2):
        self.providers = [p for p in providers if p.available]
        self.timeout_ms = timeout_ms
        self.max_attempts = max_attempts
        # persistent connection pool — avoids TLS handshake per request (~50-150ms saved)
        self._clients: dict[str, httpx.Client] = {}
        for p in self.providers:
            self._clients[p.name] = httpx.Client(
                timeout=self.timeout_ms / 1000,
                limits=httpx.Limits(max_keepalive_connections=10, max_connections=10),
                http2=False,
            )

    def _get_client(self, provider: LLMProvider) -> httpx.Client:
        if provider.name not in self._clients:
            self._clients[provider.name] = httpx.Client(timeout=self.timeout_ms / 1000)
        return self._clients[provider.name]

    def _post(self, provider: LLMProvider, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {provider.api_key}", "Content-Type": "application/json"}
        url = f"{provider.base_url}/chat/completions"
        client = self._get_client(provider)
        try:
            resp = client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPError) as e:
            raise LLMError(f"network_error:{provider.name}:{type(e).__name__}:{e}") from e
        if resp.status_code == 429:
            retry_after = float(resp.headers.get("retry-after", 1.0))
            raise LLMError(f"rate_limited:{provider.name}:{retry_after}")
        if resp.status_code >= 500:
            raise LLMError(f"server_error:{provider.name}:{resp.status_code}")
        if resp.status_code >= 400:
            raise LLMError(f"client_error:{provider.name}:{resp.status_code}:{resp.text[:200]}")
        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"bad_response:{provider.name}:{e}") from e
        return {"provider": provider.name, "content": content}

    def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 120,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        if not self.providers:
            raise LLMError("no_providers_configured")
        last_error: Exception | None = None
        for provider in self.providers:
            payload: dict[str, Any] = {
                "model": provider.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            for attempt in range(self.max_attempts):
                try:
                    return self._post(provider, payload)
                except LLMError as e:
                    last_error = e
                    # fast backoff for latency: 0.15 * 2^attempt + jitter, cap 1.0s (was 2s)
                    if attempt < self.max_attempts - 1:
                        wait = 0.15 * (2**attempt) + random.random() * 0.05
                        time.sleep(min(wait, 1.0))
                    # on last attempt, try next provider without extra sleep
        raise LLMError(f"all_providers_failed: {last_error}")

    def close(self):
        for c in self._clients.values():
            try:
                c.close()
            except Exception:
                pass
