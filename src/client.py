"""HTTP client for OpenAI-compatible chat completion APIs.

Built against the Hugging Face Router (`/v1/chat/completions`), but the
request/response schema is the standard OpenAI chat completions shape, so
this client works unmodified against any other OpenAI-compatible endpoint —
just point `api_url` elsewhere and pass a matching bearer token.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import requests

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class APIClientError(Exception):
    """Base exception for all client-side API errors."""

    def __init__(self, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.http_status = http_status


class AuthenticationError(APIClientError):
    """Raised on 401/403. Never retried."""


class APIRequestError(APIClientError):
    """Raised when a request ultimately fails (including after retries)."""


@dataclass
class ChatCompletionResult:
    content: str
    usage: dict[str, int]
    raw: dict[str, Any]


class OpenAICompatibleClient:
    """Minimal client for an OpenAI-compatible `/v1/chat/completions` endpoint."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        *,
        timeout: float = 60.0,
        max_retries: int = 3,
        backoff_base: float = 2.0,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required (set HF_TOKEN)")
        if not api_url:
            raise ValueError("api_url is required")
        self.api_url = api_url
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _sleep_for_attempt(self, attempt_index: int) -> None:
        time.sleep(self.backoff_base ** (attempt_index + 1))

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        top_p: float,
        max_tokens: int,
        stream: bool = False,
    ) -> ChatCompletionResult:
        """Send one chat completion request, retrying on transient failures.

        Retries with exponential backoff on HTTP 429/500/502/503/504 and on
        network-level timeouts/connection errors. Does not retry on 401/403.
        """
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": stream,
        }

        last_error: Exception | None = None
        total_attempts = self.max_retries + 1

        for attempt in range(total_attempts):
            try:
                response = self._session.post(
                    self.api_url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout,
                )
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_error = exc
                if attempt < total_attempts - 1:
                    self._sleep_for_attempt(attempt)
                    continue
                raise APIRequestError(
                    f"Network error after {total_attempts} attempts: {exc}"
                ) from exc

            if response.status_code in (401, 403):
                raise AuthenticationError(
                    f"Authentication failed ({response.status_code}): {response.text}",
                    http_status=response.status_code,
                )

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = APIRequestError(
                    f"Transient error {response.status_code}: {response.text}",
                    http_status=response.status_code,
                )
                if attempt < total_attempts - 1:
                    self._sleep_for_attempt(attempt)
                    continue
                raise last_error

            if not response.ok:
                raise APIRequestError(
                    f"Request failed ({response.status_code}): {response.text}",
                    http_status=response.status_code,
                )

            data = response.json()
            try:
                choice = data["choices"][0]
                content = choice["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise APIRequestError(f"Unexpected response shape: {data}") from exc
            usage = data.get("usage") or {}
            return ChatCompletionResult(content=content, usage=usage, raw=data)

        # Unreachable in practice — the loop always returns or raises.
        assert last_error is not None
        raise APIRequestError(str(last_error))
