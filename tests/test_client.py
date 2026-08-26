"""Tests for src.client — all HTTP calls are mocked, no network access."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from src.client import (
    APIRequestError,
    AuthenticationError,
    OpenAICompatibleClient,
)


def _make_response(status_code: int, json_data: dict | None = None, text: str = "") -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.ok = 200 <= status_code < 300
    response.text = text or str(json_data)
    response.json.return_value = json_data or {}
    return response


def _client(**kwargs) -> OpenAICompatibleClient:
    defaults = dict(api_url="https://example.test/v1/chat/completions", api_key="fake-token")
    defaults.update(kwargs)
    return OpenAICompatibleClient(**defaults)


def test_successful_chat_completion():
    client = _client()
    success_payload = {
        "choices": [{"message": {"content": "Hello there."}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    with patch.object(client._session, "post", return_value=_make_response(200, success_payload)) as mock_post:
        result = client.chat_completion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.8,
            top_p=0.9,
            max_tokens=100,
        )

    assert result.content == "Hello there."
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    mock_post.assert_called_once()
    _, kwargs = mock_post.call_args
    assert kwargs["headers"]["Authorization"] == "Bearer fake-token"
    assert kwargs["json"]["model"] == "test-model"


def test_authentication_error_not_retried():
    client = _client(max_retries=3)
    with patch.object(client._session, "post", return_value=_make_response(401, text="unauthorized")) as mock_post:
        with pytest.raises(AuthenticationError):
            client.chat_completion(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.8,
                top_p=0.9,
                max_tokens=100,
            )
    assert mock_post.call_count == 1


def test_retries_on_transient_status_then_succeeds():
    client = _client(max_retries=3, backoff_base=0)  # backoff_base=0 -> no real sleep delay
    success_payload = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    responses = [
        _make_response(503, text="unavailable"),
        _make_response(429, text="rate limited"),
        _make_response(200, success_payload),
    ]
    with patch.object(client._session, "post", side_effect=responses) as mock_post, \
         patch("src.client.time.sleep") as mock_sleep:
        result = client.chat_completion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.8,
            top_p=0.9,
            max_tokens=100,
        )

    assert result.content == "ok"
    assert mock_post.call_count == 3
    assert mock_sleep.call_count == 2


def test_raises_after_exhausting_retries():
    client = _client(max_retries=2, backoff_base=0)
    with patch.object(client._session, "post", return_value=_make_response(500, text="server error")) as mock_post, \
         patch("src.client.time.sleep"):
        with pytest.raises(APIRequestError):
            client.chat_completion(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.8,
                top_p=0.9,
                max_tokens=100,
            )
    assert mock_post.call_count == 3  # 1 initial + 2 retries


def test_network_timeout_retried_then_raises():
    client = _client(max_retries=1, backoff_base=0)
    with patch.object(
        client._session, "post", side_effect=requests.exceptions.Timeout("timed out")
    ) as mock_post, patch("src.client.time.sleep"):
        with pytest.raises(APIRequestError):
            client.chat_completion(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.8,
                top_p=0.9,
                max_tokens=100,
            )
    assert mock_post.call_count == 2  # 1 initial + 1 retry


def test_non_retryable_error_raises_immediately():
    client = _client(max_retries=3)
    with patch.object(client._session, "post", return_value=_make_response(400, text="bad request")) as mock_post:
        with pytest.raises(APIRequestError):
            client.chat_completion(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.8,
                top_p=0.9,
                max_tokens=100,
            )
    assert mock_post.call_count == 1


def test_missing_api_key_raises():
    with pytest.raises(ValueError):
        OpenAICompatibleClient(api_url="https://example.test", api_key="")
