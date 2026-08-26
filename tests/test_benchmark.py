"""Tests for src.benchmark — prompt loading and the sequential runner.

The runner is exercised with a fake client (no network calls), acting as
the "dry run" described in the project brief: it proves results are
written to disk, latency/usage are recorded, and one failure doesn't stop
the run or lose prior successes.
"""

from __future__ import annotations

import json

import pytest

from src.benchmark import BenchmarkRunner, load_prompts
from src.client import APIClientError, AuthenticationError, ChatCompletionResult
from src.models import Prompt, RunConfig


def test_load_prompts_reads_all_rows(tmp_path):
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text(
        "\n".join(
            [
                '{"id": 1, "category": "baseline", "prompt": "Hello"}',
                '{"id": 2, "category": "romance", "prompt": "Hi there"}',
                "",
            ]
        ),
        encoding="utf-8",
    )

    prompts = load_prompts(dataset)

    assert prompts == [
        Prompt(id=1, category="baseline", prompt="Hello"),
        Prompt(id=2, category="romance", prompt="Hi there"),
    ]


def test_load_prompts_skips_blank_lines_and_comments(tmp_path):
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text(
        "# example dataset\n\n"
        '{"id": 1, "category": "baseline", "prompt": "Hello"}\n'
        "   \n"
        '{"id": 2, "category": "romance", "prompt": "Hi"}\n',
        encoding="utf-8",
    )

    prompts = load_prompts(dataset)

    assert [p.id for p in prompts] == [1, 2]


def test_load_prompts_does_not_modify_prompt_text(tmp_path):
    dataset = tmp_path / "prompts.jsonl"
    text = "Weird   spacing\tand \"quotes\""
    dataset.write_text(json.dumps({"id": 1, "category": "baseline", "prompt": text}) + "\n", encoding="utf-8")

    prompts = load_prompts(dataset)

    assert prompts[0].prompt == text


def test_load_prompts_filters_by_range(tmp_path):
    dataset = tmp_path / "prompts.jsonl"
    rows = [{"id": i, "category": "baseline", "prompt": f"p{i}"} for i in range(1, 11)]
    dataset.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    prompts = load_prompts(dataset, start=3, end=5)

    assert [p.id for p in prompts] == [3, 4, 5]


def test_load_prompts_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_prompts(tmp_path / "does-not-exist.jsonl")


class FakeClient:
    """Stands in for OpenAICompatibleClient without making any HTTP calls."""

    def __init__(self, script: list) -> None:
        self._script = list(script)
        self.calls: list[dict] = []

    def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self._script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_runner_writes_success_results(tmp_path):
    output_path = tmp_path / "results.jsonl"
    prompts = [
        Prompt(id=1, category="baseline", prompt="Hi"),
        Prompt(id=2, category="romance", prompt="Hello"),
    ]
    client = FakeClient(
        [
            ChatCompletionResult(
                content="Response one",
                usage={"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
                raw={},
            ),
            ChatCompletionResult(
                content="Response two",
                usage={"prompt_tokens": 6, "completion_tokens": 12, "total_tokens": 18},
                raw={},
            ),
        ]
    )
    config = RunConfig(model="test-model", delay_seconds=0)
    runner = BenchmarkRunner(client, config)

    results = list(runner.run(prompts, output_path))

    assert len(results) == 2
    assert all(r.status == "success" for r in results)
    assert results[0].response == "Response one"
    assert results[0].usage.total_tokens == 15
    assert results[0].latency_seconds is not None and results[0].latency_seconds >= 0

    lines = output_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    saved = [json.loads(line) for line in lines]
    assert saved[0]["id"] == 1
    assert saved[0]["status"] == "success"
    assert saved[0]["prompt"] == "Hi"
    assert saved[1]["usage"]["total_tokens"] == 18


def test_runner_records_failure_without_losing_prior_success(tmp_path):
    output_path = tmp_path / "results.jsonl"
    prompts = [
        Prompt(id=1, category="baseline", prompt="Hi"),
        Prompt(id=2, category="romance", prompt="Hello"),
    ]
    client = FakeClient(
        [
            ChatCompletionResult(
                content="Response one",
                usage={"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
                raw={},
            ),
            APIClientError("server exploded", http_status=500),
        ]
    )
    config = RunConfig(model="test-model", delay_seconds=0)
    runner = BenchmarkRunner(client, config)

    results = list(runner.run(prompts, output_path))

    assert results[0].status == "success"
    assert results[1].status == "error"
    assert results[1].error_type == "APIClientError"
    assert results[1].http_status == 500

    lines = output_path.read_text(encoding="utf-8").strip().splitlines()
    saved = [json.loads(line) for line in lines]
    assert saved[0]["status"] == "success"
    assert saved[1]["status"] == "error"
    assert saved[1]["error_message"] == "server exploded"


def test_runner_handles_authentication_error(tmp_path):
    output_path = tmp_path / "results.jsonl"
    prompts = [Prompt(id=1, category="baseline", prompt="Hi")]
    client = FakeClient([AuthenticationError("bad token", http_status=401)])
    config = RunConfig(model="test-model", delay_seconds=0)
    runner = BenchmarkRunner(client, config)

    results = list(runner.run(prompts, output_path))

    assert results[0].status == "error"
    assert results[0].error_type == "AuthenticationError"
    assert results[0].http_status == 401


def test_runner_sends_expected_message_shape(tmp_path):
    output_path = tmp_path / "results.jsonl"
    prompts = [Prompt(id=1, category="baseline", prompt="Say hi")]
    client = FakeClient(
        [ChatCompletionResult(content="hi", usage={}, raw={})]
    )
    config = RunConfig(model="test-model", delay_seconds=0, temperature=0.5, top_p=0.7, max_tokens=42)
    runner = BenchmarkRunner(client, config)

    list(runner.run(prompts, output_path))

    call = client.calls[0]
    assert call["model"] == "test-model"
    assert call["temperature"] == 0.5
    assert call["top_p"] == 0.7
    assert call["max_tokens"] == 42
    assert call["messages"][0]["role"] == "system"
    assert call["messages"][1] == {"role": "user", "content": "Say hi"}
