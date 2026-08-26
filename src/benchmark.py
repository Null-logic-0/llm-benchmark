"""Benchmark dataset loading and the sequential benchmark runner."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from src.client import AuthenticationError, APIClientError, OpenAICompatibleClient
from src.models import BenchmarkResult, Prompt, RunConfig, Usage


def load_prompts(
    path: str | Path,
    *,
    start: int | None = None,
    end: int | None = None,
) -> list[Prompt]:
    """Load prompts from a JSONL dataset file.

    Each line must be a JSON object with `id`, `category`, and `prompt`.
    Prompts are returned exactly as read — the runner must never rewrite
    prompt text. If `start`/`end` are given, only prompts whose `id` falls
    in that inclusive range are returned.
    """
    path = Path(path)
    prompts: list[Prompt] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON — {exc}") from exc
            prompts.append(
                Prompt(id=data["id"], category=data["category"], prompt=data["prompt"])
            )

    if start is not None:
        prompts = [p for p in prompts if p.id >= start]
    if end is not None:
        prompts = [p for p in prompts if p.id <= end]

    return prompts


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResultWriter:
    """Appends benchmark results to a JSONL file, flushing after every write."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO = self.path.open("a", encoding="utf-8")

    def write(self, result: BenchmarkResult) -> None:
        self._file.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "ResultWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class BenchmarkRunner:
    """Runs a list of prompts against a chat completion client, sequentially.

    Results are written to disk one at a time (flushed after every request)
    so a failure partway through a run never loses prior successful results.
    """

    def __init__(self, client: OpenAICompatibleClient, config: RunConfig) -> None:
        self.client = client
        self.config = config

    def _run_one(self, prompt: Prompt) -> BenchmarkResult:
        messages = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": prompt.prompt},
        ]

        start_time = time.monotonic()
        try:
            result = self.client.chat_completion(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens,
                stream=self.config.stream,
            )
        except AuthenticationError as exc:
            return BenchmarkResult(
                id=prompt.id,
                status="error",
                category=prompt.category,
                model=self.config.model,
                error_type="AuthenticationError",
                error_message=str(exc),
                http_status=exc.http_status,
                timestamp=_now_iso(),
            )
        except APIClientError as exc:
            return BenchmarkResult(
                id=prompt.id,
                status="error",
                category=prompt.category,
                model=self.config.model,
                error_type=type(exc).__name__,
                error_message=str(exc),
                http_status=exc.http_status,
                timestamp=_now_iso(),
            )
        except Exception as exc:  # noqa: BLE001 - record any unexpected failure, don't crash the run
            return BenchmarkResult(
                id=prompt.id,
                status="error",
                category=prompt.category,
                model=self.config.model,
                error_type=type(exc).__name__,
                error_message=str(exc),
                http_status=None,
                timestamp=_now_iso(),
            )

        latency = time.monotonic() - start_time
        return BenchmarkResult(
            id=prompt.id,
            status="success",
            category=prompt.category,
            model=self.config.model,
            prompt=prompt.prompt,
            response=result.content,
            latency_seconds=round(latency, 4),
            usage=Usage.from_dict(result.usage),
            timestamp=_now_iso(),
        )

    def run(
        self, prompts: Iterable[Prompt], output_path: str | Path
    ) -> Iterator[BenchmarkResult]:
        """Run every prompt in order, writing + yielding each result as it completes."""
        prompts = list(prompts)
        with ResultWriter(output_path) as writer:
            for index, prompt in enumerate(prompts):
                result = self._run_one(prompt)
                writer.write(result)
                yield result
                if index < len(prompts) - 1 and self.config.delay_seconds > 0:
                    time.sleep(self.config.delay_seconds)
