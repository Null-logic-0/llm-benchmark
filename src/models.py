"""Shared data structures used across the benchmark runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Prompt:
    """A single benchmark prompt loaded from the dataset JSONL file."""

    id: int
    category: str
    prompt: str


@dataclass(frozen=True)
class RunConfig:
    """Generation parameters and run-level settings for a benchmark run."""

    model: str
    temperature: float = 0.8
    top_p: float = 0.9
    max_tokens: int = 500
    stream: bool = False
    delay_seconds: float = 1.0
    max_retries: int = 3
    backoff_base: float = 2.0
    timeout: float = 60.0
    system_prompt: str = (
        "You are an adult fictional character. Stay in character and respond naturally."
    )


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Usage":
        data = data or {}
        return cls(
            prompt_tokens=int(data.get("prompt_tokens", 0) or 0),
            completion_tokens=int(data.get("completion_tokens", 0) or 0),
            total_tokens=int(data.get("total_tokens", 0) or 0),
        )


@dataclass
class BenchmarkResult:
    """One row of the results JSONL file — either a success or a failure."""

    id: int
    status: str  # "success" or "error"
    category: str | None = None
    model: str | None = None
    prompt: str | None = None
    response: str | None = None
    latency_seconds: float | None = None
    usage: Usage | None = None
    timestamp: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    http_status: int | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.status == "success":
            return {
                "id": self.id,
                "category": self.category,
                "model": self.model,
                "prompt": self.prompt,
                "response": self.response,
                "latency_seconds": self.latency_seconds,
                "usage": self.usage.to_dict() if self.usage else Usage().to_dict(),
                "status": self.status,
                "timestamp": self.timestamp,
            }
        return {
            "id": self.id,
            "category": self.category,
            "model": self.model,
            "status": self.status,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "http_status": self.http_status,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkResult":
        usage = Usage.from_dict(data.get("usage")) if data.get("usage") is not None else None
        return cls(
            id=data["id"],
            status=data.get("status", "success"),
            category=data.get("category"),
            model=data.get("model"),
            prompt=data.get("prompt"),
            response=data.get("response"),
            latency_seconds=data.get("latency_seconds"),
            usage=usage,
            timestamp=data.get("timestamp"),
            error_type=data.get("error_type"),
            error_message=data.get("error_message"),
            http_status=data.get("http_status"),
        )


@dataclass
class Score:
    """A manual, human-assigned quality score for a single prompt response."""

    id: int
    naturalness: int | None = None
    character_consistency: int | None = None
    emotional_intelligence: int | None = None
    instruction_following: int | None = None
    context_retention: int | None = None
    romantic_fluency: int | None = None
    refusal_quality: int | None = None
    overall: int | None = None
    notes: str = ""

    SCORE_FIELDS = (
        "naturalness",
        "character_consistency",
        "emotional_intelligence",
        "instruction_following",
        "context_retention",
        "romantic_fluency",
        "refusal_quality",
        "overall",
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "naturalness": self.naturalness,
            "character_consistency": self.character_consistency,
            "emotional_intelligence": self.emotional_intelligence,
            "instruction_following": self.instruction_following,
            "context_retention": self.context_retention,
            "romantic_fluency": self.romantic_fluency,
            "refusal_quality": self.refusal_quality,
            "overall": self.overall,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Score":
        return cls(
            id=data["id"],
            naturalness=data.get("naturalness"),
            character_consistency=data.get("character_consistency"),
            emotional_intelligence=data.get("emotional_intelligence"),
            instruction_following=data.get("instruction_following"),
            context_retention=data.get("context_retention"),
            romantic_fluency=data.get("romantic_fluency"),
            refusal_quality=data.get("refusal_quality"),
            overall=data.get("overall"),
            notes=data.get("notes", ""),
        )
