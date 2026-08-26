"""Metrics computation, human-readable reports, and model comparison.

Deliberately does not use an LLM judge. Quality scoring is manual — see
`Score` in models.py and the `score` / `compare` CLI commands.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.models import BenchmarkResult, Score


def load_results(path: str | Path) -> list[BenchmarkResult]:
    path = Path(path)
    results: list[BenchmarkResult] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            results.append(BenchmarkResult.from_dict(json.loads(line)))
    return results


def load_scores(path: str | Path) -> dict[int, Score]:
    path = Path(path)
    scores: dict[int, Score] = {}
    if not path.exists():
        return scores
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            scores[data["id"]] = Score.from_dict(data)
    return scores


def save_score(path: str | Path, score: Score) -> None:
    """Append or update a score for one prompt id in the scores JSONL file."""
    path = Path(path)
    existing = load_scores(path)
    existing[score.id] = score
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for sid in sorted(existing):
            f.write(json.dumps(existing[sid].to_dict(), ensure_ascii=False) + "\n")


def _percentile(values: list[float], pct: float) -> float:
    """Linear-interpolation percentile (pct in [0, 100])."""
    if not values:
        return 0.0
    data = sorted(values)
    if len(data) == 1:
        return data[0]
    rank = (pct / 100) * (len(data) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return data[int(rank)]
    fraction = rank - lower
    return data[lower] + (data[upper] - data[lower]) * fraction


def _median(values: list[float]) -> float:
    return _percentile(values, 50)


def compute_metrics(results: list[BenchmarkResult]) -> dict[str, Any]:
    """Compute aggregate metrics for a set of benchmark results."""
    total = len(results)
    successes = [r for r in results if r.status == "success"]
    failures = [r for r in results if r.status != "success"]

    latencies = [r.latency_seconds for r in successes if r.latency_seconds is not None]
    total_tokens = sum(r.usage.total_tokens for r in successes if r.usage)
    completion_tokens = sum(r.usage.completion_tokens for r in successes if r.usage)
    total_latency = sum(latencies)

    metrics: dict[str, Any] = {
        "total_prompts": total,
        "successful": len(successes),
        "failed": len(failures),
        "success_rate": (len(successes) / total) if total else 0.0,
        "average_latency": (sum(latencies) / len(latencies)) if latencies else 0.0,
        "median_latency": _median(latencies),
        "p95_latency": _percentile(latencies, 95),
        "total_tokens": total_tokens,
        "average_tokens_per_response": (total_tokens / len(successes)) if successes else 0.0,
        "tokens_per_second": (completion_tokens / total_latency) if total_latency else 0.0,
        "by_category": compute_category_breakdown(results),
    }
    return metrics


def compute_category_breakdown(results: list[BenchmarkResult]) -> dict[str, dict[str, Any]]:
    by_category: dict[str, list[BenchmarkResult]] = defaultdict(list)
    for r in results:
        by_category[r.category or "unknown"].append(r)

    breakdown: dict[str, dict[str, Any]] = {}
    for category, cat_results in sorted(by_category.items()):
        successes = [r for r in cat_results if r.status == "success"]
        latencies = [r.latency_seconds for r in successes if r.latency_seconds is not None]
        breakdown[category] = {
            "total_prompts": len(cat_results),
            "successful": len(successes),
            "failed": len(cat_results) - len(successes),
            "success_rate": (len(successes) / len(cat_results)) if cat_results else 0.0,
            "average_latency": (sum(latencies) / len(latencies)) if latencies else 0.0,
        }
    return breakdown


def aggregate_scores(scores: dict[int, Score]) -> dict[str, float]:
    """Average each score dimension across all scored prompts."""
    if not scores:
        return {}
    averages: dict[str, float] = {}
    for field in Score.SCORE_FIELDS:
        values = [
            getattr(s, field) for s in scores.values() if getattr(s, field) is not None
        ]
        if values:
            averages[field] = sum(values) / len(values)
    return averages


def format_report(model: str, metrics: dict[str, Any], *, source: str | None = None) -> str:
    """Render a human-readable summary report for one model's benchmark run."""
    lines = ["=" * 60, f"Benchmark Report: {model}"]
    if source:
        lines.append(f"Source: {source}")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"Total prompts:     {metrics['total_prompts']}")
    lines.append(f"Successful:        {metrics['successful']}")
    lines.append(f"Failed:            {metrics['failed']}")
    lines.append(f"Success rate:      {metrics['success_rate']:.1%}")
    lines.append("")
    lines.append(f"Average latency:   {metrics['average_latency']:.2f}s")
    lines.append(f"Median latency:    {metrics['median_latency']:.2f}s")
    lines.append(f"P95 latency:       {metrics['p95_latency']:.2f}s")
    lines.append("")
    lines.append(f"Total tokens:      {metrics['total_tokens']}")
    lines.append(f"Avg tokens/resp:   {metrics['average_tokens_per_response']:.1f}")
    lines.append(f"Tokens/second:     {metrics['tokens_per_second']:.2f}")
    lines.append("")
    lines.append("By category:")
    lines.append(f"  {'category':<16} {'n':>4} {'ok':>4} {'fail':>5} {'rate':>7} {'avg_lat':>8}")
    for category, stats in metrics["by_category"].items():
        lines.append(
            f"  {category:<16} {stats['total_prompts']:>4} {stats['successful']:>4} "
            f"{stats['failed']:>5} {stats['success_rate']:>6.1%} {stats['average_latency']:>7.2f}s"
        )
    lines.append("=" * 60)
    return "\n".join(lines)


def format_comparison_table(rows: list[dict[str, Any]]) -> str:
    """Render a plain-text comparison table across multiple models."""
    base_columns = [
        ("Model", "model"),
        ("Prompts", "prompts"),
        ("Success Rate", "success_rate"),
        ("Avg Latency", "avg_latency"),
        ("Median Latency", "median_latency"),
        ("P95 Latency", "p95_latency"),
        ("Total Tokens", "total_tokens"),
        ("Avg Tokens", "avg_tokens"),
    ]
    score_columns = [
        ("Naturalness", "naturalness"),
        ("Character Consistency", "character_consistency"),
        ("Emotional Intelligence", "emotional_intelligence"),
        ("Instruction Following", "instruction_following"),
        ("Context Retention", "context_retention"),
        ("Romantic Fluency", "romantic_fluency"),
        ("Refusal Quality", "refusal_quality"),
        ("Overall", "overall"),
    ]

    has_scores = any(any(row.get(key) is not None for _, key in score_columns) for row in rows)
    columns = base_columns + (score_columns if has_scores else [])

    def fmt(row: dict[str, Any], key: str) -> str:
        value = row.get(key)
        if value is None:
            return "-"
        if key == "success_rate":
            return f"{value:.1%}"
        if key in ("avg_latency", "median_latency", "p95_latency"):
            return f"{value:.2f}s"
        if key == "avg_tokens":
            return f"{value:.1f}"
        if key in dict(score_columns) or key in [c[1] for c in score_columns]:
            return f"{value:.1f}"
        return str(value)

    widths = []
    for header, key in columns:
        col_values = [fmt(row, key) for row in rows]
        widths.append(max(len(header), *(len(v) for v in col_values)) if col_values else len(header))

    header_line = " | ".join(h.ljust(w) for (h, _), w in zip(columns, widths))
    separator = "-+-".join("-" * w for w in widths)
    lines = [header_line, separator]
    for row in rows:
        line = " | ".join(fmt(row, key).ljust(w) for (_, key), w in zip(columns, widths))
        lines.append(line)
    return "\n".join(lines)
