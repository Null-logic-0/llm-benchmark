"""Command-line interface for the benchmark runner.

All actual logic lives in benchmark.py / scoring.py / client.py — this
module only parses arguments, wires things together, and prints output.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from src.benchmark import BenchmarkRunner, load_prompts
from src.client import APIClientError, OpenAICompatibleClient
from src.models import RunConfig, Score
from src.scoring import (
    aggregate_scores,
    compute_metrics,
    format_comparison_table,
    format_report,
    load_results,
    load_scores,
    save_score,
)

DEFAULT_API_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_PROMPTS_PATH = "prompts/benchmark.jsonl"


def _load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ.

    Minimal, dependency-free .env support. Existing environment variables
    always take precedence over the file.
    """
    dotenv_path = Path(path)
    if not dotenv_path.exists():
        return
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _slugify_model(model: str) -> str:
    return model.replace("/", "-").replace(":", "-")


def _scores_path_for(results_path: str | Path) -> Path:
    results_path = Path(results_path)
    name = results_path.name
    if name.endswith(".jsonl"):
        name = name[: -len(".jsonl")]
    return results_path.with_name(f"{name}.scores.jsonl")


def cmd_run(args: argparse.Namespace) -> int:
    model = args.model or os.environ.get("HF_MODEL")
    if not model:
        print("Error: no model specified. Use --model or set HF_MODEL.", file=sys.stderr)
        return 1

    api_url = args.api_url or os.environ.get("HF_API_URL", DEFAULT_API_URL)
    api_key = os.environ.get("HF_TOKEN")
    if not api_key:
        print("Error: HF_TOKEN is not set. Export it or add it to .env.", file=sys.stderr)
        return 1

    if args.stream:
        print("Error: --stream is not supported yet; run without it.", file=sys.stderr)
        return 1

    prompts_path = Path(args.prompts)
    if not prompts_path.exists():
        print(f"Error: prompts file not found: {prompts_path}", file=sys.stderr)
        return 1

    prompts = load_prompts(prompts_path, start=args.start, end=args.end)
    if not prompts:
        print("No prompts matched the given range.", file=sys.stderr)
        return 1

    output_path = Path(args.output) if args.output else Path("results") / f"{_slugify_model(model)}.jsonl"

    config = RunConfig(
        model=model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        stream=False,
        delay_seconds=args.delay,
        max_retries=args.retries,
        timeout=args.timeout,
    )
    client = OpenAICompatibleClient(
        api_url=api_url,
        api_key=api_key,
        timeout=config.timeout,
        max_retries=config.max_retries,
        backoff_base=config.backoff_base,
    )
    runner = BenchmarkRunner(client, config)

    print(f"Running {len(prompts)} prompt(s) against {model}")
    print(f"Writing results to {output_path}")

    successful = 0
    failed = 0
    for i, result in enumerate(runner.run(prompts, output_path), start=1):
        if result.status == "success":
            successful += 1
            print(f"[{i}/{len(prompts)}] id={result.id} ok  latency={result.latency_seconds:.2f}s")
        else:
            failed += 1
            print(f"[{i}/{len(prompts)}] id={result.id} FAILED  {result.error_type}: {result.error_message}")

    print(f"\nDone. {successful} succeeded, {failed} failed. Results: {output_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    results_path = Path(args.results_path)
    if not results_path.exists():
        print(f"Error: results file not found: {results_path}", file=sys.stderr)
        return 1
    results = load_results(results_path)
    if not results:
        print("No results found in file.", file=sys.stderr)
        return 1
    model = next((r.model for r in results if r.model), "unknown")
    metrics = compute_metrics(results)
    print(format_report(model, metrics, source=str(results_path)))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    results_path = Path(args.results_path)
    if not results_path.exists():
        print(f"Error: results file not found: {results_path}", file=sys.stderr)
        return 1

    scores_path = Path(args.scores) if args.scores else _scores_path_for(results_path)
    results = [r for r in load_results(results_path) if r.status == "success"]
    if not results:
        print("No successful results to score.", file=sys.stderr)
        return 1

    existing = load_scores(scores_path)
    print(f"Scoring {results_path} -> {scores_path}")
    print("For each prompt: enter 1-5 for each dimension, blank to skip a field,")
    print("'s' to skip the whole prompt, 'q' to stop.\n")

    fields = [
        ("naturalness", "Naturalness"),
        ("character_consistency", "Character consistency"),
        ("emotional_intelligence", "Emotional intelligence"),
        ("instruction_following", "Instruction following"),
        ("context_retention", "Context retention"),
        ("romantic_fluency", "Romantic fluency"),
        ("refusal_quality", "Refusal quality"),
        ("overall", "Overall"),
    ]

    for result in results:
        if result.id in existing and not args.rescore:
            continue

        print("-" * 60)
        print(f"[{result.id}] category={result.category}")
        print(f"Prompt: {result.prompt}")
        print(f"Response: {result.response}")
        print()

        values: dict[str, int | None] = {}
        skip_prompt = False
        for key, label in fields:
            while True:
                raw = input(f"{label} (1-5, blank=skip, s=skip prompt, q=quit): ").strip()
                if raw.lower() == "q":
                    print("Stopping.")
                    return 0
                if raw.lower() == "s":
                    skip_prompt = True
                    break
                if raw == "":
                    values[key] = None
                    break
                if raw.isdigit() and 1 <= int(raw) <= 5:
                    values[key] = int(raw)
                    break
                print("Please enter a number 1-5, blank, 's', or 'q'.")
            if skip_prompt:
                break

        if skip_prompt:
            continue

        notes = input("Notes (optional): ").strip()
        score = Score(id=result.id, notes=notes, **values)
        save_score(scores_path, score)
        print(f"Saved score for id={result.id}\n")

    print(f"\nDone. Scores saved to {scores_path}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    rows = []
    for results_path_str in args.results_paths:
        results_path = Path(results_path_str)
        if not results_path.exists():
            print(f"Error: results file not found: {results_path}", file=sys.stderr)
            return 1
        results = load_results(results_path)
        metrics = compute_metrics(results)
        model = next((r.model for r in results if r.model), results_path.stem)

        row: dict[str, object] = {
            "model": model,
            "prompts": metrics["total_prompts"],
            "success_rate": metrics["success_rate"],
            "avg_latency": metrics["average_latency"],
            "median_latency": metrics["median_latency"],
            "p95_latency": metrics["p95_latency"],
            "total_tokens": metrics["total_tokens"],
            "avg_tokens": metrics["average_tokens_per_response"],
        }

        scores_path = _scores_path_for(results_path)
        scores = load_scores(scores_path)
        if scores:
            row.update(aggregate_scores(scores))

        rows.append(row)

    print(format_comparison_table(rows))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="LLM benchmark runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the benchmark against a model")
    run_parser.add_argument("--prompts", default=DEFAULT_PROMPTS_PATH, help="Path to the prompts JSONL file")
    run_parser.add_argument("--model", default=None, help="Model id (overrides HF_MODEL)")
    run_parser.add_argument("--api-url", default=None, help="API endpoint (overrides HF_API_URL)")
    run_parser.add_argument("--output", default=None, help="Path to write results JSONL")
    run_parser.add_argument("--start", type=int, default=None, help="First prompt id to run (inclusive)")
    run_parser.add_argument("--end", type=int, default=None, help="Last prompt id to run (inclusive)")
    run_parser.add_argument("--temperature", type=float, default=0.8)
    run_parser.add_argument("--top-p", type=float, default=0.9, dest="top_p")
    run_parser.add_argument("--max-tokens", type=int, default=500, dest="max_tokens")
    run_parser.add_argument("--stream", action="store_true", help="Not yet supported")
    run_parser.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between requests")
    run_parser.add_argument("--retries", type=int, default=3, help="Max retries for transient errors")
    run_parser.add_argument("--timeout", type=float, default=60.0, help="Per-request timeout in seconds")
    run_parser.set_defaults(func=cmd_run)

    report_parser = subparsers.add_parser("report", help="Print a summary report for a results file")
    report_parser.add_argument("results_path")
    report_parser.set_defaults(func=cmd_report)

    score_parser = subparsers.add_parser("score", help="Interactively score responses in a results file")
    score_parser.add_argument("results_path")
    score_parser.add_argument("--scores", default=None, help="Path to write scores JSONL (default: <results>.scores.jsonl)")
    score_parser.add_argument("--rescore", action="store_true", help="Re-score prompts that already have a score")
    score_parser.set_defaults(func=cmd_score)

    compare_parser = subparsers.add_parser("compare", help="Compare multiple results files")
    compare_parser.add_argument("results_paths", nargs="+")
    compare_parser.set_defaults(func=cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except APIClientError as exc:
        print(f"API error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
