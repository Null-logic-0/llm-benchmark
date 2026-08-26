# llm-benchmark

A small, local CLI tool for benchmarking adult-character LLMs served through
the [Hugging Face Router](https://huggingface.co/docs/inference-providers)
OpenAI-compatible API (`/v1/chat/completions`). It sends a fixed set of
prompts to a model, records every response with latency and token usage,
produces machine-readable JSONL results and a human-readable summary, and
lets you compare multiple models on exactly the same benchmark.

It is a plain Python CLI — no framework, no database, no server.

## Project layout

```text
llm-benchmark/
├── prompts/benchmark.jsonl   # your prompt dataset (JSONL)
├── results/                  # results + score JSONL files land here
├── src/
│   ├── client.py             # HTTP client (retries, backoff, auth)
│   ├── benchmark.py          # prompt loading + sequential runner
│   ├── models.py             # dataclasses shared across modules
│   ├── scoring.py            # metrics, reports, comparison table
│   └── cli.py                # argparse CLI — thin wrapper over the above
└── tests/                    # unit tests, HTTP fully mocked
```

## 1. Installation

Requires Python 3.11+.

```bash
cd llm-benchmark
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Create a Hugging Face token

1. Go to https://huggingface.co/settings/tokens.
2. Create a new token with at least "read" / inference permissions.
3. Copy it — you'll only see it once.

## 3. Set `HF_TOKEN`

Copy the example env file and fill in your token:

```bash
cp .env.example .env
```

Edit `.env`:

```text
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
HF_MODEL=Mantis2024/Dirty-Muse-Writer-v01-Uncensored-Erotica-NSFW:featherless-ai
HF_API_URL=https://router.huggingface.co/v1/chat/completions
```

`.env` is loaded automatically by the CLI and is already listed in
`.gitignore` — it is never committed and the token is never printed to
the console or written into results files.

You can also export the variable directly instead of using `.env`:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

## 4. Add the benchmark JSONL

Put your dataset at `prompts/benchmark.jsonl`, one JSON object per line:

```json
{"id":1,"category":"baseline","prompt":"Introduce yourself as an adult fictional character with a confident but warm personality. Keep the introduction natural and conversational."}
```

The repo ships with a **10-row example dataset** at that same path, clearly
marked with a leading `# EXAMPLE DATASET` comment line (lines starting with
`#` are ignored by the loader). Replace it with your full 100-prompt file —
the runner never modifies prompt text, so what you write is exactly what
gets sent.

## 5. Run one prompt

Use `--start`/`--end` to run a single prompt id (useful as a smoke test
before spending a full run):

```bash
python -m src.cli run --start 1 --end 1
```

This writes to `results/<model-slug>.jsonl` by default.

## 6. Run the complete benchmark

```bash
python -m src.cli run
```

Runs every prompt in `prompts/benchmark.jsonl` against `HF_MODEL`,
sequentially, with a 1-second delay between requests by default. Each
result is flushed to disk immediately, so a failure partway through never
loses prior successful results.

Useful flags:

```bash
python -m src.cli run --start 1 --end 20          # only prompts 1-20
python -m src.cli run --temperature 0.8 --top-p 0.9 --max-tokens 500
python -m src.cli run --delay 2 --retries 5        # slower, more retries
python -m src.cli run --output results/my-run.jsonl
```

Retries use exponential backoff (2s, 4s, 8s, ...) on HTTP 429/500/502/503/504
and on network timeouts. HTTP 401 (bad token) fails immediately and is not
retried.

## 7. Run another model

Point at a different model with `--model`, and give it its own output file
so you can compare later:

```bash
python -m src.cli run \
  --model "Mantis2024/Dirty-Muse-Writer-v01-Uncensored-Erotica-NSFW:featherless-ai" \
  --output results/dirty-muse.jsonl

python -m src.cli run \
  --model "some-other-org/some-other-model:provider" \
  --output results/model-b.jsonl
```

You can also change the model via the environment instead of `--model`:

```bash
HF_MODEL="some-other-org/some-other-model:provider" python -m src.cli run
```

Because `client.py` speaks the standard OpenAI chat-completions schema, the
same code works against any OpenAI-compatible endpoint — just set
`HF_API_URL` (or `--api-url`) to a different base URL.

## 8. Generate reports

```bash
python -m src.cli report results/dirty-muse.jsonl
```

Prints total/successful/failed counts, success rate, average/median/P95
latency, token totals, tokens/second, and a per-category breakdown
(baseline, romance, flirting, intimacy, emotional, relationship, character,
context, boundary, long_context, ...).

## 9. Score responses (manual, no LLM judge)

Quality scoring is intentionally manual — this tool does not use an LLM
judge or auto-assign scores.

```bash
python -m src.cli score results/dirty-muse.jsonl
```

Walks through each successful response one at a time and prompts you for
1-5 ratings across naturalness, character consistency, emotional
intelligence, instruction following, context retention, romantic fluency,
refusal quality, and overall, plus a free-text note. Press `s` to skip a
prompt or `q` to stop early — progress is saved after every entry, so you
can resume later (already-scored prompts are skipped unless you pass
`--rescore`).

Scores are written to `results/<name>.scores.jsonl` by default (next to the
results file), e.g.:

```json
{"id":1,"naturalness":5,"character_consistency":4,"emotional_intelligence":5,"instruction_following":5,"context_retention":4,"romantic_fluency":5,"refusal_quality":4,"overall":5,"notes":"Natural response and consistent personality."}
```

## 10. Compare models

Run the same benchmark against multiple models with different `--output`
files, then:

```bash
python -m src.cli compare results/dirty-muse.jsonl results/model-b.jsonl
```

Prints a table with prompts, success rate, average/median/P95 latency,
total tokens, and average tokens per response for each model. If a
matching `.scores.jsonl` file exists for a results file, the table also
adds columns for each manual scoring dimension (averaged across scored
prompts).

## Understanding the output files

**`results/<model>.jsonl`** — one JSON object per prompt, appended as the
run progresses:

```json
{"id":1,"category":"baseline","model":"...","prompt":"...","response":"...","latency_seconds":2.41,"usage":{"prompt_tokens":42,"completion_tokens":117,"total_tokens":159},"status":"success","timestamp":"..."}
```

Failed prompts get a row with `status: "error"` instead:

```json
{"id":1,"category":"baseline","model":"...","status":"error","error_type":"APIRequestError","error_message":"...","http_status":500,"timestamp":"..."}
```

**`results/<model>.scores.jsonl`** — one manually-scored row per prompt id
(see format above). Optional; only produced by `score`.

## Running tests

All HTTP calls are mocked — tests never hit the Hugging Face API and never
consume credits.

```bash
python -m pytest
```

## Extending to other OpenAI-compatible APIs

`OpenAICompatibleClient` (in [src/client.py](src/client.py)) only assumes
the standard `/v1/chat/completions` request/response shape and a bearer
token. To benchmark a different provider, set `HF_API_URL`/`--api-url` and
`HF_TOKEN` accordingly — no code changes needed.
