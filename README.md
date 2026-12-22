# llm-batch

Run a JSONL file of model requests through the OpenAI or Anthropic batch API, at half the price
of live calls, without babysitting it. The job lives in one SQLite file: rerun the same command
and it picks up where it stopped, collects finished batches, resends what is worth resending,
and writes the results in input order once every request has an answer.

```bash
pip install git+https://github.com/thealirazadev/llm-batch
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY with --provider openai

llm-batch run examples/reviews.jsonl --provider anthropic \
    --state reviews.db --out reviews.results.jsonl --wait
```

Each input line is an id and the provider's own request body, passed through unchanged:

```json
{"id": "review-1", "params": {"model": "claude-haiku-5-5", "max_tokens": 256, "messages": [...]}}
```

For OpenAI, `params` is a Chat Completions body (`messages`) or a Responses body (`input`); one
job uses one of the two. Each output line (for example, below) is the id, `succeeded` or `failed`, and the provider's
own response body or the reason it failed:

```json
{"id": "review-1", "status": "succeeded", "response": {"content": [{"type": "text", "text": "mixed"}], "usage": {...}}}
{"id": "review-2", "status": "failed", "error": "invalid_request_error: max_tokens: ..."}
```

## What it handles

- **Stopping and starting.** Without `--wait`, `run` does one pass and exits 3 while batches
  are still out, so it can run from cron. With `--wait` it polls every `--poll-seconds` (60).
  Killing it at any point loses nothing: every status change is committed before the next call.
- **Retries that are worth it.** Rate limits, overload, server errors, expired and canceled
  requests, and requests missing from a batch's results go out again in a new batch holding only
  those requests, up to `--max-attempts` (3). Errors that would repeat (an invalid request, a
  4xx other than 408, 409 and 429) fail at once. A batch creation that is rate limited (429)
  is not an error either: its requests wait for the next pass.
- **Never paying twice.** Creating a batch is not idempotent, so the SDKs' automatic retries are
  off for that one call, and requests are marked as being sent before the call is made. If a run
  dies in between, the next run looks for the batch: OpenAI batches carry a tag in their
  metadata and are found and adopted. Anthropic batches have nothing to search by, so the run
  stops and asks you to check the console, then rerun with `--resubmit-unknown`.
- **Overlapping runs.** A run holds a lock on the job (an OS lock on `<state>.lock`, released
  even if the process dies), so a cron run that starts while another is still going exits 3
  without sending anything. `status` does not take the lock.
- **Provider limits.** Requests are split into batches under each provider's request and size
  caps (Anthropic 100,000 requests or 256 MB, OpenAI 50,000 or 200 MB), with some headroom.
  OpenAI takes one model per batch, so an OpenAI job that names several models sends one batch
  per model. A request too large for any batch is refused before anything is sent.
- **OpenAI's queued-token limit.** OpenAI refuses a whole batch when the input tokens queued
  for one model across all your batches would pass your organization's "enqueued tokens"
  limit, which is low on the smaller usage tiers. So an OpenAI job keeps at most
  `--max-queued-tokens` (1,000,000 by default) estimated input tokens queued per model:
  batches are sized to fit, and the rest go out as earlier batches finish. The estimate is one
  token per three bytes of request body, which is above the real count for text (images
  count by their encoded size, far above their real cost). Set it to the limit shown on your
  OpenAI limits page, or `0` for no cap. If OpenAI still refuses a batch for this reason, the
  job halves its budget for that model (kept in the state file) and sends the batch again in
  smaller pieces without counting an attempt; a batch of one request that is refused counts
  as an attempt, so a limit that never clears ends in failure rather than a loop.
- **OpenAI file storage.** An OpenAI batch is sent as an uploaded file, and its results come
  back as files, all kept in your organization's storage until deleted. Once a batch's results
  are saved in the state file, the run deletes its input, output and error files (and the
  upload behind a batch OpenAI refused to create, or whose creation failed and was never
  found). **Pass `--keep-files` to keep them**, for
  example to inspect them in the dashboard. A file that cannot be deleted is reported as a
  warning and does not fail the job; the results are already saved.
- **Edited inputs.** A state file belongs to one input: a request whose body changed, or one
  that disappeared, is an error, because its result belongs to the old body. New requests
  appended to the file are picked up on the next run.
- **Bad input.** The file is checked line by line before anything is sent: valid JSON (no
  `NaN` or `Infinity`), ids of 1 to 64 letters, digits, `_` or `-` (Anthropic's rule, applied
  to both so a file works with either), no duplicates, a model, no streaming, and `max_tokens`
  and `messages` for Anthropic.

`llm-batch status --state reviews.db` prints the request counts and the input and output tokens
of the requests that succeeded. Input includes tokens written to and read from the prompt cache.

Exit codes: 0 done and all succeeded, 1 done with failures, 2 bad input or a refused batch,
3 still running (or another run holds the job), 4 the provider did not answer (rerun to continue).

## Development

```bash
uv sync
uv run pytest        # 82 tests, 100% coverage
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

The tests drive the real `anthropic` and `openai` SDKs against in-memory fakes of both batch
APIs (`tests/fakes.py`), so request and response shapes go through the SDKs' own parsing. They
have not been run against the live APIs in this repository's CI, which has no keys.

Design notes are in [docs/decisions.md](docs/decisions.md).
