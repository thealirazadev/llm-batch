# Changelog

## 0.1.0

- `llm-batch run`: submit a JSONL of requests to the Anthropic Message Batches API or the OpenAI
  Batch API (Chat Completions or Responses), resume from a SQLite state file, retry only the
  requests worth retrying, and write results in input order.
- `llm-batch status`: request counts and token usage for a job.
- Interrupted batch creation is recovered without paying twice: found by tag on OpenAI, and
  confirmed by hand with `--resubmit-unknown` on Anthropic.
