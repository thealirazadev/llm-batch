# Changelog

## Unreleased

- The upload behind an OpenAI batch whose creation failed with a 5xx or a dropped connection
  is deleted once the next run finds no such batch and releases its requests (unless
  `--keep-files`). Before, that input file, up to 190 MB, stayed in the organization's storage.
- `run` refuses an `--out` that is the input file or the state file; once the job finished,
  the results replaced it, which lost the input or the whole job. A `--state` (for `run` or
  `status`) that is not a SQLite file is reported as exit 2 instead of a traceback, and a
  `--poll-seconds` of `nan` or `inf` is refused instead of crashing the first wait.
- A batch creation refused with 429 (rate limited) leaves its requests queued for the next
  pass: a `--wait` run keeps polling and a single pass exits 3, after a warning. Before, it
  ended the run with exit 2 as if the input were bad. An OpenAI upload made for that batch is
  deleted as for any refused batch.
- An OpenAI batch file upload refused with a 4xx (a wrong API key, a file OpenAI will not
  take) releases its requests and exits 2, like a refused create. Before, it exited 4 as if
  OpenAI had not answered, and left the requests reserved for the next run to look up.
- OpenAI batch input, output and error files are deleted once the batch's results are saved
  in the state file, and so is the upload behind a refused batch. Pass `--keep-files` to keep
  them. Before, every file stayed in the organization's storage.
- OpenAI jobs keep at most `--max-queued-tokens` (default 1,000,000, `0` for no cap) estimated
  input tokens queued per model, sizing batches to fit and sending the rest as earlier
  batches finish. A batch refused for OpenAI's enqueued-token limit is split in half without
  counting an attempt, instead of being resent whole until `--max-attempts` ran out. Jobs on
  high usage tiers that relied on sending everything at once can pass a higher value or `0`.
- A run with no API key exits 2 with a message before anything is reserved. On Anthropic it
  crashed at the first create, and the next run then stopped as if a batch had been lost.
- `status` counts Anthropic prompt cache writes and reads as input tokens; it reported only
  the uncached part.
- `NaN` and `Infinity` in a request body are refused as bad input. They are not JSON, and the
  SDK refused to send them only after the request was reserved, so the next run stopped as if
  a batch had been lost.
- OpenAI jobs that name more than one model send one batch per model. OpenAI fails a whole
  batch whose file mixes models, which failed every request in it for good.
- A run takes an exclusive lock on the job, so overlapping runs (cron) cannot send the same
  requests twice; the second exits 3.
- A request too large for any batch is refused before the state file or any batch is created.
- OpenAI batch files are written as compact UTF-8, the way they are measured, so non-Latin
  text no longer pushes a file over the 200 MB cap.

## 0.1.0

- `llm-batch run`: submit a JSONL of requests to the Anthropic Message Batches API or the OpenAI
  Batch API (Chat Completions or Responses), resume from a SQLite state file, retry only the
  requests worth retrying, and write results in input order.
- `llm-batch status`: request counts and token usage for a job.
- Interrupted batch creation is recovered without paying twice: found by tag on OpenAI, and
  confirmed by hand with `--resubmit-unknown` on Anthropic.
