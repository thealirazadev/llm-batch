# Design decisions

## 1. The state file is the job

All state is in one SQLite file: each request's body digest, status, attempt count, the batch
it is waiting in, and its result. There is no daemon and no in-memory queue, so the same command
serves as start, resume and collect, and a cron entry is enough to drive a job to completion.
Each status change commits on its own before the next provider call.

## 2. Reserve, then create, then record

Creating a batch is the one call that costs money and cannot be safely repeated: a timeout
after the provider accepted it leaves a paid batch behind, and a retry creates a second. So the
requests are first marked `submitting` under a fresh tag, then the batch is created with the
SDK's own retries switched off, then the batch id is recorded. A run that finds `submitting`
rows looks for the tagged batch before doing anything else. A 4xx on create proves no batch
exists, so those requests are released straight away; a 5xx or a dropped connection does not.

## 3. Lost batches are found on OpenAI and confirmed by hand on Anthropic

OpenAI batches take metadata, so the tag goes there and a search of recent batches finds a
batch whose id was never recorded. The tag starts with its creation time, so the search stops
at batches more than an hour older. Anthropic batches carry no metadata, and matching by count
or time could adopt the wrong batch, so the run stops with a message instead of guessing.
Resending is one flag away once a person has checked.

## 4. Retry by request, not by batch

A batch that comes back with some failures is not resent whole. Each request is classified on
its own result: errors that a resend can fix go back to `pending` and leave in the next batch
with other retries; errors that would repeat are final. A request a finished batch says nothing
about is retried, since "no result" is never an answer. The attempt cap applies per request.

## 5. Pass request and response bodies through

The tool does not define its own request or response format. `params` is the provider's body
and `response` is the provider's body, so every feature of either API (tools, structured
output, prompt caching, the Responses API) works without changes here, and the output can be
parsed with the same code as a live call. The cost is that a job is tied to one provider.

## 6. One input file per state file

Results are keyed by request id, so a request whose body changed after it was sent would get an
answer to a question it no longer asks. Each body is stored as a digest; a changed body or a
missing request is refused. Appending requests is allowed, because it cannot invalidate anything
already sent.

## 7. One run at a time, by an OS lock

Two runs on one state file would each see the other's reserved requests as an interrupted
submission, release them and send them again. A run therefore takes an exclusive lock on a file
next to the state file and gives up at once (exit 3) if another run holds it. An OS lock rather
than a row in the database, because the OS drops it when the process dies, so a crashed run
never leaves the job locked. Reading counts with `status` takes no lock.
