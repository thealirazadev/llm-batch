"""The two batch APIs behind one small interface: submit, find a lost submission, check."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import anthropic
import openai
from anthropic.types.messages import batch_create_params

from llm_batch.requests import InputError, Request
from llm_batch.store import Kind, Outcome

TAG_KEY = "llm_batch_tag"


class SubmitRejected(Exception):
    """The provider refused the batch outright (a 4xx), so it certainly does not exist."""

    def __init__(self, message: str, files: Sequence[str] = (), status: int = 400) -> None:
        super().__init__(message)
        self.files = tuple(files)  # uploads made for the batch, now of no use
        # A rate limit refuses the call before any work is done, and clears with time: the
        # requests are fine and should go out on a later pass rather than end the run.
        self.retry_later = status == 429


def new_tag() -> str:
    """A batch tag that carries its creation time, so a search for it knows when to stop."""
    return f"{int(time.time())}-{uuid.uuid4().hex[:16]}"


@dataclass(frozen=True)
class Settled:
    """A finished batch: one outcome per request it reported, and what the rest get."""

    outcomes: dict[str, Outcome]
    unreported: Outcome = field(
        default_factory=lambda: Outcome("retry", error="missing from the batch results")
    )
    # The whole batch was refused because it would pass the provider's queued-token limit.
    over_token_limit: bool = False
    # Files stored with the provider for this batch, safe to delete once the outcomes are saved.
    files: tuple[str, ...] = ()


class Provider(Protocol):
    name: str
    max_requests: int
    max_bytes: int
    # True when find() can prove a reserved batch was never created, so it is safe to resend.
    finds_lost_batches: bool
    # True when one batch may only hold requests for a single model.
    one_model_per_batch: bool
    # True when the provider limits the input tokens queued per model across all batches.
    limits_queued_tokens: bool

    def validate(self, requests: list[Request]) -> None: ...
    def submit(self, requests: list[Request], tag: str) -> str: ...
    def find(self, tag: str) -> str | None: ...
    def uploads(self, tag: str) -> list[str]:
        """Files uploaded for a tagged batch that was never created, to delete on release."""
        ...

    def check(self, batch_id: str) -> Settled | None: ...
    def delete(self, file_ids: Sequence[str]) -> list[str]:
        """Delete stored files; returns the ones that could not be deleted."""
        ...


# Errors that will happen again on resend. Everything else (rate limits, overload, server
# errors, expiry) is retried until the attempt limit.
ANTHROPIC_PERMANENT = {
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "not_found_error",
    "billing_error",
}


class AnthropicBatches:
    name = "anthropic"
    max_requests = 100_000
    max_bytes = 250 * 1024 * 1024  # documented cap is 256 MB
    finds_lost_batches = False  # batches carry no metadata to search by
    one_model_per_batch = False
    limits_queued_tokens = False

    def __init__(self, client: anthropic.Anthropic) -> None:
        self.client = client

    def validate(self, requests: list[Request]) -> None:
        # The client only notices missing credentials when a call is made, which for a new job
        # is the create, after its requests were marked as sent.
        client = self.client
        if client.api_key is None and client.auth_token is None and client.credentials is None:
            raise InputError("no Anthropic credentials: set ANTHROPIC_API_KEY")
        for r in requests:
            if not isinstance(r.params.get("max_tokens"), int):
                raise InputError(f"request '{r.id}': Anthropic needs an integer 'max_tokens'")
            if not isinstance(r.params.get("messages"), list):
                raise InputError(f"request '{r.id}': Anthropic needs a 'messages' list")

    def submit(self, requests: list[Request], tag: str) -> str:
        # No SDK retries on create: a retried timeout can leave two paid batches behind.
        client = self.client.with_options(max_retries=0)
        try:
            batch = client.messages.batches.create(
                requests=[
                    cast(batch_create_params.Request, {"custom_id": r.id, "params": r.params})
                    for r in requests
                ]
            )
        except anthropic.APIStatusError as exc:
            if exc.status_code < 500:
                raise SubmitRejected(str(exc), status=exc.status_code) from exc
            raise
        return batch.id

    def find(self, tag: str) -> str | None:
        return None

    def uploads(self, tag: str) -> list[str]:
        return []  # requests go inline with the create call

    def delete(self, file_ids: Sequence[str]) -> list[str]:
        return []  # results come back inline, so a batch never stores files

    def check(self, batch_id: str) -> Settled | None:
        if self.client.messages.batches.retrieve(batch_id).processing_status != "ended":
            return None
        outcomes: dict[str, Outcome] = {}
        for entry in self.client.messages.batches.results(batch_id):
            result = entry.result
            if result.type == "succeeded":
                outcome = Outcome("succeeded", response=result.message.model_dump(mode="json"))
            elif result.type == "errored":
                error = result.error.error
                kind: Kind = "failed" if error.type in ANTHROPIC_PERMANENT else "retry"
                outcome = Outcome(kind, error=f"{error.type}: {error.message}")
            else:
                outcome = Outcome("retry", error=f"request {result.type}")
            outcomes[entry.custom_id] = outcome
        return Settled(outcomes)


OPENAI_RUNNING = {"validating", "in_progress", "finalizing", "cancelling"}


class OpenAIBatches:
    name = "openai"
    max_requests = 50_000
    max_bytes = 190 * 1024 * 1024  # documented cap is 200 MB per input file
    finds_lost_batches = True  # each batch is tagged in its metadata
    one_model_per_batch = True  # a file naming two models fails validation as a whole
    limits_queued_tokens = True  # the org's "enqueued tokens" limit, per model

    def __init__(self, client: openai.OpenAI) -> None:
        self.client = client

    def validate(self, requests: list[Request]) -> None:
        endpoints = {_endpoint(r) for r in requests}
        if len(endpoints) > 1:
            raise InputError(
                "requests mix chat completions ('messages') and responses ('input'); "
                "one job uses one endpoint"
            )

    def submit(self, requests: list[Request], tag: str) -> str:
        endpoint = _endpoint(requests[0])
        # Written the way chunks() measured it (compact, raw UTF-8): escaped non-Latin text
        # would double or triple a file sized to just fit under the cap.
        lines = "".join(
            json.dumps(
                {"custom_id": r.id, "method": "POST", "url": endpoint, "body": r.params},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
            for r in requests
        )
        try:
            upload = self.client.files.create(
                file=(f"{tag}.jsonl", lines.encode(), "application/jsonl"), purpose="batch"
            )
        except openai.APIStatusError as exc:
            # A refused upload (a bad key, a file OpenAI will not take) means no batch was made.
            if exc.status_code < 500:
                raise SubmitRejected(str(exc), status=exc.status_code) from exc
            raise
        try:
            batch = self.client.with_options(max_retries=0).batches.create(
                input_file_id=upload.id,
                endpoint=endpoint,  # type: ignore[arg-type]
                completion_window="24h",
                metadata={TAG_KEY: tag},
            )
        except openai.APIStatusError as exc:
            if exc.status_code < 500:
                raise SubmitRejected(str(exc), [upload.id], exc.status_code) from exc
            raise
        return batch.id

    def find(self, tag: str) -> str | None:
        # Newest first; anything created over an hour before the reservation cannot be it.
        since = int(tag.split("-", 1)[0]) - 3600
        for batch in self.client.batches.list(limit=100):
            if (batch.metadata or {}).get(TAG_KEY) == tag:
                return batch.id
            if batch.created_at < since:
                break
        return None

    def uploads(self, tag: str) -> list[str]:
        # The upload is named after the tag. A create that failed with a 5xx or a dropped
        # connection after it left the file behind, which nothing else would ever delete.
        since = int(tag.split("-", 1)[0]) - 3600
        found: list[str] = []
        try:
            for upload in self.client.files.list(purpose="batch", order="desc", limit=100):
                if upload.created_at < since:
                    break
                if upload.filename == f"{tag}.jsonl":
                    found.append(upload.id)
        except openai.APIError:
            pass  # cleanup only: the requests are already released, so the run goes on
        return found

    def check(self, batch_id: str) -> Settled | None:
        batch = self.client.batches.retrieve(batch_id)
        if batch.status in OPENAI_RUNNING:
            return None
        files = tuple(
            f for f in (batch.input_file_id, batch.output_file_id, batch.error_file_id) if f
        )
        if batch.status == "failed":
            errors = batch.errors.data if batch.errors and batch.errors.data else []
            first = errors[0] if errors else None
            reason = first.message if first and first.message else "no reason given"
            # The org's enqueued-token limit clears as other batches finish, and a smaller
            # batch may fit under it.
            over = bool(first and first.code == "token_limit_exceeded")
            kind: Kind = "retry" if over else "failed"
            return Settled({}, Outcome(kind, error=f"batch rejected: {reason}"), over, files)
        outcomes: dict[str, Outcome] = {}
        for file_id in (batch.output_file_id, batch.error_file_id):
            if file_id:
                # Streamed line by line: a 50,000-request output file runs to hundreds of MB,
                # and reading it whole held it in memory two or three times over.
                with self.client.files.with_streaming_response.content(file_id) as content:
                    for line in content.iter_lines():
                        if line.strip():
                            data = json.loads(line)
                            outcomes[data["custom_id"]] = _openai_outcome(data)
        return Settled(outcomes, files=files)

    def delete(self, file_ids: Sequence[str]) -> list[str]:
        kept: list[str] = []
        for file_id in file_ids:
            try:
                self.client.files.delete(file_id)
            except openai.NotFoundError:
                pass  # already gone
            except openai.APIError:
                kept.append(file_id)
        return kept


def _endpoint(request: Request) -> str:
    return "/v1/responses" if "input" in request.params else "/v1/chat/completions"


def _openai_outcome(line: dict[str, Any]) -> Outcome:
    response = line.get("response") or {}
    status = response.get("status_code")
    body = response.get("body")
    if status == 200:
        return Outcome("succeeded", response=body)
    error = line.get("error") or (body or {}).get("error") or {}
    message = error.get("message") or f"HTTP {status}"
    code = error.get("code")
    label = f"{code}: {message}" if code else message
    # A client error other than timeout, conflict or rate limit will fail the same way again.
    permanent = isinstance(status, int) and 400 <= status < 500 and status not in (408, 409, 429)
    return Outcome("failed" if permanent else "retry", error=label)
