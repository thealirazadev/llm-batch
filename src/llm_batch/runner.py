"""One pass over a job: recover interrupted submissions, collect finished batches, send the rest.

Each pass is safe to repeat. A crash between reserving requests and recording the provider's
batch id is the one place work could be paid for twice, so that gap is closed explicitly.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

from llm_batch.providers import Provider, SubmitRejected, new_tag
from llm_batch.requests import Request, chunks, estimated_tokens
from llm_batch.store import Store


class LostBatchError(RuntimeError):
    """A submission was interrupted and the provider cannot say whether the batch exists."""


def step(
    store: Store,
    provider: Provider,
    max_attempts: int,
    resubmit_unknown: bool = False,
    max_queued_tokens: int | None = None,
    delete_files: bool = True,
    on_undeleted: Callable[[list[str]], None] = lambda file_ids: None,
    on_deferred: Callable[[str], None] = lambda reason: None,
) -> None:
    """One pass. ``max_queued_tokens`` caps the estimated input tokens this job keeps queued
    per model, where the provider limits them (None for no cap). With ``delete_files``, files a
    batch stored with the provider are deleted once its outcomes are committed; any that could
    not be are passed to ``on_undeleted``. A batch creation the provider rate-limits stops this
    pass's submissions; its requests stay pending for the next pass and ``on_deferred`` hears
    why."""

    def clean(file_ids: tuple[str, ...]) -> None:
        if delete_files and file_ids and (kept := provider.delete(file_ids)):
            on_undeleted(kept)

    _recover(store, provider, resubmit_unknown, clean)
    for batch_id in store.open_batches():
        settled = provider.check(batch_id)
        if settled is None:
            continue
        if not (settled.over_token_limit and _split(store, provider, batch_id)):
            store.settle(batch_id, settled.outcomes, settled.unreported, max_attempts)
        clean(settled.files)
    budget = max_queued_tokens if provider.limits_queued_tokens else None
    for group in _groups(store, provider, budget):
        tag = new_tag()
        store.reserve([r.id for r in group], tag)
        try:
            batch_id = provider.submit(group, tag)
        except SubmitRejected as exc:
            store.release(tag)
            clean(exc.files)
            if not exc.retry_later:
                raise
            on_deferred(str(exc))
            return
        store.submitted(tag, batch_id)


def run(
    store: Store,
    provider: Provider,
    max_attempts: int,
    *,
    wait: bool,
    poll_seconds: float,
    resubmit_unknown: bool = False,
    max_queued_tokens: int | None = None,
    delete_files: bool = True,
    sleep: Callable[[float], None] = time.sleep,
    on_progress: Callable[[dict[str, int]], None] = lambda counts: None,
    on_undeleted: Callable[[list[str]], None] = lambda file_ids: None,
    on_deferred: Callable[[str], None] = lambda reason: None,
) -> bool:
    """Step until the job is done, or once when not waiting. Returns whether it is done."""
    while True:
        step(
            store,
            provider,
            max_attempts,
            resubmit_unknown,
            max_queued_tokens,
            delete_files,
            on_undeleted,
            on_deferred,
        )
        on_progress(store.counts())
        if store.done() or not wait:
            return store.done()
        sleep(poll_seconds)
        resubmit_unknown = False  # only ever applies to what was stranded before this run


def _key(request: Request, provider: Provider) -> str:
    return str(request.params["model"]) if provider.one_model_per_batch else ""


def _groups(store: Store, provider: Provider, budget: int | None) -> Iterator[list[Request]]:
    """Batches to send, in input order; one model per batch where the provider requires it.

    Under a token budget, a model's batches go out only while the job's queued tokens for that
    model stay within it; the rest wait for a later pass. With nothing queued, one batch always
    goes, even if a single request is estimated above the budget.
    """
    by_model: dict[str, list[Request]] = {}
    for request in store.pending():
        by_model.setdefault(_key(request, provider), []).append(request)
    queued: dict[str, int] = {}
    if by_model and provider.limits_queued_tokens:
        for request in store.queued():
            key = _key(request, provider)
            queued[key] = queued.get(key, 0) + estimated_tokens(request)
    for key, requests in by_model.items():
        learned = store.token_budget(key) if provider.limits_queued_tokens else None
        limits = [b for b in (budget, learned) if b is not None]
        if not limits:
            yield from chunks(requests, provider.max_requests, provider.max_bytes)
            continue
        limit, used = min(limits), queued.get(key, 0)
        while requests:
            room = limit - used
            group = next(
                chunks(requests, provider.max_requests, provider.max_bytes, max_tokens=room)
            )
            tokens = sum(estimated_tokens(r) for r in group)
            if used and tokens > room:
                break
            yield group
            used += tokens
            requests = requests[len(group) :]


def _split(store: Store, provider: Provider, batch_id: str) -> bool:
    """Send a batch refused for the queued-token limit again in smaller pieces.

    The job's budget for that model drops to half the refused batch, and its requests go back
    in the queue without counting the attempt. A batch of one request cannot be split; it is
    settled as a retry like any other, so a limit that never clears ends in failure, not a loop.
    """
    requests = store.batch(batch_id)
    if len(requests) < 2:
        return False
    tokens = sum(estimated_tokens(r) for r in requests)
    store.lower_token_budget(_key(requests[0], provider), max(1, tokens // 2))
    store.requeue(batch_id)
    return True


def _recover(
    store: Store,
    provider: Provider,
    resubmit_unknown: bool,
    clean: Callable[[tuple[str, ...]], None],
) -> None:
    for tag in store.submitting_tags():
        batch_id = provider.find(tag)
        if batch_id is not None:
            store.submitted(tag, batch_id)
        elif provider.finds_lost_batches or resubmit_unknown:
            store.release(tag)
            clean(tuple(provider.uploads(tag)))
        else:
            raise LostBatchError(
                f"a previous run stopped while creating a {provider.name} batch, and "
                f"{provider.name} cannot be searched for it. Check your batches in the console; "
                "cancel any batch that run created, then rerun with --resubmit-unknown"
            )
