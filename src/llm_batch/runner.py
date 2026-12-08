"""One pass over a job: recover interrupted submissions, collect finished batches, send the rest.

Each pass is safe to repeat. A crash between reserving requests and recording the provider's
batch id is the one place work could be paid for twice, so that gap is closed explicitly.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

from llm_batch.providers import Provider, SubmitRejected, new_tag
from llm_batch.requests import Request, chunks
from llm_batch.store import Store


class LostBatchError(RuntimeError):
    """A submission was interrupted and the provider cannot say whether the batch exists."""


def step(
    store: Store, provider: Provider, max_attempts: int, resubmit_unknown: bool = False
) -> None:
    _recover(store, provider, resubmit_unknown)
    for batch_id in store.open_batches():
        settled = provider.check(batch_id)
        if settled is not None:
            store.settle(batch_id, settled.outcomes, settled.unreported, max_attempts)
    for group in _groups(store.pending(), provider):
        tag = new_tag()
        store.reserve([r.id for r in group], tag)
        try:
            batch_id = provider.submit(group, tag)
        except SubmitRejected:
            store.release(tag)
            raise
        store.submitted(tag, batch_id)


def run(
    store: Store,
    provider: Provider,
    max_attempts: int,
    *,
    wait: bool,
    poll_seconds: float,
    resubmit_unknown: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    on_progress: Callable[[dict[str, int]], None] = lambda counts: None,
) -> bool:
    """Step until the job is done, or once when not waiting. Returns whether it is done."""
    while True:
        step(store, provider, max_attempts, resubmit_unknown)
        on_progress(store.counts())
        if store.done() or not wait:
            return store.done()
        sleep(poll_seconds)
        resubmit_unknown = False  # only ever applies to what was stranded before this run


def _groups(pending: list[Request], provider: Provider) -> Iterator[list[Request]]:
    """Batches to send, in input order; one model per batch where the provider requires it."""
    by_model: dict[str, list[Request]] = {}
    for request in pending:
        key = request.params["model"] if provider.one_model_per_batch else ""
        by_model.setdefault(key, []).append(request)
    for requests in by_model.values():
        yield from chunks(requests, provider.max_requests, provider.max_bytes)


def _recover(store: Store, provider: Provider, resubmit_unknown: bool) -> None:
    for tag in store.submitting_tags():
        batch_id = provider.find(tag)
        if batch_id is not None:
            store.submitted(tag, batch_id)
        elif provider.finds_lost_batches or resubmit_unknown:
            store.release(tag)
        else:
            raise LostBatchError(
                f"a previous run stopped while creating a {provider.name} batch, and "
                f"{provider.name} cannot be searched for it. Check your batches in the console; "
                "cancel any batch that run created, then rerun with --resubmit-unknown"
            )
