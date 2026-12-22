"""llm-batch: run a JSONL file of model requests through a provider's batch API."""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anthropic
import openai

from llm_batch import requests
from llm_batch.providers import AnthropicBatches, OpenAIBatches, Provider, SubmitRejected
from llm_batch.runner import LostBatchError, run
from llm_batch.store import JobBusy, Store, exclusive

EXIT_FAILURES = 1
EXIT_USAGE = 2
EXIT_RUNNING = 3
EXIT_PROVIDER = 4

# Low enough for the smaller OpenAI usage tiers' enqueued-token limits on most models.
DEFAULT_QUEUED_TOKENS = 1_000_000


def make_provider(name: str) -> Provider:
    if name == "anthropic":
        return AnthropicBatches(anthropic.Anthropic())
    return OpenAIBatches(openai.OpenAI())


def main(argv: Sequence[str] | None = None, provider: Provider | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-batch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run_cmd = commands.add_parser("run", help="submit, collect and resubmit until done")
    run_cmd.add_argument("input", type=Path, help='JSONL of {"id": ..., "params": {...}}')
    run_cmd.add_argument("--provider", choices=["anthropic", "openai"], required=True)
    run_cmd.add_argument("--state", type=Path, required=True, help="job state file (SQLite)")
    run_cmd.add_argument("--out", type=Path, required=True, help="results JSONL, once done")
    run_cmd.add_argument("--wait", action="store_true", help="poll until every request is done")
    run_cmd.add_argument("--poll-seconds", type=float, default=60.0)
    run_cmd.add_argument("--max-attempts", type=int, default=3)
    run_cmd.add_argument(
        "--max-queued-tokens",
        type=int,
        default=DEFAULT_QUEUED_TOKENS,
        help="OpenAI: most estimated input tokens the job keeps queued per model, which also "
        f"caps each batch (default {DEFAULT_QUEUED_TOKENS:,}; 0 for no cap)",
    )
    run_cmd.add_argument(
        "--keep-files",
        action="store_true",
        help="OpenAI: keep each batch's uploaded input file and its result files "
        "(by default they are deleted once the results are saved in the state file)",
    )
    run_cmd.add_argument(
        "--resubmit-unknown",
        action="store_true",
        help="resend requests whose batch creation was interrupted and cannot be confirmed",
    )

    status_cmd = commands.add_parser("status", help="request counts and token usage")
    status_cmd.add_argument("--state", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "status":
        return _status(args.state)
    if args.max_attempts < 1 or not (0 < args.poll_seconds < math.inf):
        parser.error("--max-attempts must be at least 1 and --poll-seconds a number above 0")
    if _same_file(args.out, args.input) or _same_file(args.out, args.state):
        # Writing results over the input or the state file would destroy the job.
        parser.error("--out must be a different file from the input and --state")
    if args.max_queued_tokens < 0:
        parser.error("--max-queued-tokens must be 0 (no cap) or more")

    try:
        items = requests.load(args.input)
        provider = provider or make_provider(args.provider)
        provider.validate(items)
        # Refuse a request no batch can hold before it joins the state file, which never lets a
        # request be taken out again.
        list(requests.chunks(items, provider.max_requests, provider.max_bytes))
    except (requests.InputError, anthropic.AnthropicError, openai.OpenAIError) as exc:
        # The SDK errors here come from building a client without credentials.
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    try:
        with exclusive(args.state):
            return _run(args, items, provider)
    except JobBusy as exc:
        print(f"error: {exc}; try again once it exits", file=sys.stderr)
        return EXIT_RUNNING
    except sqlite3.DatabaseError as exc:
        print(f"error: {args.state} is not a usable state file ({exc})", file=sys.stderr)
        return EXIT_USAGE


def _same_file(a: Path, b: Path) -> bool:
    return a.resolve() == b.resolve()


def _run(args: argparse.Namespace, items: list[requests.Request], provider: Provider) -> int:
    store = Store(args.state)
    try:
        store.bind(provider.name, items)
        done = run(
            store,
            provider,
            args.max_attempts,
            wait=args.wait,
            poll_seconds=args.poll_seconds,
            resubmit_unknown=args.resubmit_unknown,
            max_queued_tokens=args.max_queued_tokens or None,
            delete_files=not args.keep_files,
            on_progress=_print_counts,
            on_undeleted=_print_undeleted,
            on_deferred=_print_deferred,
        )
        if not done:
            return EXIT_RUNNING
        _write(args.out, store)
        return EXIT_FAILURES if store.counts().get("failed") else 0
    except (requests.InputError, SubmitRejected, LostBatchError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (anthropic.APIError, openai.APIError) as exc:
        print(f"error: {provider.name} did not answer ({exc}); rerun to continue", file=sys.stderr)
        return EXIT_PROVIDER
    finally:
        store.close()


def _print_counts(counts: dict[str, int]) -> None:
    order = ("succeeded", "failed", "submitted", "submitting", "pending")
    print(", ".join(f"{counts[k]} {k}" for k in order if counts.get(k)), file=sys.stderr)


def _print_deferred(reason: str) -> None:
    print(
        f"warning: batch creation was rate-limited ({reason}); the requests stay queued "
        "for the next pass",
        file=sys.stderr,
    )


def _print_undeleted(file_ids: list[str]) -> None:
    for file_id in file_ids:
        print(
            f"warning: could not delete OpenAI file {file_id}; its results are saved, so it "
            "can be deleted from the OpenAI dashboard",
            file=sys.stderr,
        )


def _write(path: Path, store: Store) -> None:
    """Write results in input order, atomically, so a reader never sees half a file."""
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as out:
        for line in store.results():
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def _status(path: Path) -> int:
    if not path.exists():
        print(f"error: no state file at {path}", file=sys.stderr)
        return EXIT_USAGE
    try:
        store = Store(path)
        counts = store.counts()
    except sqlite3.DatabaseError as exc:
        print(f"error: {path} is not a usable state file ({exc})", file=sys.stderr)
        return EXIT_USAGE
    tokens_in = tokens_out = 0
    for line in store.results():
        usage: dict[str, Any] = (line.get("response") or {}).get("usage") or {}
        # Anthropic counts cache writes and reads apart from input_tokens; OpenAI's input
        # figure already includes its cached tokens. Any field may be missing or null.
        tokens_in += sum(
            usage.get(key) or 0
            for key in (
                "input_tokens",
                "prompt_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            )
        )
        tokens_out += (usage.get("output_tokens") or 0) + (usage.get("completion_tokens") or 0)
    store.close()
    _print_counts(counts)
    print(f"tokens: {tokens_in} in, {tokens_out} out", file=sys.stderr)
    return 0 if not set(counts) & {"pending", "submitting", "submitted"} else EXIT_RUNNING


if __name__ == "__main__":
    sys.exit(main())
