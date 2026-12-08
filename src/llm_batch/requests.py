"""Read a JSONL file of requests and split it into batches that fit a provider's limits."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Anthropic's custom_id rule. OpenAI accepts any string, but one rule for both keeps a request
# file portable between providers.
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


class InputError(ValueError):
    """The request file cannot be submitted as written."""


@dataclass(frozen=True)
class Request:
    id: str
    params: dict[str, Any]

    @property
    def body(self) -> str:
        return json.dumps(self.params, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.body.encode()).hexdigest()


def load(path: Path) -> list[Request]:
    """Parse ``{"id": ..., "params": {...}}`` lines, reporting the first bad line by number."""
    requests: list[Request] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line, parse_constant=_not_a_number)
            except json.JSONDecodeError as exc:
                raise InputError(f"line {number}: not valid JSON ({exc.msg})") from None
            except InputError as exc:
                raise InputError(f"line {number}: {exc}") from None
            if not isinstance(data, dict):
                raise InputError(f"line {number}: expected an object with 'id' and 'params'")
            rid, params = data.get("id"), data.get("params")
            if not isinstance(rid, str) or not ID_PATTERN.fullmatch(rid):
                raise InputError(f"line {number}: 'id' must be 1-64 letters, digits, '_' or '-'")
            if rid in seen:
                raise InputError(f"line {number}: id '{rid}' appears more than once")
            if not isinstance(params, dict) or not isinstance(params.get("model"), str):
                raise InputError(f"line {number}: 'params' must be an object with a 'model'")
            if params.get("stream"):
                raise InputError(f"line {number}: batch requests cannot stream")
            seen.add(rid)
            requests.append(Request(rid, params))
    if not requests:
        raise InputError(f"{path} has no requests")
    return requests


def _not_a_number(name: str) -> Any:
    # Python reads NaN and Infinity, but they are not JSON: the SDKs refuse to send them, which
    # would happen only after the request was reserved for a batch.
    raise InputError(f"{name} is not a JSON number")


def estimated_tokens(request: Request) -> int:
    """A deliberately high guess at a request's input tokens: one for every three bytes of body.

    English text runs about four bytes a token and CJK text about three, so the real count
    comes in under it. Images are counted by their encoded size, far above what they cost.
    """
    return -(-len(request.body.encode()) // 3)


def chunks(
    items: list[Request],
    max_requests: int,
    max_bytes: int,
    line_bytes: int = 200,
    max_tokens: int | None = None,
) -> Iterator[list[Request]]:
    """Group requests in order so no group passes any limit.

    ``line_bytes`` covers the per-line wrapper a provider adds around each body. A request whose
    estimated tokens alone pass ``max_tokens`` goes in a group of its own.
    """
    group: list[Request] = []
    size = tokens = 0
    for item in items:
        need = len(item.body.encode()) + line_bytes
        if need > max_bytes:
            raise InputError(f"request '{item.id}' alone is larger than one batch allows")
        weight = estimated_tokens(item) if max_tokens is not None else 0
        if group and (
            len(group) == max_requests
            or size + need > max_bytes
            or (max_tokens is not None and tokens + weight > max_tokens)
        ):
            yield group
            group, size, tokens = [], 0, 0
        group.append(item)
        size += need
        tokens += weight
    if group:
        yield group
