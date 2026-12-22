"""In-memory stand-ins for the two batch APIs, served to the real SDKs through httpx2."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import openai

# Given (custom_id, params), what the provider reports once the batch ends.
Behavior = Callable[[str, dict[str, Any]], dict[str, Any] | None]


def anthropic_ok(custom_id: str, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "succeeded",
        "message": {
            "id": f"msg_{custom_id}",
            "type": "message",
            "role": "assistant",
            "model": params["model"],
            "content": [{"type": "text", "text": f"answer {custom_id}"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 4},
        },
    }


def anthropic_error(kind: str) -> dict[str, Any]:
    return {"type": "errored", "error": {"type": "error", "error": {"type": kind, "message": kind}}}


class FakeAnthropic:
    def __init__(self, behavior: Behavior = anthropic_ok) -> None:
        self.behavior = behavior
        self.batches: dict[str, dict[str, Any]] = {}
        self.create_status: int | None = None  # set to fail the next create with this status

    def client(self) -> anthropic.Anthropic:
        transport = httpx2.MockTransport(self.handle)
        return anthropic.Anthropic(
            api_key="test", http_client=httpx2.Client(transport=transport), max_retries=0
        )

    def finish(self) -> None:
        for batch in self.batches.values():
            batch["status"] = "ended"

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/messages/batches":
            if self.create_status is not None:
                status, self.create_status = self.create_status, None
                body = {"type": "error", "error": {"type": "api_error", "message": "no"}}
                return httpx2.Response(status, json=body)
            batch_id = f"msgbatch_{len(self.batches) + 1}"
            reqs = json.loads(request.content)["requests"]
            self.batches[batch_id] = {"status": "in_progress", "requests": reqs}
            return httpx2.Response(200, json=self._batch(batch_id))
        batch_id = path.split("/")[4]
        if path.endswith("/results"):
            lines = [
                json.dumps({"custom_id": r["custom_id"], "result": result})
                for r in self.batches[batch_id]["requests"]
                if (result := self.behavior(r["custom_id"], r["params"])) is not None
            ]
            return httpx2.Response(200, text="".join(line + "\n" for line in lines))
        return httpx2.Response(200, json=self._batch(batch_id))

    def _batch(self, batch_id: str) -> dict[str, Any]:
        ended = self.batches[batch_id]["status"] == "ended"
        return {
            "id": batch_id,
            "type": "message_batch",
            "processing_status": self.batches[batch_id]["status"],
            "request_counts": {
                "processing": 0,
                "succeeded": 0,
                "errored": 0,
                "canceled": 0,
                "expired": 0,
            },
            "created_at": "2026-12-06T10:00:00Z",
            "expires_at": "2026-12-07T10:00:00Z",
            "ended_at": "2026-12-06T10:30:00Z" if ended else None,
            "archived_at": None,
            "cancel_initiated_at": None,
            "results_url": (
                f"https://api.anthropic.com/v1/messages/batches/{batch_id}/results"
                if ended
                else None
            ),
        }


def openai_ok(custom_id: str, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "body": {
                "id": f"chatcmpl-{custom_id}",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            },
        },
        "error": None,
    }


def openai_http(custom_id: str, status: int, code: str) -> dict[str, Any]:
    error = {"message": code, "type": "invalid_request_error", "code": code}
    return {
        "custom_id": custom_id,
        "response": {"status_code": status, "body": {"error": error}},
        "error": None,
    }


class FakeOpenAI:
    def __init__(self, behavior: Behavior = openai_ok) -> None:
        self.behavior = behavior
        self.files: dict[str, bytes] = {}
        self.uploads: dict[str, bytes] = {}  # every uploaded file, deleted or not
        self.upload_names: dict[str, str] = {}
        self.upload_times: dict[str, int] = {}
        self.batches: dict[str, dict[str, Any]] = {}
        self.create_status: int | None = None
        self.upload_status: int | None = None  # set to fail the next file upload
        self.final_status = "completed"
        self.batch_errors: list[dict[str, Any]] = []
        self.delete_status: int | None = None  # set to fail every file delete with this status

    def client(self) -> openai.OpenAI:
        transport = httpx2.MockTransport(self.handle)
        return openai.OpenAI(
            api_key="test", http_client=httpx2.Client(transport=transport), max_retries=0
        )

    def finish(self, status: str | None = None) -> None:
        for batch_id, batch in self.batches.items():
            if batch["status"] != "validating":
                continue
            batch["status"] = status or self.final_status
            if batch["status"] == "failed":
                continue
            lines = self.uploads[batch["input_file_id"]].decode().splitlines()
            results = [
                r
                for line in lines
                if (r := self.behavior(json.loads(line)["custom_id"], json.loads(line)["body"]))
            ]
            ok = [r for r in results if r["response"] and r["response"]["status_code"] == 200]
            bad = [r for r in results if r not in ok]
            for kind, rows in (("output_file_id", ok), ("error_file_id", bad)):
                if rows:
                    file_id = f"file-{kind[:3]}-{batch_id}"
                    # Raw UTF-8, as OpenAI writes it, so decoding is exercised.
                    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                    self.files[file_id] = lines.encode()
                    batch[kind] = file_id

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/files":
            if self.upload_status is not None:
                status, self.upload_status = self.upload_status, None
                return httpx2.Response(status, json={"error": {"message": "no", "code": None}})
            file_id = f"file-{len(self.uploads) + 1}"
            content = request.content
            start = content.index(b"\r\n\r\n", content.index(b'name="file"')) + 4
            end = content.index(b"\r\n--", start)
            self.files[file_id] = self.uploads[file_id] = content[start:end]
            name = re.search(rb'name="file"; filename="([^"]+)"', content)
            self.upload_names[file_id] = name.group(1).decode() if name else "upload.jsonl"
            self.upload_times[file_id] = int(time.time())
            return httpx2.Response(
                200,
                json={
                    "id": file_id,
                    "object": "file",
                    "bytes": end - start,
                    "created_at": 1,
                    "filename": "batch.jsonl",
                    "purpose": "batch",
                    "status": "processed",
                },
            )
        if request.method == "GET" and path == "/v1/files":
            listed = [
                {
                    "id": file_id,
                    "object": "file",
                    "bytes": len(self.files[file_id]),
                    "created_at": self.upload_times[file_id],
                    "filename": self.upload_names[file_id],
                    "purpose": "batch",
                    "status": "processed",
                }
                for file_id in reversed(self.uploads)
                if file_id in self.files
            ]
            return httpx2.Response(200, json={"object": "list", "data": listed, "has_more": False})
        if request.method == "DELETE" and path.startswith("/v1/files/"):
            file_id = path.split("/")[3]
            if self.delete_status is not None or file_id not in self.files:
                status = self.delete_status or 404
                return httpx2.Response(status, json={"error": {"message": "no", "code": None}})
            del self.files[file_id]
            return httpx2.Response(200, json={"id": file_id, "object": "file", "deleted": True})
        if request.method == "POST" and path == "/v1/batches":
            if self.create_status is not None:
                status, self.create_status = self.create_status, None
                return httpx2.Response(status, json={"error": {"message": "no", "code": None}})
            body = json.loads(request.content)
            batch_id = f"batch_{len(self.batches) + 1}"
            self.batches[batch_id] = {
                "status": "validating",
                "input_file_id": body["input_file_id"],
                "endpoint": body["endpoint"],
                "metadata": body.get("metadata"),
                "created_at": int(time.time()),
            }
            return httpx2.Response(200, json=self._batch(batch_id))
        if path == "/v1/batches":
            data = [self._batch(b) for b in reversed(self.batches)]
            return httpx2.Response(200, json={"object": "list", "data": data, "has_more": False})
        if path.endswith("/content"):
            return httpx2.Response(200, content=self.files[path.split("/")[3]])
        return httpx2.Response(200, json=self._batch(path.split("/")[3]))

    def _batch(self, batch_id: str) -> dict[str, Any]:
        b = self.batches[batch_id]
        return {
            "id": batch_id,
            "object": "batch",
            "endpoint": b["endpoint"],
            "input_file_id": b["input_file_id"],
            "completion_window": "24h",
            "status": b["status"],
            "created_at": b["created_at"],
            "metadata": b["metadata"],
            "output_file_id": b.get("output_file_id"),
            "error_file_id": b.get("error_file_id"),
            "errors": {"object": "list", "data": self.batch_errors} if self.batch_errors else None,
        }
