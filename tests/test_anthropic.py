from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any

import httpx2
import pytest

from llm_batch.cli import main
from llm_batch.providers import AnthropicBatches
from llm_batch.requests import load
from llm_batch.runner import run
from llm_batch.store import Store
from tests.conftest import WriteRequests, anthropic_params, read_results
from tests.fakes import FakeAnthropic, anthropic_error, anthropic_ok


def args(inp: Path, tmp: Path, *extra: str) -> list[str]:
    return [
        "run",
        str(inp),
        "--provider",
        "anthropic",
        "--state",
        str(tmp / "job.db"),
        "--out",
        str(tmp / "out.jsonl"),
        *extra,
    ]


def rows(*ids: str) -> list[dict[str, Any]]:
    return [{"id": i, "params": anthropic_params(i)} for i in ids]


def test_a_job_resumes_from_its_state_file_and_writes_results_in_input_order(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeAnthropic()
    provider = AnthropicBatches(fake.client())
    inp = write_requests(rows("b", "a", "c"))

    assert main(args(inp, tmp_path), provider) == 3
    assert len(fake.batches) == 1
    assert not (tmp_path / "out.jsonl").exists()

    assert main(args(inp, tmp_path), provider) == 3  # still running: nothing resent
    assert len(fake.batches) == 1

    fake.finish()
    assert main(args(inp, tmp_path), provider) == 0
    results = read_results(tmp_path / "out.jsonl")
    assert [r["id"] for r in results] == ["b", "a", "c"]
    assert results[0]["status"] == "succeeded"
    assert results[0]["response"]["content"][0]["text"] == "answer b"


def test_retryable_errors_go_out_again_in_a_new_batch_with_only_those_requests(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    seen: dict[str, int] = {}

    def flaky(custom_id: str, params: dict[str, Any]) -> dict[str, Any]:
        seen[custom_id] = seen.get(custom_id, 0) + 1
        if custom_id == "b" and seen[custom_id] == 1:
            return anthropic_error("overloaded_error")
        return anthropic_ok(custom_id, params)

    fake = FakeAnthropic(flaky)
    provider = AnthropicBatches(fake.client())
    inp = write_requests(rows("a", "b"))
    main(args(inp, tmp_path), provider)
    fake.finish()

    assert main(args(inp, tmp_path), provider) == 3
    second = fake.batches["msgbatch_2"]["requests"]
    assert [r["custom_id"] for r in second] == ["b"]

    fake.finish()
    assert main(args(inp, tmp_path), provider) == 0
    assert {r["status"] for r in read_results(tmp_path / "out.jsonl")} == {"succeeded"}


def test_an_invalid_request_fails_for_good_and_the_job_exits_1(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    def behavior(custom_id: str, params: dict[str, Any]) -> dict[str, Any]:
        if custom_id == "bad":
            return anthropic_error("invalid_request_error")
        return anthropic_ok(custom_id, params)

    fake = FakeAnthropic(behavior)
    provider = AnthropicBatches(fake.client())
    inp = write_requests(rows("ok", "bad"))
    main(args(inp, tmp_path), provider)
    fake.finish()

    assert main(args(inp, tmp_path), provider) == 1
    bad = read_results(tmp_path / "out.jsonl")[1]
    assert bad == {
        "id": "bad",
        "status": "failed",
        "error": "invalid_request_error: invalid_request_error",
    }
    assert len(fake.batches) == 1


@pytest.mark.parametrize(
    "result",
    [anthropic_error("rate_limit_error"), {"type": "expired"}, {"type": "canceled"}, None],
)
def test_a_request_that_never_succeeds_gives_up_after_max_attempts(
    tmp_path: Path, write_requests: WriteRequests, result: dict[str, Any] | None
) -> None:
    fake = FakeAnthropic(lambda custom_id, params: result)
    provider = AnthropicBatches(fake.client())
    with closing(Store(tmp_path / "job.db")) as store:
        store.bind("anthropic", load(write_requests(rows("a"))))

        done = run(store, provider, 2, wait=True, poll_seconds=1, sleep=lambda _: fake.finish())

        assert done
        line = next(iter(store.results()))
    assert line["status"] == "failed"
    assert line["error"].startswith("gave up after 2 attempt(s): ")
    assert len(fake.batches) == 2


def test_requests_added_to_the_input_later_go_out_in_their_own_batch(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeAnthropic()
    provider = AnthropicBatches(fake.client())
    main(args(write_requests(rows("a")), tmp_path), provider)

    main(args(write_requests(rows("a", "b")), tmp_path), provider)

    assert [r["custom_id"] for r in fake.batches["msgbatch_2"]["requests"]] == ["b"]


def test_a_large_job_is_split_into_batches_within_the_provider_limit(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeAnthropic()
    provider = AnthropicBatches(fake.client())
    provider.max_requests = 2

    main(args(write_requests(rows("a", "b", "c", "d", "e")), tmp_path), provider)

    assert [len(b["requests"]) for b in fake.batches.values()] == [2, 2, 1]


@pytest.mark.parametrize(
    ("second", "message"),
    [
        ([{"id": "a", "params": anthropic_params("changed")}], "request 'a' changed"),
        ([], "has no requests"),
        (rows("b"), "1 request(s) in the state file are not in the input"),
    ],
)
def test_a_state_file_only_resumes_the_job_it_belongs_to(
    tmp_path: Path,
    write_requests: WriteRequests,
    capsys: pytest.CaptureFixture[str],
    second: list[dict[str, Any]],
    message: str,
) -> None:
    provider = AnthropicBatches(FakeAnthropic().client())
    main(args(write_requests(rows("a")), tmp_path), provider)

    assert main(args(write_requests(second, "other.jsonl"), tmp_path), provider) == 2
    assert message in capsys.readouterr().err


def test_an_interrupted_create_stops_the_next_run_instead_of_paying_twice(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeAnthropic()
    provider = AnthropicBatches(fake.client())
    inp = write_requests(rows("a"))
    fake.create_status = 504  # the gateway timed out: the batch may or may not exist

    assert main(args(inp, tmp_path), provider) == 4
    assert "rerun to continue" in capsys.readouterr().err
    assert main(args(inp, tmp_path), provider) == 2
    assert "--resubmit-unknown" in capsys.readouterr().err
    assert fake.batches == {}

    assert main(args(inp, tmp_path, "--resubmit-unknown"), provider) == 3
    assert len(fake.batches) == 1


def test_a_refused_create_releases_its_requests_for_the_next_run(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeAnthropic()
    provider = AnthropicBatches(fake.client())
    inp = write_requests(rows("a"))
    fake.create_status = 400

    assert main(args(inp, tmp_path), provider) == 2
    assert "error:" in capsys.readouterr().err

    assert main(args(inp, tmp_path), provider) == 3
    assert len(fake.batches) == 1


def test_a_rate_limited_create_waits_for_the_next_pass_instead_of_ending_the_run(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeAnthropic()
    provider = AnthropicBatches(fake.client())
    inp = write_requests(rows("a"))
    fake.create_status = 429  # refused before any work: no batch exists

    assert main(args(inp, tmp_path), provider) == 3
    assert "rate-limited" in capsys.readouterr().err
    assert fake.batches == {}

    assert main(args(inp, tmp_path), provider) == 3
    assert len(fake.batches) == 1


def test_a_waiting_run_keeps_going_after_a_rate_limited_create(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeAnthropic()
    provider = AnthropicBatches(fake.client())
    fake.create_status = 429
    deferred: list[str] = []
    with closing(Store(tmp_path / "job.db")) as store:
        store.bind("anthropic", load(write_requests(rows("a", "b"))))
        done = run(
            store,
            provider,
            3,
            wait=True,
            poll_seconds=1,
            sleep=lambda seconds: fake.finish(),
            on_deferred=deferred.append,
        )
        assert done
        assert store.counts() == {"succeeded": 2}
    assert len(deferred) == 1
    assert len(fake.batches) == 1


def test_create_is_never_retried_by_the_sdk(tmp_path: Path, write_requests: WriteRequests) -> None:
    calls: list[str] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.method)
        return httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error"}})

    import anthropic

    client = anthropic.Anthropic(
        api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handle))
    )
    assert main(args(write_requests(rows("a")), tmp_path), AnthropicBatches(client)) == 4
    assert calls == ["POST"]


def test_a_request_too_large_for_any_batch_is_refused_before_anything_is_sent(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeAnthropic()
    provider = AnthropicBatches(fake.client())
    provider.max_bytes = 2000
    inp = write_requests(
        [*rows("a"), {"id": "big", "params": anthropic_params("x" * 3000)}, *rows("c")]
    )

    assert main(args(inp, tmp_path), provider) == 2
    assert "'big' alone is larger than one batch allows" in capsys.readouterr().err
    assert fake.batches == {}
    assert not (tmp_path / "job.db").exists()


def test_anthropic_batches_store_no_files_to_delete() -> None:
    assert AnthropicBatches(FakeAnthropic().client()).delete(["x"]) == []
