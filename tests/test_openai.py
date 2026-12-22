from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx2
import pytest

from llm_batch.cli import main
from llm_batch.providers import OpenAIBatches
from tests.conftest import WriteRequests, read_results
from tests.fakes import FakeOpenAI, openai_http, openai_ok


def args(inp: Path, tmp: Path, *extra: str) -> list[str]:
    state, out = str(tmp / "job.db"), str(tmp / "out.jsonl")
    return ["run", str(inp), "--provider", "openai", "--state", state, "--out", out, *extra]


def chat(*ids: str) -> list[dict[str, Any]]:
    params = {"model": "gpt-5-mini", "messages": [{"role": "user", "content": "hi"}]}
    return [{"id": i, "params": params} for i in ids]


def test_chat_requests_go_through_a_tagged_batch_file_and_come_back_in_order(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("b", "a"))

    assert main(args(inp, tmp_path), provider) == 3
    batch = fake.batches["batch_1"]
    assert batch["endpoint"] == "/v1/chat/completions"
    assert batch["metadata"]["llm_batch_tag"]
    first = json.loads(fake.files[batch["input_file_id"]].decode().splitlines()[0])
    assert first["custom_id"] == "b"
    assert first["url"] == "/v1/chat/completions"

    fake.finish()
    assert main(args(inp, tmp_path), provider) == 0
    results = read_results(tmp_path / "out.jsonl")
    assert [r["id"] for r in results] == ["b", "a"]
    assert results[0]["response"]["usage"]["prompt_tokens"] == 12


def test_responses_api_requests_use_the_responses_endpoint(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    inp = write_requests([{"id": "a", "params": {"model": "gpt-5-mini", "input": "hi"}}])

    main(args(inp, tmp_path), OpenAIBatches(fake.client()))

    assert fake.batches["batch_1"]["endpoint"] == "/v1/responses"


def test_one_job_cannot_mix_endpoints(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = write_requests([*chat("a"), {"id": "b", "params": {"model": "m", "input": "x"}}])

    assert main(args(inp, tmp_path), OpenAIBatches(FakeOpenAI().client())) == 2
    assert "one job uses one endpoint" in capsys.readouterr().err
    assert not (tmp_path / "job.db").exists()


@pytest.mark.parametrize(
    ("status", "code", "final"),
    [
        (400, "invalid_value", "failed"),
        (429, "rate_limit_exceeded", "pending"),
        (500, "x", "pending"),
    ],
)
def test_per_request_errors_are_retried_unless_resending_cannot_help(
    tmp_path: Path, write_requests: WriteRequests, status: int, code: str, final: str
) -> None:
    def behavior(custom_id: str, body: dict[str, Any]) -> dict[str, Any]:
        if custom_id == "x":
            return openai_http(custom_id, status, code)
        return openai_ok(custom_id, body)

    fake = FakeOpenAI(behavior)
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("ok", "x"))
    main(args(inp, tmp_path), provider)
    fake.finish()

    main(args(inp, tmp_path), provider)

    resent = len(fake.batches) == 2
    assert resent == (final == "pending")
    if not resent:
        assert read_results(tmp_path / "out.jsonl")[1]["error"] == f"{code}: {code}"


def test_requests_missing_from_an_expired_batch_are_resent(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI(lambda cid, body: openai_ok(cid, body) if cid == "a" else None)
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a", "b"))
    main(args(inp, tmp_path), provider)
    fake.finish("expired")

    main(args(inp, tmp_path), provider)

    resent = fake.files[fake.batches["batch_2"]["input_file_id"]].decode()
    assert [json.loads(line)["custom_id"] for line in resent.splitlines()] == ["b"]


@pytest.mark.parametrize(
    ("code", "resent"), [("invalid_json_line", False), ("token_limit_exceeded", True)]
)
def test_a_rejected_batch_fails_its_requests_unless_the_limit_will_clear(
    tmp_path: Path, write_requests: WriteRequests, code: str, resent: bool
) -> None:
    fake = FakeOpenAI()
    fake.batch_errors = [{"code": code, "message": "rejected", "line": None, "param": None}]
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))
    main(args(inp, tmp_path), provider)
    fake.finish("failed")

    code_ = main(args(inp, tmp_path), provider)

    assert (len(fake.batches) == 2) == resent
    if not resent:
        assert code_ == 1
        assert read_results(tmp_path / "out.jsonl")[0]["error"] == "batch rejected: rejected"


def test_a_batch_created_just_before_a_crash_is_found_by_its_tag_not_paid_for_twice(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    real_submit = provider.submit

    def submit_then_crash(requests: Any, tag: str) -> str:
        real_submit(requests, tag)
        raise KeyboardInterrupt

    provider.submit = submit_then_crash  # type: ignore[method-assign]
    inp = write_requests(chat("a"))
    with pytest.raises(KeyboardInterrupt):
        main(args(inp, tmp_path), provider)
    provider.submit = real_submit  # type: ignore[method-assign]

    fake.finish()
    assert main(args(inp, tmp_path), provider) == 0
    assert len(fake.batches) == 1


def test_a_reservation_with_no_batch_behind_it_is_simply_resent(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    real_submit = provider.submit

    def crash(requests: Any, tag: str) -> str:
        raise KeyboardInterrupt

    provider.submit = crash  # type: ignore[method-assign]
    inp = write_requests(chat("a"))
    with pytest.raises(KeyboardInterrupt):
        main(args(inp, tmp_path), provider)
    provider.submit = real_submit  # type: ignore[method-assign]

    assert main(args(inp, tmp_path), provider) == 3
    assert len(fake.batches) == 1


def test_a_refused_create_leaves_the_job_ready_to_rerun(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    fake.create_status = 400
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))

    assert main(args(inp, tmp_path), provider) == 2
    assert main(args(inp, tmp_path), provider) == 3
    assert len(fake.batches) == 1


def test_a_refused_upload_releases_its_requests_like_a_refused_create(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    # A wrong API key fails here, at the upload: no batch can exist, so nothing is left
    # reserved and the run reports bad input rather than a provider that did not answer.
    fake = FakeOpenAI()
    fake.upload_status = 401
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))

    assert main(args(inp, tmp_path), provider) == 2
    assert "did not answer" not in capsys.readouterr().err
    assert fake.uploads == {}

    assert main(args(inp, tmp_path), provider) == 3
    assert len(fake.batches) == 1


def test_a_rate_limited_create_deletes_its_upload_and_waits_for_the_next_pass(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeOpenAI()
    fake.create_status = 429
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))

    assert main(args(inp, tmp_path), provider) == 3
    assert "rate-limited" in capsys.readouterr().err
    assert fake.batches == {}
    assert fake.files == {}

    assert main(args(inp, tmp_path), provider) == 3
    assert len(fake.batches) == 1


def test_a_server_error_on_upload_is_left_for_the_next_run_to_look_up(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    fake.upload_status = 500
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))

    assert main(args(inp, tmp_path), provider) == 4
    assert main(args(inp, tmp_path), provider) == 3
    assert len(fake.batches) == 1


def test_a_server_error_on_create_is_left_for_the_next_run_to_look_up(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    fake.create_status = 500
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))

    assert main(args(inp, tmp_path), provider) == 4
    orphan = next(iter(fake.uploads))
    assert orphan in fake.files
    assert main(args(inp, tmp_path), provider) == 3
    assert len(fake.batches) == 1
    # The upload behind the batch that was never created is deleted when its requests are
    # released; the new batch's own upload stays until its results are saved.
    assert orphan not in fake.files
    assert fake.batches["batch_1"]["input_file_id"] in fake.files


def test_an_orphaned_upload_is_kept_with_keep_files(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    fake.create_status = 500
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))

    assert main(args(inp, tmp_path), provider) == 4
    assert main(args(inp, tmp_path, "--keep-files"), provider) == 3
    assert len(fake.files) == 2


def test_the_upload_search_stops_at_files_older_than_the_tag() -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    tag = f"{int(time.time())}-abc"
    for name in (tag, "other", tag):
        fake.client().files.create(file=(f"{name}.jsonl", b"{}\n"), purpose="batch")
    first, _, last = fake.uploads
    fake.upload_times[first] = 1_000_000_000  # far older than any upload for this tag

    assert provider.uploads(tag) == [last]


def test_a_rerun_while_the_batch_runs_sends_nothing(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))
    main(args(inp, tmp_path), provider)

    assert main(args(inp, tmp_path), provider) == 3
    assert len(fake.batches) == 1


def test_the_search_for_a_lost_batch_stops_at_batches_older_than_the_reservation(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    tag = "1900000000-abc"
    base = {"status": "completed", "input_file_id": "f", "endpoint": "/v1/chat/completions"}
    # Listed newest first: new, then old, then a batch with the tag that the search must not
    # reach, since an older batch than the hour before the tag already ended it.
    fake.batches["batch_tagged"] = base | {"metadata": {"llm_batch_tag": tag}, "created_at": 1}
    fake.batches["batch_old"] = base | {"metadata": None, "created_at": 2}
    fake.batches["batch_new"] = base | {"metadata": None, "created_at": 2_000_000_000}

    assert provider.find(tag) is None
    del fake.batches["batch_old"]
    assert provider.find(tag) == "batch_tagged"


def test_a_batch_file_of_non_latin_text_stays_under_the_byte_limit(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    provider.max_bytes = 3000
    params = {"model": "gpt-5-mini", "messages": [{"role": "user", "content": "日本語" * 100}]}
    inp = write_requests([{"id": i, "params": params} for i in ("a", "b", "c")])

    main(args(inp, tmp_path), provider)

    sizes = [len(fake.files[b["input_file_id"]]) for b in fake.batches.values()]
    assert sizes and max(sizes) <= provider.max_bytes
    first = json.loads(fake.files[fake.batches["batch_1"]["input_file_id"]].splitlines()[0])
    assert first["body"] == params


def test_a_second_run_on_the_same_job_waits_its_turn_instead_of_sending_twice(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    real_submit = provider.submit
    inp = write_requests(chat("a"))
    overlapping: list[int] = []

    def submit_while_another_run_starts(requests: Any, tag: str) -> str:
        # A cron run that starts while this one is still creating its batch.
        overlapping.append(main(args(inp, tmp_path), OpenAIBatches(fake.client())))
        return real_submit(requests, tag)

    provider.submit = submit_while_another_run_starts  # type: ignore[method-assign]
    assert main(args(inp, tmp_path), provider) == 3

    assert overlapping == [3]
    assert "another run is working on this job" in capsys.readouterr().err
    assert len(fake.batches) == 1
    fake.finish()
    assert main(args(inp, tmp_path), OpenAIBatches(fake.client())) == 0


def test_requests_for_different_models_go_out_in_separate_batches(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    # OpenAI fails a whole batch whose input file names more than one model.
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    other = {"model": "gpt-5", "messages": [{"role": "user", "content": "hi"}]}
    inp = write_requests([*chat("a"), {"id": "b", "params": other}, *chat("c")])

    assert main(args(inp, tmp_path), provider) == 3

    files = [fake.files[b["input_file_id"]].decode() for b in fake.batches.values()]
    models = [{json.loads(line)["body"]["model"] for line in f.splitlines()} for f in files]
    assert models == [{"gpt-5-mini"}, {"gpt-5"}]
    fake.finish()
    assert main(args(inp, tmp_path), provider) == 0
    assert [r["id"] for r in read_results(tmp_path / "out.jsonl")] == ["a", "b", "c"]


def queued_tokens(*ids: str) -> int:
    from llm_batch.requests import Request, estimated_tokens

    return sum(
        estimated_tokens(Request(i, r["params"])) for i, r in zip(ids, chat(*ids), strict=True)
    )


def batch_ids(fake: FakeOpenAI, batch_id: str) -> list[str]:
    lines = fake.uploads[fake.batches[batch_id]["input_file_id"]].decode().splitlines()
    return [json.loads(line)["custom_id"] for line in lines]


def test_batches_are_sized_to_the_token_budget_and_wait_for_room_in_the_queue(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    # OpenAI caps the input tokens queued per model across all of an org's batches.
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a", "b", "c", "d", "e"))
    budget = ["--max-queued-tokens", str(queued_tokens("a", "b"))]

    assert main(args(inp, tmp_path, *budget), provider) == 3
    assert [batch_ids(fake, b) for b in fake.batches] == [["a", "b"]]
    assert main(args(inp, tmp_path, *budget), provider) == 3
    assert len(fake.batches) == 1  # no room until the first batch finishes

    fake.finish()
    assert main(args(inp, tmp_path, *budget), provider) == 3
    assert [batch_ids(fake, b) for b in fake.batches][1:] == [["c", "d"]]
    fake.finish()
    main(args(inp, tmp_path, *budget), provider)
    fake.finish()
    assert main(args(inp, tmp_path, *budget), provider) == 0
    assert [batch_ids(fake, b) for b in fake.batches][2:] == [["e"]]


def test_no_token_budget_sends_everything_at_once(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    inp = write_requests(chat("a", "b", "c"))

    main(args(inp, tmp_path, "--max-queued-tokens", "0"), OpenAIBatches(fake.client()))

    assert [batch_ids(fake, b) for b in fake.batches] == [["a", "b", "c"]]


def test_a_batch_over_the_token_limit_is_split_without_using_up_attempts(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a", "b", "c", "d"))
    main(args(inp, tmp_path, "--max-attempts", "1"), provider)
    fake.batch_errors = [{"code": "token_limit_exceeded", "message": "too many", "line": None}]
    fake.finish("failed")

    assert main(args(inp, tmp_path, "--max-attempts", "1"), provider) == 3

    fake.batch_errors = []
    assert [batch_ids(fake, b) for b in fake.batches][1:] == [["a", "b"]]
    fake.finish()
    main(args(inp, tmp_path, "--max-attempts", "1"), provider)
    assert [batch_ids(fake, b) for b in fake.batches][2:] == [["c", "d"]]
    fake.finish()
    assert main(args(inp, tmp_path, "--max-attempts", "1"), provider) == 0


def test_a_token_limit_that_never_clears_ends_in_failure_instead_of_looping(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    fake.batch_errors = [{"code": "token_limit_exceeded", "message": "too many", "line": None}]
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat(*"abcdefgh"))

    codes = []
    for _ in range(40):
        codes.append(main(args(inp, tmp_path, "--max-attempts", "2"), provider))
        if codes[-1] != 3:
            break
        fake.finish("failed")

    assert codes[-1] == 1
    results = read_results(tmp_path / "out.jsonl")
    assert {r["status"] for r in results} == {"failed"}
    assert results[0]["error"] == "gave up after 2 attempt(s): batch rejected: too many"
    # Split down to one request a batch, then two attempts each.
    assert len(fake.batches) < 40


def test_the_token_budget_must_not_be_negative(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    inp = write_requests(chat("a"))
    with pytest.raises(SystemExit) as exit_:
        main(args(inp, tmp_path, "--max-queued-tokens", "-1"), OpenAIBatches(FakeOpenAI().client()))
    assert exit_.value.code == 2


def test_batch_files_are_deleted_once_the_results_are_recorded(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    def behavior(custom_id: str, body: dict[str, Any]) -> dict[str, Any]:
        if custom_id == "a":
            return openai_ok(custom_id, body)
        return openai_http(custom_id, 400, "invalid_value")

    fake = FakeOpenAI(behavior)
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a", "b"))
    main(args(inp, tmp_path), provider)
    assert len(fake.files) == 1
    fake.finish()
    assert {"output_file_id", "error_file_id"} <= set(fake.batches["batch_1"])

    assert main(args(inp, tmp_path), provider) == 1

    assert fake.files == {}
    assert [r["status"] for r in read_results(tmp_path / "out.jsonl")] == ["succeeded", "failed"]


def test_keep_files_leaves_batch_files_in_place(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))
    main(args(inp, tmp_path, "--keep-files"), provider)
    fake.finish()

    assert main(args(inp, tmp_path, "--keep-files"), provider) == 0

    assert len(fake.files) == 2  # input and output


def test_the_input_file_of_a_rejected_batch_is_deleted(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    fake.batch_errors = [{"code": "invalid_json_line", "message": "bad", "line": 1}]
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))
    main(args(inp, tmp_path), provider)
    fake.finish("failed")

    assert main(args(inp, tmp_path), provider) == 1

    assert fake.files == {}


def test_the_upload_behind_a_refused_create_is_deleted(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    fake.create_status = 400
    inp = write_requests(chat("a"))

    assert main(args(inp, tmp_path), OpenAIBatches(fake.client())) == 2

    assert fake.files == {}


def test_a_file_that_cannot_be_deleted_is_reported_without_failing_the_job(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))
    main(args(inp, tmp_path), provider)
    fake.finish()
    fake.delete_status = 500

    assert main(args(inp, tmp_path), provider) == 0

    err = capsys.readouterr().err
    assert "could not delete OpenAI file file-1" in err
    assert "file-out-batch_1" in err
    assert len(fake.files) == 2


def test_a_file_already_deleted_by_hand_is_not_reported(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeOpenAI()
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))
    main(args(inp, tmp_path), provider)
    del fake.files["file-1"]
    fake.finish()

    assert main(args(inp, tmp_path), provider) == 0

    assert "warning" not in capsys.readouterr().err
    assert fake.files == {}


def test_results_with_non_latin_text_come_back_intact(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    def answer(custom_id: str, body: dict[str, Any]) -> dict[str, Any]:
        result = openai_ok(custom_id, body)
        result["response"]["body"]["choices"][0]["message"]["content"] = "日本語の答え, ünïcødé"
        return result

    fake = FakeOpenAI(answer)
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a", "b"))

    assert main(args(inp, tmp_path), provider) == 3
    fake.finish()
    assert main(args(inp, tmp_path), provider) == 0
    results = read_results(tmp_path / "out.jsonl")
    contents = [r["response"]["choices"][0]["message"]["content"] for r in results]
    assert contents == ["日本語の答え, ünïcødé"] * 2


def test_a_failed_upload_search_does_not_stop_the_run(
    tmp_path: Path, write_requests: WriteRequests
) -> None:
    fake = FakeOpenAI()
    fake.create_status = 500
    provider = OpenAIBatches(fake.client())
    inp = write_requests(chat("a"))
    assert main(args(inp, tmp_path), provider) == 4

    handle = fake.handle

    def no_listing(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET" and request.url.path == "/v1/files":
            return httpx2.Response(503, json={"error": {"message": "down", "code": None}})
        return handle(request)

    fake.handle = no_listing  # type: ignore[method-assign]
    assert main(args(inp, tmp_path), OpenAIBatches(fake.client())) == 3
    assert len(fake.batches) == 1
