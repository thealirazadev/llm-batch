from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from llm_batch.cli import main
from llm_batch.providers import AnthropicBatches, OpenAIBatches
from llm_batch.requests import InputError, Request, chunks
from tests.conftest import WriteRequests, anthropic_params
from tests.fakes import FakeAnthropic, FakeOpenAI, anthropic_ok


def run_args(inp: Path, tmp: Path, provider: str = "anthropic") -> list[str]:
    state, out = str(tmp / "job.db"), str(tmp / "out.jsonl")
    return ["run", str(inp), "--provider", provider, "--state", state, "--out", out]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json\n", "line 1: not valid JSON"),
        ("[1]\n", "line 1: expected an object"),
        ('{"id": "has space", "params": {"model": "m"}}\n', "line 1: 'id' must be"),
        ('{"id": "' + "x" * 65 + '", "params": {"model": "m"}}\n', "line 1: 'id' must be"),
        ('{"id": "a", "params": {}}\n', "line 1: 'params' must be an object with a 'model'"),
        ('{"id": "a", "params": {"model": "m", "stream": true}}\n', "cannot stream"),
        ("\n\n", "has no requests"),
        (
            '{"id": "a", "params": {"model": "m", "max_tokens": 9, "messages": []}}\n\n'
            '{"id": "a", "params": {"model": "m"}}\n',
            "line 3: id 'a' appears more than once",
        ),
        ('{"id": "a", "params": {"model": "m", "messages": []}}\n', "integer 'max_tokens'"),
        ('{"id": "a", "params": {"model": "m", "max_tokens": 1}}\n', "a 'messages' list"),
        # The SDKs refuse to send these (they are not JSON), after the request was reserved.
        (
            '{"id": "a", "params": {"model": "m", "max_tokens": 9, "temperature": NaN}}\n',
            "line 1: NaN is not a JSON number",
        ),
        ('{"id": "a", "params": {"model": "m", "x": [-Infinity]}}\n', "-Infinity is not"),
    ],
)
def test_bad_input_is_reported_by_line_before_anything_is_sent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str, message: str
) -> None:
    inp = tmp_path / "in.jsonl"
    inp.write_text(content)
    fake = FakeAnthropic()

    assert main(run_args(inp, tmp_path), AnthropicBatches(fake.client())) == 2
    assert message in capsys.readouterr().err
    assert fake.batches == {}


def test_chunks_respect_the_byte_limit_and_refuse_a_request_that_cannot_fit() -> None:
    items = [Request(str(i), {"model": "m", "text": "x" * 50}) for i in range(4)]
    size = len(items[0].body) + 10

    assert [len(g) for g in chunks(items, 100, size * 2, line_bytes=10)] == [2, 2]
    with pytest.raises(InputError, match="larger than one batch allows"):
        list(chunks(items, 100, size - 1, line_bytes=10))


def test_a_state_file_is_tied_to_its_provider(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = write_requests([{"id": "a", "params": anthropic_params()}])
    main(run_args(inp, tmp_path), AnthropicBatches(FakeAnthropic().client()))

    assert main(run_args(inp, tmp_path, "openai"), OpenAIBatches(FakeOpenAI().client())) == 2
    assert "belongs to a anthropic job" in capsys.readouterr().err


def test_status_reports_counts_and_tokens_and_exits_3_while_running(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeAnthropic()
    provider = AnthropicBatches(fake.client())
    inp = write_requests([{"id": i, "params": anthropic_params()} for i in "ab"])
    main(run_args(inp, tmp_path), provider)
    capsys.readouterr()

    assert main(["status", "--state", str(tmp_path / "job.db")]) == 3
    assert "2 submitted" in capsys.readouterr().err

    fake.finish()
    main(run_args(inp, tmp_path), provider)
    capsys.readouterr()
    assert main(["status", "--state", str(tmp_path / "job.db")]) == 0
    assert capsys.readouterr().err == "2 succeeded\ntokens: 20 in, 8 out\n"


def test_status_without_a_state_file_is_an_error(tmp_path: Path) -> None:
    assert main(["status", "--state", str(tmp_path / "none.db")]) == 2
    assert not (tmp_path / "none.db").exists()


@pytest.mark.parametrize("flag", [["--max-attempts", "0"], ["--poll-seconds", "0"]])
def test_limits_must_be_positive(
    tmp_path: Path, write_requests: WriteRequests, flag: list[str]
) -> None:
    inp = write_requests([{"id": "a", "params": anthropic_params()}])
    with pytest.raises(SystemExit) as exit_:
        main([*run_args(inp, tmp_path), *flag])
    assert exit_.value.code == 2


def test_the_default_providers_read_their_keys_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_batch.cli import make_provider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    assert make_provider("anthropic").name == "anthropic"
    assert make_provider("openai").name == "openai"


def test_status_counts_tokens_read_from_and_written_to_the_prompt_cache_as_input(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    # Anthropic's input_tokens leaves out cached tokens; a cache field may also come back null.
    def cached(custom_id: str, params: dict[str, Any]) -> dict[str, Any]:
        result = anthropic_ok(custom_id, params)
        result["message"]["usage"] = {
            "input_tokens": 10,
            "output_tokens": 4,
            "cache_creation_input_tokens": 200 if custom_id == "a" else None,
            "cache_read_input_tokens": 0 if custom_id == "a" else 200,
        }
        return result

    fake = FakeAnthropic(cached)
    provider = AnthropicBatches(fake.client())
    inp = write_requests([{"id": i, "params": anthropic_params()} for i in "ab"])
    main(run_args(inp, tmp_path), provider)
    fake.finish()
    main(run_args(inp, tmp_path), provider)
    capsys.readouterr()

    assert main(["status", "--state", str(tmp_path / "job.db")]) == 0
    assert capsys.readouterr().err == "2 succeeded\ntokens: 420 in, 8 out\n"


@pytest.mark.parametrize(("provider", "key"), [("anthropic", "ANTHROPIC"), ("openai", "OPENAI")])
def test_a_missing_api_key_is_reported_before_any_request_is_reserved(
    tmp_path: Path,
    write_requests: WriteRequests,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    key: str,
) -> None:
    # Anthropic's client only notices at the first call, after requests were marked as sent,
    # and the next run would then stop as if a batch had been lost.
    for name in list(os.environ):
        if name.startswith(key):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))  # no saved profile either
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    inp = write_requests([{"id": "a", "params": anthropic_params()}])

    assert main(run_args(inp, tmp_path, provider)) == 2
    assert f"{key}_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "job.db").exists()


def test_a_file_that_is_not_a_state_file_is_reported_not_crashed_on(
    tmp_path: Path, write_requests: WriteRequests, capsys: pytest.CaptureFixture[str]
) -> None:
    inp = write_requests([{"id": "a", "params": anthropic_params()}])
    state = tmp_path / "notes.txt"
    state.write_text("this is not a database\n" * 20)
    provider = AnthropicBatches(FakeAnthropic().client())

    base = ["run", str(inp), "--provider", "anthropic", "--state", str(state)]
    assert main([*base, "--out", str(tmp_path / "out.jsonl")], provider) == 2
    assert "not a usable state file" in capsys.readouterr().err
    assert main(["status", "--state", str(state)]) == 2
    assert "not a usable state file" in capsys.readouterr().err
    assert state.read_text().startswith("this is not a database")


@pytest.mark.parametrize("target", ["input", "state"])
def test_results_are_never_written_over_the_input_or_the_state_file(
    tmp_path: Path, write_requests: WriteRequests, target: str
) -> None:
    inp = write_requests([{"id": "a", "params": anthropic_params()}])
    state = tmp_path / "job.db"
    out = inp if target == "input" else state
    before = inp.read_bytes()
    base = ["run", str(inp), "--provider", "anthropic", "--state", str(state)]

    with pytest.raises(SystemExit) as exit_info:
        main([*base, "--out", str(out)], AnthropicBatches(FakeAnthropic().client()))
    assert exit_info.value.code == 2
    assert inp.read_bytes() == before
    assert not state.exists()


@pytest.mark.parametrize("seconds", ["nan", "inf"])
def test_a_poll_interval_that_is_not_a_finite_number_is_refused(
    tmp_path: Path, write_requests: WriteRequests, seconds: str
) -> None:
    inp = write_requests([{"id": "a", "params": anthropic_params()}])
    base = ["run", str(inp), "--provider", "anthropic", "--state", str(tmp_path / "j.db")]

    with pytest.raises(SystemExit) as exit_info:
        main([*base, "--out", str(tmp_path / "o.jsonl"), "--poll-seconds", seconds])
    assert exit_info.value.code == 2
