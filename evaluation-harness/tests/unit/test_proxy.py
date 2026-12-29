"""Tests of the LLM proxy on a fake provider: no network, no key and no money."""

import json
from datetime import date
from pathlib import Path

import httpx2
import pytest
from pydantic import JsonValue, SecretStr
from starlette.testclient import TestClient

from evalharness.proxy.app import build_proxy
from evalharness.proxy.faults import FaultKind, fault_of, fault_suffix
from evalharness.proxy.keys import repetition_of, repetition_suffix, request_key
from evalharness.proxy.ledger import read_ledger
from evalharness.proxy.prices import Price, TokenUsage, call_cost
from evalharness.settings import ProxySettings

REAL_KEY = "sk-real-key-of-the-proxy"
APP_PLACEHOLDER = "key-held-by-the-proxy"
ROUTE = "/v1/responses"
REQUEST = {"model": "gpt-5.4-mini", "input": "How many barges does each player receive?"}
# The shape of a reply as the types of the OpenAI client describe it.
REPLY = {
    "model": "gpt-5.4-mini-2026-03-17",
    "output": [],
    "usage": {
        "input_tokens": 1000,
        "input_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 0},
        "output_tokens": 100,
        "output_tokens_details": {"reasoning_tokens": 40},
        "total_tokens": 1100,
    },
}
REPLY_COST = 0.001065


class FakeProvider:
    """Stands for the model provider: gives the planned replies in turn and remembers every call."""

    def __init__(self, *replies: httpx2.Response | httpx2.TransportError) -> None:
        """Keep the replies or transport errors to give; without any, every call gets the normal reply."""
        self.replies = list(replies)
        self.calls: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        """Remember the call and answer it, or fail the way the network would."""
        self.calls.append(request)
        reply = self.replies.pop(0) if self.replies else httpx2.Response(200, json=REPLY)
        if isinstance(reply, httpx2.TransportError):
            raise reply
        return reply


def settings_for(folder: Path, mode: str) -> ProxySettings:
    """Build proxy settings that keep the recordings and the ledger in ``folder``."""
    return ProxySettings.model_validate(
        {
            "mode": mode,
            "upstream_api_key": SecretStr(REAL_KEY),
            "cassette_dir": folder / "cassettes",
            "ledger_file": folder / "ledger.jsonl",
        }
    )


def call_proxy(
    folder: Path, mode: str, provider: FakeProvider, *bodies: dict[str, str], request_id: str = "case-1"
) -> list[httpx2.Response]:
    """Send ``bodies`` to one proxy in ``mode``, the way the app sends them, and return the replies."""
    headers = {"X-Request-ID": request_id, "Authorization": f"Bearer {APP_PLACEHOLDER}"}
    with TestClient(build_proxy(settings_for(folder, mode), httpx2.MockTransport(provider))) as client:
        return [client.post(ROUTE, json=body, headers=headers) for body in bodies]


@pytest.mark.covers("US-010", "AC-1")
def test_a_call_adds_a_ledger_line_with_tokens_by_type_and_cost(tmp_path: Path) -> None:
    """Sends one new call in record mode and reads the one line it leaves in the ledger.

    What it checks: the line holds the request id of the app, the model asked for and the model that answered,
    the tokens of each type and the cost.
    What it tells: a pass means the numbers of later cost reports come from the right fields of a reply. A failure
    points to the reading of the reply or to the building of the line.
    Why it is worth having: mixed-up fields give a believable wrong cost, and nothing else reads these numbers.
    """
    call_proxy(tmp_path, "record", FakeProvider(), REQUEST)

    [line] = read_ledger(tmp_path / "ledger.jsonl")
    tokens = (line.input_tokens, line.cached_tokens, line.output_tokens, line.reasoning_tokens)
    assert (line.request_id, line.source, line.status) == ("case-1", "upstream", 200), f"wrong call data: {line}"
    assert (line.model_requested, line.model_returned) == ("openai/gpt-5.4-mini", REPLY["model"]), f"models: {line}"
    assert tokens == (1000, 200, 100, 40), f"tokens read from the wrong fields: {tokens}"
    assert line.cost_usd == pytest.approx(REPLY_COST), f"wrong cost: {line.cost_usd}"


@pytest.mark.covers("US-010", "AC-2")
def test_replay_answers_from_the_recording_without_calling_the_provider(tmp_path: Path) -> None:
    """Records one call, then sends it again to a proxy in replay mode.

    What it checks: the second proxy returns the recorded body and never calls the provider.
    What it tells: a pass means a replayed run needs no network, no key and no money. A failure points to the
    search for a recording.
    Why it is worth having: a replay that quietly calls the provider spends money and gives an unstable test.
    """
    [recorded] = call_proxy(tmp_path, "record", FakeProvider(), REQUEST)
    provider = FakeProvider()

    [replayed] = call_proxy(tmp_path, "replay", provider, REQUEST)

    assert replayed.content == recorded.content, f"replay changed the reply: {replayed.text}"
    assert provider.calls == [], f"replay called the provider {len(provider.calls)} times"


@pytest.mark.covers("US-010", "AC-3")
def test_replay_without_a_recording_answers_replay_miss_and_calls_nobody(tmp_path: Path) -> None:
    """Sends a call that was never recorded to a proxy in replay mode.

    What it checks: the reply is 404 with the type "replay_miss", the provider gets no call and the ledger shows it.
    What it tells: a pass means a changed request is seen at once. A failure points to the branch of the mode, or
    to a status the client would repeat: it repeats every status from 500 up, so one miss would become three calls.
    Why it is worth having: a miss is the only signal that a recording no longer matches the app's request.
    """
    provider = FakeProvider()

    [reply] = call_proxy(tmp_path, "replay", provider, REQUEST)

    assert reply.status_code == 404, f"a miss must be a status the client does not repeat, got {reply.status_code}"
    assert reply.json() == {"error": {"type": "replay_miss"}}, f"a miss must be named: {reply.text}"
    assert provider.calls == [], f"a miss called the provider {len(provider.calls)} times"
    [line] = read_ledger(tmp_path / "ledger.jsonl")
    assert (line.source, line.error) == ("miss", "replay_miss"), f"the ledger hides the miss: {line}"


@pytest.mark.covers("US-010", "AC-4")
def test_the_key_follows_the_content_of_the_request_and_not_its_field_order() -> None:
    """Compares the keys of the same body in another field order and of a body with one nested value changed.

    What it checks: the first pair has one key, the second pair has two.
    What it tells: a pass means a recording fits only the request it was made for. A failure points to the
    canonical form in the key.
    Why it is worth having: without it a changed passage could get an old reply, or an updated library that orders
    fields differently would turn every recording into a miss.
    """
    body = {"model": "m", "input": [{"role": "user", "content": "question"}]}
    reordered = {"input": [{"content": "question", "role": "user"}], "model": "m"}
    changed = {"model": "m", "input": [{"role": "user", "content": "another question"}]}

    key = request_key("surface", json.dumps(body).encode())

    assert key == request_key("surface", json.dumps(reordered).encode()), "field order changed the key"
    assert key != request_key("surface", json.dumps(changed).encode()), "a changed value kept the same key"


@pytest.mark.covers("US-010", "AC-5")
def test_record_pays_once_for_the_same_request(tmp_path: Path) -> None:
    """Sends the same call twice to a proxy in record mode.

    What it checks: the provider gets one call and the second answer is marked as coming from the recording.
    What it tells: a pass means a larger question set does not pay again for the old questions. A failure points
    to the order of the checks in the proxy.
    Why it is worth having: double payment shows up nowhere else until the monthly budget is gone.
    """
    provider = FakeProvider()

    call_proxy(tmp_path, "record", provider, REQUEST, REQUEST)

    assert len(provider.calls) == 1, f"the same request reached the provider {len(provider.calls)} times"
    sources = [line.source for line in read_ledger(tmp_path / "ledger.jsonl")]
    assert sources == ["upstream", "cassette"], f"wrong sources in the ledger: {sources}"


@pytest.mark.covers("US-010", "AC-9")
def test_each_repetition_of_a_request_gets_its_own_recording(tmp_path: Path) -> None:
    """Sends the same call in record mode as the first repetition, as the second ("<id>.rep2"), and as the first
    again under another request id.

    What it checks: the provider is called for the first and for the second repetition, and the third call is
    served from the recording of the first.
    What it tells: a pass means a repeated answer run gets a new answer from the model for every repetition, while
    the first repetition still uses the recordings of a run made without repetitions. A failure points to how the
    proxy reads the mark or builds the key: either every repetition gets the first answer again, so the flip rate is
    always zero, or every call is new, so recordings are paid for again.
    Why it is worth having: a repeated run that only replays its first answers looks perfectly stable and costs
    nothing, so nothing else would show the mistake.
    """
    provider = FakeProvider()

    call_proxy(tmp_path, "record", provider, REQUEST, request_id="case-1")
    call_proxy(tmp_path, "record", provider, REQUEST, request_id="case-2.rep2")
    call_proxy(tmp_path, "record", provider, REQUEST, request_id="case-3")

    sources = [line.source for line in read_ledger(tmp_path / "ledger.jsonl")]
    assert sources == ["upstream", "upstream", "cassette"], f"repetitions shared or split recordings: {sources}"


@pytest.mark.parametrize(
    ("request_id", "repetition"),
    [(None, 1), ("3f2a", 1), ("3f2a.rep2", 2), ("3f2a.rep12", 12), ("3f2a.rep0", 1), ("3f2a.rep2.x", 1)],
)
def test_the_repetition_is_read_from_the_end_of_the_request_id(request_id: str | None, repetition: int) -> None:
    """Reads the repetition from request ids with and without a mark, with a two-digit mark and with marks that are
    not at the end or not a repetition.

    What it checks: only ".rep<n>" at the very end, n from 1, counts; anything else is the first repetition.
    What it tells: a pass means a run of ten or more repetitions keeps them apart and an id that only contains the
    mark is not taken for a repetition. A failure points to the pattern in the proxy's key module.
    Why it is worth having: the runner and the proxy agree only through this mark; a mark read wrongly sends two
    repetitions to one recording without any error.
    """
    assert repetition_of(request_id) == repetition, f"{request_id!r} read as repetition {repetition_of(request_id)}"


def test_the_runner_marks_every_repetition_so_the_proxy_reads_it_back() -> None:
    """Marks request ids for repetitions 1 to 12 the way the runner does and reads them back the way the proxy does.

    What it checks: every repetition is read back as itself.
    What it tells: a pass means the two sides of the mark agree. A failure points to a change made on one side
    only, the runner's suffix or the proxy's pattern.
    Why it is worth having: the proxy's test above reads hand-written ids, so it would still pass after the runner
    started writing the mark in another form.
    """
    read = [repetition_of("3f2a" + repetition_suffix(n)) for n in range(1, 13)]

    assert read == list(range(1, 13)), f"marked repetitions were read back as {read}"


@pytest.mark.covers("US-010", "AC-7")
@pytest.mark.parametrize("status", [401, 429, 500])
def test_a_failed_reply_is_not_recorded(status: int, tmp_path: Path) -> None:
    """Gets a failed reply from the provider, then sends the same call again in record mode.

    What it checks: the app gets the provider's status, and the second call goes to the provider again instead of a
    recording. The statuses stand for a wrong key, a rate limit and a fault of the provider.
    What it tells: a pass means only real answers are kept. A failure points to the status check before saving.
    Why it is worth having: recording with the placeholder key of the example file gives a 401, and a kept failure
    would be replayed for ever as if it were the provider's answer.
    """
    provider = FakeProvider(httpx2.Response(status, json={"error": {"message": "failed"}}))

    first, second = call_proxy(tmp_path, "record", provider, REQUEST, REQUEST)

    assert first.status_code == status, f"the provider's status must reach the app, got {first.status_code}"
    assert second.status_code == 200, f"the failure was kept as a recording, got {second.status_code}"
    assert len(provider.calls) == 2, f"expected a new call after the failure, got {len(provider.calls)}"


@pytest.mark.covers("US-010", "AC-1")
def test_a_provider_that_cannot_be_reached_leaves_a_ledger_line(tmp_path: Path) -> None:
    """Sends a call in record mode to a provider that times out.

    What it checks: the app gets 502 with the type "upstream_unreachable", and the ledger names the error.
    What it tells: a pass means a failed call is counted too. A failure points to the handling of network errors.
    Why it is worth having: a call that timed out may still be billed, so the ledger must not stay silent about it.
    """
    provider = FakeProvider(httpx2.ConnectTimeout("timed out"))

    [reply] = call_proxy(tmp_path, "record", provider, REQUEST)

    assert reply.status_code == 502, f"expected a failure the client may repeat, got {reply.status_code}"
    assert reply.json() == {"error": {"type": "upstream_unreachable"}}, f"the failure must be named: {reply.text}"
    [line] = read_ledger(tmp_path / "ledger.jsonl")
    assert (line.source, line.error) == ("upstream", "ConnectTimeout"), f"the ledger hides the failure: {line}"


@pytest.mark.covers("US-010", "AC-6")
def test_the_real_key_goes_to_the_provider_and_into_no_file(tmp_path: Path) -> None:
    """Records one call that arrives with the app's placeholder key.

    What it checks: the provider gets the real key, and neither key is in the recording or in the ledger.
    What it tells: a pass means recordings are safe to commit. A failure points to the headers of the proxy.
    Why it is worth having: recordings go into a public repository, and a key there cannot be taken back.
    """
    provider = FakeProvider()

    call_proxy(tmp_path, "record", provider, REQUEST)

    sent = provider.calls[0].headers["Authorization"]
    assert sent == f"Bearer {REAL_KEY}", f"the provider must get the proxy's key, got {sent}"
    written = "".join(path.read_text(encoding="utf-8") for path in tmp_path.rglob("*") if path.is_file())
    assert REAL_KEY not in written, "the real key was written to a file"
    assert APP_PLACEHOLDER not in written, "a request header was written to a file"


@pytest.mark.covers("US-010", "AC-8")
def test_a_paid_reply_the_proxy_cannot_read_is_kept_and_not_paid_for_again(tmp_path: Path) -> None:
    """Gets a successful reply of an unknown shape, then sends the same call again in record mode.

    What it checks: the app gets the reply, the ledger names the problem, and the provider is called only once.
    What it tells: a pass means a changed reply format costs one call. A failure points to the order of saving and
    reading in the proxy.
    Why it is worth having: if reading came first, the proxy would answer 500, the client would repeat the call
    and every repeat would be paid for.
    """
    unknown = httpx2.Response(200, json={"unexpected": True})
    provider = FakeProvider(unknown)

    first, _ = call_proxy(tmp_path, "record", provider, REQUEST, REQUEST)

    assert first.json() == {"unexpected": True}, f"the reply must reach the app, got {first.text}"
    assert len(provider.calls) == 1, f"a paid reply was lost, the provider got {len(provider.calls)} calls"
    errors = [line.error for line in read_ledger(tmp_path / "ledger.jsonl")]
    assert errors == ["unreadable_reply", "unreadable_reply"], f"the ledger hides the problem: {errors}"


def test_cached_input_costs_its_own_price() -> None:
    """Prices a call whose input came partly from the provider's cache.

    What it checks: cached tokens cost the cached price, the rest of the input the full price, and reasoning tokens
    are not added on top of the output.
    What it tells: a pass means the ledger's cost follows the provider's bill. A failure points to ``call_cost``.
    Why it is worth having: a wrong formula gives a believable number, and budget decisions rest on it.
    """
    prices = {"p/m": Price(input=1.0, cached_input=0.1, output=2.0, checked_on=date(2026, 10, 30))}

    cost = call_cost(prices, "p/m", TokenUsage(input=1_000_000, cached=400_000, output=1_000_000, reasoning=500_000))

    assert cost == pytest.approx(0.6 + 0.04 + 2.0), f"wrong cost: {cost}"


def test_a_model_without_a_price_has_no_cost_rather_than_zero() -> None:
    """Prices a call of a model that is not in the table.

    What it checks: the cost is ``None``, not 0.
    What it tells: a pass means a missing price stays visible. A failure points to ``call_cost``.
    Why it is worth having: a model changed in configuration must not look free in the ledger.
    """
    assert call_cost({}, "p/unknown", TokenUsage(input=10, cached=0, output=10, reasoning=0)) is None


@pytest.mark.parametrize("key", [None, ""])
def test_record_mode_stops_at_start_without_a_key(key: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Builds the settings in record mode with no key and with the empty key Compose passes for an unset variable.

    What it checks: both stop with a message that names the variable.
    What it tells: a pass means a missing key is seen at start. A failure points to the check in the settings.
    Why it is worth having: otherwise the first call fails with a 401 that looks like a fault of the app.
    """
    monkeypatch.delenv("EVAL_PROXY_UPSTREAM_API_KEY", raising=False)
    values = {"mode": "record"} if key is None else {"mode": "record", "upstream_api_key": key}

    with pytest.raises(ValueError, match="EVAL_PROXY_UPSTREAM_API_KEY"):
        ProxySettings.model_validate(values)


@pytest.mark.covers("US-016", "AC-8")
@pytest.mark.parametrize(
    ("kind", "status"),
    [
        pytest.param("rate_limited", 429, id="rate-limit"),
        pytest.param("spend_limit", 429, id="spend-limit"),
        pytest.param("server_error", 500, id="server-error"),
        pytest.param("empty_output", 200, id="empty-output"),
        pytest.param("truncated_body", 200, id="truncated-body"),
    ],
)
def test_a_call_marked_for_a_fault_gets_it_without_reaching_the_provider(
    kind: FaultKind, status: int, tmp_path: Path
) -> None:
    """Sends one call whose request id carries a fault mark, in record mode, where a plain call would be paid.

    What it checks: the app gets the fault's status, the provider gets no call, nothing is recorded, and the ledger
    line says the fault answered.
    What it tells: a pass means a test can make the provider fail at no cost and without a recording that a later
    run would replay. A failure points to the order in the proxy: the mark must be read before anything else.
    Why it is worth having: the api tests of failure labels rely on it, and a mark read too late would make them pay
    for real calls, or replay a stored answer and pass for the wrong reason.
    """
    provider = FakeProvider()

    [reply] = call_proxy(tmp_path, "record", provider, REQUEST, request_id=f"case-1{fault_suffix(kind)}")

    assert reply.status_code == status, f"expected the {kind} status {status}, got {reply.status_code}: {reply.text}"
    assert provider.calls == [], f"a call marked for a fault reached the provider: {provider.calls}"
    assert not (tmp_path / "cassettes").exists() or not any((tmp_path / "cassettes").iterdir()), "a fault was recorded"
    [line] = read_ledger(tmp_path / "ledger.jsonl")
    assert (line.source, line.status) == ("fault", status), f"the ledger must name the fault: {line}"


@pytest.mark.covers("US-016", "AC-1")
def test_the_ledger_keeps_the_providers_error_code(tmp_path: Path) -> None:
    """Gets a 429 with the code of a spending limit from the provider and reads the ledger line of the call.

    What it checks: the line holds the provider's error code next to the status.
    What it tells: a pass means a spending limit can be told from a rate limit, which share the status. A failure
    points to the reading of error replies.
    Why it is worth having: the two need opposite actions (raise the limit or wait), and only the code says which.
    """
    body = {"error": {"message": "limit", "type": None, "code": "project_spend_limit_exceeded"}}
    provider = FakeProvider(httpx2.Response(429, json=body))

    call_proxy(tmp_path, "record", provider, REQUEST)

    [line] = read_ledger(tmp_path / "ledger.jsonl")
    assert (line.status, line.error) == (429, "project_spend_limit_exceeded"), f"the code was lost: {line}"


def test_an_unknown_fault_mark_is_refused() -> None:
    """Reads a request id marked with a fault the proxy does not know.

    What it checks: the mark raises instead of being ignored.
    What it tells: a pass means a typo in a test's fault stops that test. A failure means the call would go to the
    provider as a plain call and the test would check a real reply under a fault's name.
    """
    with pytest.raises(ValueError, match="unknown fault"):
        fault_of("case-1.fault-rate_limit")


@pytest.mark.covers("US-019", "AC-8")
def test_a_call_marked_fresh_reaches_the_provider_although_it_was_recorded_and_is_not_recorded(
    tmp_path: Path,
) -> None:
    """Records one call in record mode, then sends the same call twice marked fresh ("<id>.fresh").

    What it checks: both fresh calls reach the provider instead of the recording, and the recording stays the one
    of the first call.
    What it tells: a pass means an experiment that asks every question anew gets new answers of the model, so its run
    without a mutant at the end can show how much the answers vary. A failure points to the order in the proxy: the
    recordings were read, or written, for a fresh call.
    Why it is worth having: a replayed answer is identical every time; the answer checks of the mutant experiment
    would then see no noise at all and the false-alarm row would say nothing, without any error.
    """
    provider = FakeProvider()

    call_proxy(tmp_path, "record", provider, REQUEST, request_id="case-1")
    # The fresh call has the same key, so a recording of it would replace this file: its content is compared.
    recorded = {path.name: path.read_bytes() for path in (tmp_path / "cassettes").iterdir()}
    call_proxy(tmp_path, "record", provider, REQUEST, REQUEST, request_id="case-2.fresh")

    sources = [line.source for line in read_ledger(tmp_path / "ledger.jsonl")]
    assert sources == ["upstream", "upstream", "upstream"], f"fresh calls were served from a recording: {sources}"
    after = {path.name: path.read_bytes() for path in (tmp_path / "cassettes").iterdir()}
    assert after == recorded, f"a fresh call was recorded: files {sorted(recorded)} -> {sorted(after)}"


def test_a_call_marked_fresh_never_reaches_the_provider_in_replay_mode(tmp_path: Path) -> None:
    """Sends one call marked fresh to a proxy in replay mode.

    What it checks: the call is answered as a replay miss and the provider gets nothing.
    What it tells: a pass means the fresh mark only skips the recordings; replay mode still never pays. A failure
    points to a fresh call that bypasses the replay guard.
    Why it is worth having: CI and the harness tests run the proxy in replay mode with no budget; a fresh mark left
    in a run there would spend money on every call.
    """
    provider = FakeProvider()

    [reply] = call_proxy(tmp_path, "replay", provider, REQUEST, request_id="case-1.fresh")

    assert provider.calls == [], f"replay mode called the provider for a fresh call: {provider.calls}"
    assert reply.status_code == 404, f"expected a replay miss, got {reply.status_code}: {reply.text}"


def test_the_ledger_names_the_instructions_and_tools_apart_from_the_message(tmp_path: Path) -> None:
    """Sends four requests: a message, another message with the same instructions and tools, then a changed tool
    description, then changed instructions. Expects one hash for the first two and a new one for each change.

    What a failure tells: a run cannot prove which tool descriptions the model was given, so a changed description
    would look like the same tutor choosing worse.
    """

    def body(message: str, tool: str = "Search the course.", system: str = "You are a tutor.") -> dict[str, JsonValue]:
        """Build a request the way the app's client sends it: the instructions are the first item of the input."""
        return {
            "model": "gpt-5.4-mini",
            "input": [{"role": "system", "content": system}, {"role": "user", "content": message}],
            "tools": [{"type": "function", "name": "search", "description": tool}],
        }

    bodies = [body("Hi"), body("What is a barge?"), body("Hi", tool="Find things."), body("Hi", system="Be brief.")]
    with TestClient(build_proxy(settings_for(tmp_path, "record"), httpx2.MockTransport(FakeProvider()))) as client:
        for request in bodies:
            client.post(ROUTE, json=request)

    first, second, other_tool, other_system = (line.prompt_sha256 for line in read_ledger(tmp_path / "ledger.jsonl"))
    assert first == second, "the learner's message changed the hash of the instructions and tools"
    assert len({first, other_tool, other_system}) == 3, f"a change was not seen: {first}, {other_tool}, {other_system}"
