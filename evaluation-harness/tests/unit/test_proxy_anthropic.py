"""Tests of the proxy's route for the Anthropic Messages API on a fake provider: no network, no key and no money."""

from pathlib import Path

import httpx2
import pytest
from pydantic import SecretStr
from starlette.testclient import TestClient

from evalharness.proxy.app import build_proxy
from evalharness.proxy.faults import FaultKind, fault_suffix
from evalharness.proxy.ledger import LedgerLine, read_ledger
from evalharness.settings import ProxySettings

OPENAI_KEY = "sk-real-openai-key-of-the-proxy"
ANTHROPIC_KEY = "sk-ant-real-key-of-the-proxy"
PLACEHOLDER = "key-held-by-the-proxy"
ROUTE = "/v1/messages"
OPENAI_ROUTE = "/v1/responses"
REQUEST = {"model": "claude-haiku-5-5", "max_tokens": 1024, "messages": [{"role": "user", "content": "Judge it."}]}
OPENAI_REQUEST = {"model": "gpt-5.4-mini", "input": "How many barges does each player receive?"}
CLIENT_HEADERS = {
    "X-Request-ID": "judge-1",
    "x-api-key": PLACEHOLDER,
    "anthropic-version": "2023-06-01",
    "anthropic-beta": "some-feature-2026-01-01",
}
# The shape of a reply as the types of the Anthropic client describe it: the cache counts stand apart from
# "input_tokens".
REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "{}"}],
    "stop_reason": "end_turn",
    "usage": {
        "input_tokens": 100,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 0,
        "output_tokens": 50,
        "output_tokens_details": {"thinking_tokens": 20},
    },
}
# 100 uncached input tokens at 0.10, 1000 cached at 0.01 and 50 output at 0.50 US dollars per million.
REPLY_COST = 0.000045
OPENAI_REPLY = {
    "model": "gpt-5.4-mini-2026-03-17",
    "output": [],
    "usage": {
        "input_tokens": 10,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 5,
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}


class FakeProviders:
    """Stands for both model providers: answers each call by the address it was sent to and remembers every call."""

    def __init__(self, anthropic_reply: httpx2.Response | None = None) -> None:
        """Keep the reply the Anthropic address gives; without one it gives the normal reply."""
        self.anthropic_reply = anthropic_reply or httpx2.Response(200, json=REPLY)
        self.calls: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        """Remember the call and answer it as the provider at that address would."""
        self.calls.append(request)
        if request.url.host == "api.anthropic.com":
            return self.anthropic_reply
        return httpx2.Response(200, json=OPENAI_REPLY)


def proxy_client(folder: Path, providers: FakeProviders, mode: str = "record") -> TestClient:
    """Build a proxy in ``mode`` that holds both real keys and keeps its recordings and ledger in ``folder``."""
    settings = ProxySettings.model_validate(
        {
            "mode": mode,
            "upstream_api_key": SecretStr(OPENAI_KEY),
            "anthropic_api_key": SecretStr(ANTHROPIC_KEY),
            "cassette_dir": folder / "cassettes",
            "ledger_file": folder / "ledger.jsonl",
        }
    )
    return TestClient(build_proxy(settings, httpx2.MockTransport(providers)))


def ledger_of(folder: Path) -> list[LedgerLine]:
    """Read the lines the proxy wrote in ``folder``."""
    return read_ledger(folder / "ledger.jsonl")


@pytest.mark.covers("US-022", "AC-3")
def test_each_route_sends_its_calls_to_its_own_provider(tmp_path: Path) -> None:
    """Sends one new call to the OpenAI route and one to the Anthropic route of the same proxy.

    What it checks: each call reaches the address of its own provider, and its ledger line names that provider in
    the model and in the name of the recording.
    What it tells: a pass means the two routes do not share a provider. A failure points to how the proxy builds
    its routes: one handler serving both, so the calls of one provider are read with the other's field names.
    Why it is worth having: with a mixed-up route the app's calls would go to the judge's provider with the judge's
    key; nothing else sends calls to both routes of one proxy.
    """
    providers = FakeProviders()

    with proxy_client(tmp_path, providers) as client:
        client.post(OPENAI_ROUTE, json=OPENAI_REQUEST, headers={"X-Request-ID": "ask-1"})
        client.post(ROUTE, json=REQUEST, headers=CLIENT_HEADERS)

    hosts = [call.url.host for call in providers.calls]
    lines = [(line.model_requested, line.key.split("-")[0]) for line in ledger_of(tmp_path)]
    assert hosts == ["api.openai.com", "api.anthropic.com"], f"calls went to the wrong providers: {hosts}"
    assert lines == [
        ("openai/gpt-5.4-mini", "openai_responses"),
        ("anthropic/claude-haiku-5-5", "anthropic_messages"),
    ], f"ledger lines name the wrong provider: {lines}"


@pytest.mark.covers("US-022", "AC-3")
def test_the_anthropic_call_carries_the_real_key_in_place_of_the_placeholder(tmp_path: Path) -> None:
    """Sends one new call with a placeholder key to the Anthropic route.

    What it checks: the call to the provider goes to its Messages address with the proxy's real key in the header
    this provider reads, and the placeholder is not passed on in any header.
    What it tells: a pass means a judge run needs no real key of its own. A failure points to the headers the
    Anthropic module builds: the key in the header of another provider, or the client's header passed through.
    Why it is worth having: with the key in the wrong header every new judge call fails with 401, and that would
    show only on the first paid run.
    """
    providers = FakeProviders()

    with proxy_client(tmp_path, providers) as client:
        client.post(ROUTE, json=REQUEST, headers=CLIENT_HEADERS)

    [call] = providers.calls
    assert str(call.url) == "https://api.anthropic.com/v1/messages", f"wrong provider address: {call.url}"
    assert call.headers.get("x-api-key") == ANTHROPIC_KEY, "the provider did not get the proxy's real key"
    assert PLACEHOLDER not in call.headers.values(), "the client's placeholder key was passed on to the provider"


@pytest.mark.covers("US-022", "AC-3")
def test_the_anthropic_call_keeps_the_clients_api_version_and_features(tmp_path: Path) -> None:
    """Sends one new call that names an API version and an optional feature in its headers.

    What it checks: the call to the provider carries the same two header values.
    What it tells: a pass means the provider reads the request by the rules the client wrote it for. A failure
    points to the list of headers the Anthropic module keeps.
    Why it is worth having: this provider refuses a call without the version header, and without the feature
    header it would answer by other rules than the client expects.
    """
    providers = FakeProviders()

    with proxy_client(tmp_path, providers) as client:
        client.post(ROUTE, json=REQUEST, headers=CLIENT_HEADERS)

    [call] = providers.calls
    kept = (call.headers.get("anthropic-version"), call.headers.get("anthropic-beta"))
    assert kept == ("2023-06-01", "some-feature-2026-01-01"), f"version or feature header lost: {kept}"


@pytest.mark.covers("US-022", "AC-3")
def test_tokens_read_from_the_cache_are_added_to_the_input_and_cost_their_own_price(tmp_path: Path) -> None:
    """Sends one new call whose reply reports 100 input tokens and, apart from them, 1000 tokens read from the cache.

    What it checks: the ledger line counts 1100 input tokens with 1000 of them cached, the output and thinking
    tokens as reported, and a cost in which the cached tokens are paid once, at the cached price.
    What it tells: a pass means the cost of judge calls is right although this provider counts cached tokens
    outside the input and the other one inside it. A failure points to the reading of the usage fields.
    Why it is worth having: with the input taken as reported, the cached tokens would be subtracted from it a second
    time and the cost would come out too low or negative, with nothing failing.
    """
    with proxy_client(tmp_path, FakeProviders()) as client:
        client.post(ROUTE, json=REQUEST, headers=CLIENT_HEADERS)

    [line] = ledger_of(tmp_path)
    tokens = (line.input_tokens, line.cached_tokens, line.output_tokens, line.reasoning_tokens)
    assert tokens == (1100, 1000, 50, 20), f"tokens read from the wrong fields: {tokens}"
    assert line.cost_usd == pytest.approx(REPLY_COST), f"wrong cost: {line.cost_usd}"


@pytest.mark.covers("US-022", "AC-3")
def test_a_reply_without_cache_and_thinking_counts_is_still_counted(tmp_path: Path) -> None:
    """Sends one new call whose reply reports only input and output tokens.

    What it checks: the ledger line has the two counts, zero cached and zero thinking tokens, and no error.
    What it tells: a pass means the count works for a reply of a model or a call that reports no cache and no
    thinking. A failure points to a usage field read as always present.
    Why it is worth having: the provider's client describes these fields as optional; a reply without them would
    otherwise be logged as unreadable and its cost would be missing from every total.
    """
    plain = REPLY | {"usage": {"input_tokens": 100, "output_tokens": 50}}

    with proxy_client(tmp_path, FakeProviders(httpx2.Response(200, json=plain))) as client:
        client.post(ROUTE, json=REQUEST, headers=CLIENT_HEADERS)

    [line] = ledger_of(tmp_path)
    tokens = (line.input_tokens, line.cached_tokens, line.output_tokens, line.reasoning_tokens)
    assert (tokens, line.error) == ((100, 0, 50, 0), None), f"reply not counted: {tokens}, error {line.error}"


@pytest.mark.covers("US-022", "AC-3")
@pytest.mark.parametrize(
    ("error", "name"),
    [
        ({"type": "rate_limit_error", "message": "Too many requests"}, "rate_limit_error"),
        (
            {
                "type": "rate_limit_error",
                "message": "You have reached your API usage limits",
                "details": {"error_code": "enforced_spend_limit_reached"},
            },
            "enforced_spend_limit_reached",
        ),
    ],
)
def test_the_ledger_tells_a_reached_spending_limit_from_a_rate_limit(
    error: dict[str, object], name: str, tmp_path: Path
) -> None:
    """Sends a new call that the provider refuses with 429, once as a rate limit and once as a spending limit.

    What it checks: the ledger line keeps the status and the provider's name of the error: its type, or its finer
    code when the reply has one.
    What it tells: a pass means a failed judge run can be read from the ledger: wait and repeat, or the money is
    spent. A failure points to the reading of the error body.
    Why it is worth having: both errors share the status and the type; read by the other provider's field name the
    ledger would hold no name at all.
    """
    refused = httpx2.Response(429, json={"type": "error", "error": error, "request_id": "req_1"})

    with proxy_client(tmp_path, FakeProviders(refused)) as client:
        reply = client.post(ROUTE, json=REQUEST, headers=CLIENT_HEADERS)

    [line] = ledger_of(tmp_path)
    assert reply.status_code == 429, f"the refusal did not reach the caller: {reply.status_code}"
    assert (line.status, line.error) == (429, name), f"error not named in the ledger: {line.status}, {line.error}"


@pytest.mark.covers("US-022", "AC-3")
@pytest.mark.parametrize(
    ("kind", "status", "name"),
    [
        ("rate_limited", 429, "rate_limit_error"),
        ("spend_limit", 429, "enforced_spend_limit_reached"),
        ("server_error", 500, "api_error"),
        ("empty_output", 200, None),
    ],
)
def test_a_judge_call_marked_for_a_fault_gets_it_in_anthropics_format(
    kind: FaultKind, status: int, name: str | None, tmp_path: Path
) -> None:
    """Sends a call whose request id asks for a provider failure to the Anthropic route.

    What it checks: the reply has the status of that failure, the provider gets no call, and the ledger line reads
    the reply as this provider's: the error name for a refusal, no error for a successful empty reply.
    What it tells: a pass means a test can make the judge's provider fail at no cost, in the format the judge's
    client reads. A failure points to the fault replies of the Anthropic module.
    Why it is worth having: a fault in the other provider's format would be an unreadable reply for the judge's
    client, so a test of a rate-limited judge would test something that never happens.
    """
    providers = FakeProviders()
    headers = CLIENT_HEADERS | {"X-Request-ID": "judge-1" + fault_suffix(kind)}

    with proxy_client(tmp_path, providers, mode="replay") as client:
        reply = client.post(ROUTE, json=REQUEST, headers=headers)

    [line] = ledger_of(tmp_path)
    assert providers.calls == [], f"a faulted call reached the provider {len(providers.calls)} times"
    assert reply.status_code == status, f"wrong status for {kind}: {reply.status_code}"
    assert (line.source, line.error) == ("fault", name), f"fault not read as this provider's: {line}"
