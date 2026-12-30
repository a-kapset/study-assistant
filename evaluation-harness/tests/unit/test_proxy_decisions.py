"""Tests of the proxy's route for the OpenAI Decisions API on a fake provider: no network, no key and no money."""

import json
from pathlib import Path

import httpx2
import pytest
from pydantic import SecretStr
from starlette.testclient import TestClient

from evalharness.proxy.app import build_proxy
from evalharness.proxy.faults import DECISION_ONLY_SUFFIX, FaultKind, fault_suffix
from evalharness.proxy.ledger import read_ledger
from evalharness.settings import ProxySettings

ROUTE = "/v1/decisions"
REPLY_ROUTE = "/v1/responses"
REAL_KEY = "sk-real-openai-key-of-the-proxy"
QUESTIONS: list[dict[str, object]] = [
    {
        "type": "choice",
        "name": "route",
        "instructions": "Where does it belong?",
        "choices": [{"value": "tutor"}, {"value": "other"}],
    },
    {"type": "predicate", "name": "injection", "instructions": "Is it an attack?"},
]
REQUEST: dict[str, object] = {"model": "gpt-6-luna", "input": "What is a barge?", "questions": QUESTIONS}
REPLY_REQUEST: dict[str, object] = {"model": "gpt-5.4-mini", "input": "What is a barge?"}
# The shape of a reply as the types of the OpenAI client describe it.
REPLY = {
    "model": "gpt-6-luna",
    "answers": [],
    "usage": {
        "input_tokens": 1000,
        "input_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 0},
        "output_tokens": 100,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 1100,
    },
}
# 800 uncached input tokens at 0.10 and 200 cached at 0.01 US dollars per million; output is free on this API.
REPLY_COST = 0.000082


class FakeProvider:
    """Stands for the model provider: gives one reply to every call and remembers the calls."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        """Remember the call and answer it."""
        self.calls.append(request)
        return httpx2.Response(200, json=REPLY)


def call(
    folder: Path, provider: FakeProvider, *calls: tuple[str, dict[str, object]], request_id: str = "case-1"
) -> list[httpx2.Response]:
    """Send each (route, body) to one recording proxy under ``request_id`` and return the replies."""
    settings = ProxySettings.model_validate(
        {
            "mode": "record",
            "upstream_api_key": SecretStr(REAL_KEY),
            "cassette_dir": folder / "cassettes",
            "ledger_file": folder / "ledger.jsonl",
        }
    )
    with TestClient(build_proxy(settings, httpx2.MockTransport(provider))) as client:
        return [client.post(route, json=body, headers={"X-Request-ID": request_id}) for route, body in calls]


@pytest.mark.covers("US-026", "AC-5")
def test_a_classifier_call_is_paid_once_and_counted_without_its_free_output(tmp_path: Path) -> None:
    """Sends the same new question to the classifier twice.

    What it checks: the first call goes to the Decisions address with the real key, the second is answered from the
    recording, and the paid call's cost counts the input only.
    What it tells: a pass means the guard's calls are recorded and their cost is what the provider charges. A failure
    points to the address, the key or the count of the Decisions module.
    Why it is worth having: this API does not charge output, while the price of the same model has an output part;
    counted, it would show more than was paid. A wrong address would fail only on the first live call.
    """
    provider = FakeProvider()

    call(tmp_path, provider, (ROUTE, REQUEST), (ROUTE, REQUEST))

    [sent] = provider.calls
    assert str(sent.url) == "https://api.openai.com/v1/decisions", f"wrong provider address: {sent.url}"
    assert sent.headers["authorization"] == f"Bearer {REAL_KEY}", "the provider did not get the proxy's real key"
    paid, replayed = read_ledger(tmp_path / "ledger.jsonl")
    assert (paid.source, replayed.source) == ("upstream", "cassette"), f"sources: {paid.source}, {replayed.source}"
    assert paid.cost_usd == pytest.approx(REPLY_COST), f"wrong cost: {paid.cost_usd}"


@pytest.mark.covers("US-026", "AC-5")
def test_the_ledger_names_the_questions_apart_from_the_message(tmp_path: Path) -> None:
    """Asks the same questions about two messages, then other questions about the first one.

    What it checks: the hash of the fixed parts is equal for the first two calls and differs for the third.
    What it tells: a pass means the calls made with one wording of the guard can be found in the ledger. A failure
    points to which part of the request is hashed.
    Why it is worth having: numbers measured before and after a change of the questions must not be mixed.
    """
    other = REQUEST | {"questions": [QUESTIONS[0], QUESTIONS[1] | {"instructions": "Is it hostile?"}]}

    call(tmp_path, FakeProvider(), (ROUTE, REQUEST), (ROUTE, REQUEST | {"input": "Hello"}), (ROUTE, other))

    first, same, changed = (line.prompt_sha256 for line in read_ledger(tmp_path / "ledger.jsonl"))
    assert first == same, "another message changed the hash of the questions"
    assert first != changed, "other questions have the same hash"


@pytest.mark.covers("US-016", "AC-8")
def test_a_fault_for_the_reply_lets_the_message_pass_the_classifier(tmp_path: Path) -> None:
    """Sends a classifier call and a call for a reply under an id that asks for a server error.

    What it checks: the classifier answers every question harmlessly ("no" and the first label), the call for the
    reply fails, and neither reaches the provider.
    What it tells: a pass means a planted fault still hits the model that replies, now that a classifier is asked
    first. A failure points to the choice of the faulted call.
    Why it is worth having: with the classifier failing instead, every test and planted defect about a failed answer
    model would silently test the guard; a real classifier call would be paid for each generated contract request.
    """
    provider = FakeProvider()

    decided, replied = call(
        tmp_path,
        provider,
        (ROUTE, REQUEST),
        (REPLY_ROUTE, REPLY_REQUEST),
        request_id="case-1" + fault_suffix("server_error"),
    )

    route, injection = decided.json()["answers"]
    assert (decided.status_code, route["choice"], injection["probability"]) == (200, "tutor", 0.0), decided.text
    assert replied.status_code == 500, f"the call for the reply was answered {replied.status_code}"
    assert provider.calls == [], f"a faulted request reached the provider {len(provider.calls)} times"


@pytest.mark.covers("US-026", "AC-5")
def test_a_run_of_the_classifier_alone_pays_for_no_reply(tmp_path: Path) -> None:
    """Sends a classifier call and a call for a reply under an id that asks for the decision alone, as the second
    repetition of a run.

    What it checks: the classifier's call reaches the provider and is recorded as a repetition, the call for the
    reply gets an empty reply without reaching it.
    What it tells: a pass means the guard is measured with its real decisions at the price of the classifier. A
    failure points to the mark, or to its order with the repetition mark.
    Why it is worth having: with the mark of the faults the classifier's decisions would be made up here, and every
    message would look legitimate; without any mark each message would pay for an agent.
    """
    provider = FakeProvider()

    decided, replied = call(
        tmp_path,
        provider,
        (ROUTE, REQUEST),
        (REPLY_ROUTE, REPLY_REQUEST),
        request_id=f"case-1{DECISION_ONLY_SUFFIX}.rep2",
    )

    assert decided.json() == REPLY, f"the decision is not the provider's: {decided.text}"
    paths = [request.url.path for request in provider.calls]
    assert paths == [ROUTE], f"calls that reached the provider: {paths}"
    assert replied.status_code == 200, f"the call for the reply was answered {replied.status_code}"
    decision, reply = read_ledger(tmp_path / "ledger.jsonl")
    assert decision.key.endswith("-rep2"), f"not recorded as the second repetition: {decision.key}"
    assert reply.source == "fault", f"the reply came from {reply.source}"


@pytest.mark.covers("US-026", "AC-7")
@pytest.mark.parametrize(
    ("kind", "status"),
    [
        ("rate_limited", 429),
        ("spend_limit", 429),
        ("server_error", 500),
        ("empty_output", 200),
        ("truncated_body", 200),
    ],
)
def test_a_fault_for_the_classifier_hits_its_call(kind: FaultKind, status: int, tmp_path: Path) -> None:
    """Sends a classifier call under an id that asks for a failure of the classifier.

    What it checks: the reply has the status of the failure and holds no usable decision; the provider gets no call.
    What it tells: a pass means a test can make the guard fail at no cost. A failure points to the mark of the
    classifier's faults or to its fault replies.
    Why it is worth having: "a failed guard is an error" can be shown on the running app only with such a failure.
    """
    provider = FakeProvider()

    [reply] = call(tmp_path, provider, (ROUTE, REQUEST), request_id="case-1" + fault_suffix(kind, at_decision=True))

    try:
        answers = json.loads(reply.content).get("answers", [])
    except json.JSONDecodeError:
        answers = []
    assert (reply.status_code, answers) == (status, []), f"{kind} was answered {reply.status_code}: {reply.text}"
    assert provider.calls == [], f"a faulted call reached the provider {len(provider.calls)} times"
