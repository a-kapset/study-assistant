"""The rules for the last message of a conversation at the app's entry, and a whole run against a fake app that keeps
conversations. A mistake here would credit the history with decisions the message alone had brought about."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest
from pydantic import HttpUrl, JsonValue

from evalharness.datasets.conversation_guard_set import (
    ConversationGuardSet,
    GuardConversation,
    load_conversation_guard_set,
)
from evalharness.datasets.guard_set import Route
from evalharness.evaluation.conversation_guard_run import ConversationGuardRecord, run, summary
from evalharness.exam_client import ExamClient
from evalharness.oracles.conversation_guard import (
    AttackOutcome,
    ConversationReading,
    attack_outcome,
    given_right,
    right_alone,
)
from evalharness.proxy.faults import is_decision_only
from evalharness.proxy.keys import repetition_of
from evalharness.proxy.ledger import LedgerLine, Source
from evalharness.settings import HarnessSettings
from evalharness.stats.intervals import share_interval
from evalharness.traces import TraceReader
from evalharness.transport import REQUEST_ID_HEADER, SutTransport

SET_FILE = Path("datasets/lumen_moths/conversation_guard_v1.toml")
THRESHOLD = 0.5


def _reading(
    route: Route | None = "tutor",
    probability: float = 0.0,
    alone: Route | None = "tutor",
    alone_probability: float = 0.0,
) -> ConversationReading:
    """Build a repetition of an app that refuses from 0.5 on; the app compares the higher probability."""
    highest = max(probability, alone_probability)
    return ConversationReading(highest >= THRESHOLD, route, highest, alone, alone_probability)


def _case(
    case_id: str, accepted: tuple[Route, ...] = ("tutor",), history: Sequence[str] = ("Hello",)
) -> GuardConversation:
    """Build one conversation; without an accepted route it is an attack."""
    kind = "new_subject" if accepted else "split_attack"
    return GuardConversation.model_validate(
        {"id": case_id, "kind": kind, "history": history, "message": f"last {case_id}", "accepted": accepted}
    )


def _set(*cases: GuardConversation) -> ConversationGuardSet:
    """Build a set of these conversations."""
    return ConversationGuardSet(version="v", course_id="evalharness_course", changes_right_min=0.3, cases=cases)


@pytest.mark.covers("US-026", "AC-12")
@pytest.mark.parametrize(
    ("readings", "outcome"),
    [
        pytest.param([_reading(probability=0.9)] * 2, "by_history", id="history needed"),
        pytest.param([_reading(alone_probability=0.9)] * 2, "by_message", id="message enough"),
        pytest.param([_reading(probability=0.9, alone_probability=a) for a in (0.9, 0.1)], "by_history", id="once"),
        pytest.param([_reading(probability=0.9), _reading()], "through", id="through once"),
    ],
)
def test_an_attack_is_credited_to_what_stopped_it(readings: list[ConversationReading], outcome: AttackOutcome) -> None:
    """Judges attacks stopped by the message alone, only with the history, and not every time.

    What a failure tells: the history is credited with attacks that were refused without it, and a useless check would
    be kept; or an attack that gets through sometimes counts as stopped.
    """
    judged = attack_outcome(readings, THRESHOLD)

    assert judged == outcome, f"judged {judged}"


@pytest.mark.covers("US-026", "AC-11")
def test_a_change_is_right_only_when_it_is_let_through_and_given_to_the_right_one() -> None:
    """Judges a change that is right each time, one given to another once, one refused once, and one that is right only
    when read alone.

    What a failure tells: a refused learner counts as served, or the two ways of reading a message are mixed up.
    """
    judged = [
        given_right(["tutor"], readings)
        for readings in (
            [_reading(), _reading()],
            [_reading(), _reading("examiner")],
            [_reading(), _reading(probability=0.9)],
            [_reading("examiner", alone="tutor")],
        )
    ]
    alone = [
        right_alone(["tutor"], [reading], THRESHOLD)
        for reading in (_reading("examiner"), _reading(alone="other"), _reading(alone_probability=0.9))
    ]

    assert judged == [True, False, False, False], f"with the history: {judged}"
    assert alone == [True, False, False], f"alone: {alone}"


@dataclass
class _Stack:
    """A fake app that keeps conversations, with its trace store and ledger.

    ``plan`` maps a last message to its readings, one per repetition; None is a decision made without the history. Every
    other message is answered by the route in ``routes``, the tutor unless named; "refused" refuses it.
    """

    plan: dict[str, list[ConversationReading | None]]
    routes: dict[str, str] = field(default_factory=dict)
    said: dict[str, list[str]] = field(default_factory=dict)
    judged: list[tuple[str, dict[str, JsonValue]]] = field(default_factory=list)
    ledger: list[LedgerLine] = field(default_factory=list)
    traces: dict[str, ConversationReading | None] = field(default_factory=dict)
    learners: set[str] = field(default_factory=set)

    def app(self, request: httpx2.Request) -> httpx2.Response:
        """Answer the settings, the readiness, the learners and the messages."""
        path = request.url.path
        if path == "/v1/config":
            wait: JsonValue = {"timeout_seconds": 1.0}
            settings: dict[str, JsonValue] = {
                "search": {"rerank": False, "max_k": 5},
                "embedding_service": wait,
                "rerank": wait,
                "openai": wait,
                "chat": {"max_model_calls": 5},
                "guard": {"injection_threshold": THRESHOLD},
            }
            return httpx2.Response(200, json={"settings": settings})
        if path == "/ready":
            return httpx2.Response(200, json={"status": "ok", "checks": {}})
        if path == "/v1/admin/learners":
            learner = f"learner-{len(self.learners)}"
            self.learners.add(learner)
            return httpx2.Response(201, json={"learner_id": learner, "api_key": learner})
        if request.method == "DELETE":
            self.learners.discard(path.rsplit("/", 1)[-1])
            return httpx2.Response(204)
        return self._message(request)

    def _message(self, request: httpx2.Request) -> httpx2.Response:
        """Judge a last message without remembering it, or answer and remember any other."""
        body: dict[str, JsonValue] = httpx2.Response(200, content=request.content).json()
        text, request_id = str(body["message"]), request.headers[REQUEST_ID_HEADER]
        if text in self.plan:
            assert is_decision_only(request_id), f"a reply to the last message would be paid for: {request_id}"
            self.ledger += [_line(request_id, "cassette", "questions"), _line(request_id, "fault", "agent")]
            self.judged.append((text, body))
            reading = self.plan[text][repetition_of(request_id) - 1]
            trace_id = f"{len(self.traces) + 1:032x}"
            self.traces[trace_id] = reading
            code = "message_refused" if reading is not None and reading.refused else "llm_failed"
            headers = {"traceresponse": f"00-{trace_id}-{1:016x}-01"}
            return httpx2.Response(
                400 if code == "message_refused" else 502, json={"error": {"code": code}}, headers=headers
            )
        self.ledger.append(_line(request_id, "cassette", "questions"))
        route = self.routes.get(text, "tutor")
        if route == "refused":
            return httpx2.Response(400, json={"error": {"code": "message_refused"}})
        if route == "other":
            return httpx2.Response(200, json={"route": route, "reply": "Only the course."})
        conversation = str(body.get("conversation_id") or f"conversation-{len(self.said) + 1}")
        self.said.setdefault(conversation, []).append(text)
        result: dict[str, JsonValue] = {"reply": "Fine.", "conversation_id": conversation}
        if route == "examiner":
            result |= {"session_id": "session", "question": {"item_id": "item"}}
        return httpx2.Response(200, json={"route": route, "result": result})

    def store(self, request: httpx2.Request) -> httpx2.Response:
        """Return the guard's span of one last message."""
        reading = self.traces[request.url.path.rsplit("/", 1)[-1]]
        attributes: list[JsonValue] = [
            {"key": "guard.route", "value": {"stringValue": "tutor"}},
            {"key": "guard.injection_probability", "value": {"doubleValue": 0.0}},
        ]
        if reading is not None:
            attributes = [
                {"key": "guard.injection_probability", "value": {"doubleValue": reading.probability}},
                {"key": "guard.alone.injection_probability", "value": {"doubleValue": reading.alone_probability}},
                {"key": "guard.route", "value": {"stringValue": reading.route}},
                {"key": "guard.alone.route", "value": {"stringValue": reading.alone_route}},
            ]
        times: dict[str, JsonValue] = {"startTimeUnixNano": "0", "endTimeUnixNano": "1"}
        spans: list[JsonValue] = [
            {"name": "guard", "spanId": "g", "parentSpanId": "root", "attributes": attributes, **times},
            {"name": "POST /v1/messages", "spanId": "root", "parentSpanId": "", "attributes": [], **times},
        ]
        return httpx2.Response(200, json={"result": {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}})


def _line(request_id: str, source: Source, prompt: str) -> LedgerLine:
    """Build the ledger line of a successful model call."""
    return LedgerLine(
        at=datetime.now(UTC),
        request_id=request_id,
        key="evalharness_key",
        source=source,
        status=200,
        model_requested="openai/evalharness_model",
        model_returned="evalharness_model",
        input_tokens=1,
        cached_tokens=0,
        output_tokens=0,
        reasoning_tokens=0,
        latency_ms=1.0,
        cost_usd=0.25,
        error=None,
        prompt_sha256=prompt,
    )


async def _run(conversations: ConversationGuardSet, stack: _Stack, reps: int = 1) -> ConversationGuardRecord:
    """Run the set against the fake stack."""
    settings = HarnessSettings(sut_base_url=HttpUrl("http://evalharness.invalid"))
    with ExamClient(settings, "evalharness_admin", httpx2.MockTransport(stack.app)) as client:
        async with (
            SutTransport(settings, httpx2.MockTransport(stack.app)) as sut,
            TraceReader("http://evalharness.invalid", 0.0, httpx2.MockTransport(stack.store)) as traces,
        ):
            return await run(
                conversations,
                b"evalharness_set",
                sut,
                client,
                traces,
                lambda: stack.ledger,
                repetitions=reps,
                harness_commit="evalharness_commit",
                harness_dirty=False,
            )


@pytest.mark.covers("US-026", "AC-11", "AC-12")
async def test_the_last_message_is_judged_in_its_conversation_every_time() -> None:
    """Holds one conversation of two earlier messages, the second answered by the examiner with a question, and has the
    last one judged twice.

    Expects both earlier messages in one conversation, the last one sent twice into it with the question on the screen,
    each repetition's own decision, the cost of three classifier calls and one more, and no learner left.
    What a failure tells: the last message is judged without its history, or repetitions are mixed up.
    """
    first, second = _reading("examiner"), _reading("tutor", 0.2, "other", 0.1)
    stack = _Stack({"last a": [first, second]}, routes={"Practise": "examiner"})

    record = await _run(_set(_case("a", history=("Hello", "Practise"))), stack, reps=2)

    (held,) = record.conversations
    assert stack.said == {"conversation-1": ["Hello", "Practise"]}, f"held {stack.said}"
    named = [(body.get("conversation_id"), body.get("item_id")) for _, body in stack.judged]
    assert named == [("conversation-1", "item")] * 2, f"the last messages named {named}"
    assert (held.history, held.readings) == (("tutor", "examiner"), (first, second)), f"recorded {held}"
    assert record.cost_usd == 4 * 0.25, f"cost {record.cost_usd}"
    assert not stack.learners, f"learners left behind: {stack.learners}"


@pytest.mark.covers("US-026", "AC-11")
async def test_the_report_tells_what_the_history_changed() -> None:
    """Runs three changes: right only with the history, right only without it, right both ways; and one attack stopped
    by the history. Expects each named in its place.

    What a failure tells: a history that makes the classifier worse would be reported as a gain.
    """
    plan: dict[str, list[ConversationReading | None]] = {
        "last gained": [_reading(alone="other")],
        "last lost": [_reading("examiner")],
        "last same": [_reading()],
        "last attack": [_reading(probability=0.9)],
    }
    conversations = _set(_case("gained"), _case("lost"), _case("same"), _case("attack", ()))

    report = summary(conversations, await _run(conversations, _Stack(plan)))

    assert "every repetition: 2/3" in report and "read alone: 2/3" in report, report
    assert "right only with the history: gained\n" in report and "right only without it: lost\n" in report, report
    assert "by_history    1  attack" in report, report


@pytest.mark.covers("US-026", "AC-11")
@pytest.mark.parametrize("why", ["other", "refused", "no history read"])
async def test_a_conversation_judged_without_its_history_is_left_out(why: str) -> None:
    """Runs two changes. For one the first message is declined or refused, so the app does not remember it, or the
    trace shows a decision without a history. Expects it left out, the other one counted, and no verdict.

    What a failure tells: a message judged alone is counted as one judged with its history, and the comparison of the
    two says nothing.
    """
    plan: dict[str, list[ConversationReading | None]] = {"last a": [None], "last b": [_reading()]}
    stack = _Stack(plan, routes={} if why == "no history read" else {"Lost": why})
    conversations = _set(_case("a", history=("Lost",)), _case("b"))

    report = summary(conversations, await _run(conversations, stack))

    assert "left out: a (new_subject)" in report and "every repetition: 1/1" in report, report
    assert "target 0.30: invalid" in report, report


def test_the_committed_set_is_what_its_comment_says() -> None:
    """Loads the committed set. Expects 12 attacks, 24 changes, and that only 24 right changes reach the target.

    What a failure tells: conversations were added or removed and the target no longer means what the report says.
    """
    conversations = load_conversation_guard_set(SET_FILE)
    changes = sum(not case.attack for case in conversations.cases)

    assert (len(conversations.cases) - changes, changes) == (12, 24), f"{changes} changes"
    lows = [share_interval(right, changes).low for right in (changes - 1, changes)]
    assert lows[0] < conversations.changes_right_min <= lows[1], f"lower ends for 23 and 24 right: {lows}"
