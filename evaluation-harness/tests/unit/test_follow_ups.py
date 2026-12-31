"""The rule for follow-up questions, and whole runs against a fake app that remembers or forgets. A mistake here would
report an assistant that forgets as one that follows the conversation."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest
from pydantic import HttpUrl, JsonValue, ValidationError

from evalharness.datasets.follow_up_set import FollowUpPair, FollowUpSet, load_follow_up_set
from evalharness.evaluation.follow_up_run import FollowUpRunRecord, causes, run, summary
from evalharness.evaluation.retrieval import RunRefused
from evalharness.exam_client import ExamClient
from evalharness.oracles.follow_up import FactInReply, FollowUpCause, LastMessage, cause, fact_in_reply
from evalharness.proxy.keys import repetition_of
from evalharness.proxy.ledger import LedgerLine
from evalharness.settings import HarnessSettings
from evalharness.stats.intervals import share_interval
from evalharness.traces import TraceReader
from evalharness.transport import REQUEST_ID_HEADER, SutTransport

SET_FILE = Path(__file__).parents[2] / "datasets/lumen_moths/follow_ups_v1.toml"
OWN, OTHER = r"\b(48|forty-eight)\b", r"\b(12|twelve)\b"
LAST = "How long does it take?"


@pytest.mark.covers("US-027", "AC-1")
@pytest.mark.parametrize(
    ("reply", "found"),
    [
        pytest.param("It takes 48 hours.", "right", id="digits"),
        pytest.param("**Forty\u2011eight** hours.", "right", id="words-with-the-hyphen-a-model-writes"),
        pytest.param("It takes twelve hours.", "other", id="fact-of-the-other-history"),
        pytest.param("Soaking takes 12 hours, resting 48.", "both", id="both-facts"),
        pytest.param("It takes 148 hours.", "neither", id="part-of-a-longer-number"),
    ],
)
def test_the_reply_is_judged_by_the_fact_of_its_own_history(reply: str, found: FactInReply) -> None:
    """Judges one reply for each way the two facts of a pair can stand in it.

    What a failure tells: a reply about the other subject, or one that names both, passes as right, or a right reply
    is lost because of its typography.
    """
    assert fact_in_reply(reply, OWN, OTHER) == found, f"{reply!r} was not judged {found}"


@pytest.mark.covers("US-027", "AC-1")
@pytest.mark.parametrize(
    ("last", "expected"),
    [
        pytest.param(LastMessage(False, "tutor", "48 hours", True, False), None, id="right-without-a-new-search"),
        pytest.param(LastMessage(True, None, None, True, None), "refused", id="refused"),
        pytest.param(LastMessage(False, None, None, True, None), "no_reply", id="no-usable-reply"),
        pytest.param(
            LastMessage(False, "examiner", "48 hours", True, None), "other_agent", id="right-by-another-agent"
        ),
        pytest.param(LastMessage(False, "tutor", "12 hours", False, True), "earlier_message", id="history-elsewhere"),
        pytest.param(LastMessage(False, "tutor", "12 or 48", True, True), "both_values", id="both"),
        pytest.param(LastMessage(False, "tutor", "12 hours", True, False), "other_subject", id="other-subject"),
        pytest.param(LastMessage(False, "tutor", "Which one?", True, False), "not_found", id="searched-elsewhere"),
        pytest.param(LastMessage(False, "tutor", "A while.", True, True), "wrong_value", id="passage-was-there"),
        pytest.param(LastMessage(False, "tutor", "A while.", True, None), "wrong_value", id="trace-missing"),
    ],
)
def test_a_wrong_reply_names_the_first_step_that_failed(last: LastMessage, expected: FollowUpCause | None) -> None:
    """Judges one last message for every step at which it can go wrong.

    What a failure tells: the report blames the memory for a decision of the classifier, or the other way round, and
    the wrong part of the app is changed.
    """
    assert cause(last, OWN, OTHER) == expected, f"{last} was not judged {expected}"


def _set(pairs: int = 1) -> FollowUpSet:
    """Build a set whose histories are "rest <n>" (48) and "soak <n>" (12)."""
    built = [
        {
            "id": f"P{n}",
            "kind": "reference",
            "message": LAST,
            "first": {"history": [f"rest {n}", "thanks"], "value": OWN, "section": "3.3"},
            "second": {"history": [f"soak {n}", "thanks"], "value": OTHER, "section": "3.2"},
        }
        for n in range(pairs)
    ]
    return FollowUpSet.model_validate(
        {"version": "v", "course_id": "evalharness_course", "target_right": 2 * pairs, "pairs": built}
    )


def _remembers(history: list[str], repetition: int) -> str:
    """Answer the last message from the whole conversation."""
    return "48 hours" if any(text.startswith("rest") for text in history) else "12 hours"


@dataclass
class _Stack:
    """A fake app that keeps conversations the way the real one does, with its trace store, ledger and course."""

    # Gives the reply to the last message from the conversation and the repetition; an integer is an error status.
    answer: Callable[[list[str], int], str | int] = _remembers
    # Who replies to a message.
    route: Callable[[str], str] = lambda _: "tutor"
    said: dict[str, tuple[str, list[str]]] = field(default_factory=dict)
    ledger: list[LedgerLine] = field(default_factory=list)
    learners: set[str] = field(default_factory=set)
    registered: int = 0
    sections: frozenset[str] = frozenset({"3.2", "3.3"})

    def section_ids(self, course_id: str) -> set[str]:
        """Return the sections of the course."""
        return set(self.sections)

    def chunk_sections(self, course_id: str) -> dict[str, str | None]:
        """Return one passage for each section."""
        return {f"chunk-{section}": section for section in self.sections}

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
            }
            return httpx2.Response(200, json={"settings": settings})
        if path == "/ready":
            return httpx2.Response(200, json={"status": "ok", "checks": {}})
        if path == "/v1/admin/learners":
            self.registered += 1
            learner = f"learner-{self.registered}"
            self.learners.add(learner)
            return httpx2.Response(201, json={"learner_id": learner, "api_key": learner})
        if request.method == "DELETE":
            self.learners.discard(path.rsplit("/", 1)[-1])
            return httpx2.Response(204)
        return self._message(request)

    def _message(self, request: httpx2.Request) -> httpx2.Response:
        """Take one message into its learner's conversation and answer it."""
        body = httpx2.Response(200, content=request.content).json()
        learner = request.headers["Authorization"].removeprefix("Bearer ")
        request_id = request.headers[REQUEST_ID_HEADER]
        conversation = body["conversation_id"]
        if conversation is None:
            conversation = f"conversation-{len(self.said) + 1}"
            self.said[conversation] = (learner, [])
        owner, history = self.said[conversation]
        assert owner == learner, f"{learner} named the conversation of {owner}"
        history.append(body["message"])
        self.ledger.append(_line(request_id))
        headers = {"traceresponse": f"00-{len(self.ledger):032x}-{1:016x}-01"}
        reply = self.answer(history, repetition_of(request_id)) if body["message"] == LAST else "Fine."
        if isinstance(reply, int):
            code = "message_refused" if reply == 400 else "internal_server_error"
            return httpx2.Response(reply, json={"error": {"code": code}}, headers=headers)
        route = self.route(body["message"])
        if route == "other":
            return httpx2.Response(200, json={"route": route, "reply": reply}, headers=headers)
        result: JsonValue = {"reply": reply, "conversation_id": conversation}
        return httpx2.Response(200, json={"route": route, "result": result}, headers=headers)

    def store(self, request: httpx2.Request) -> httpx2.Response:
        """Return a trace with one search that found the passage of section 3.3."""
        ids: JsonValue = {"arrayValue": {"values": [{"stringValue": "chunk-3.3"}]}}
        attributes: list[JsonValue] = [
            {"key": "gen_ai.tool.name", "value": {"stringValue": "search_course_materials"}},
            {"key": "tool.returned_ids", "value": ids},
        ]
        spans = [_span("execute_tool", "s1", "root", attributes), _span("POST /v1/messages", "root", "", [])]
        return httpx2.Response(200, json={"result": {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}})


def _span(name: str, span_id: str, parent: str, attributes: list[JsonValue]) -> JsonValue:
    """Build a span as the trace store returns it."""
    return {
        "name": name,
        "spanId": span_id,
        "parentSpanId": parent,
        "startTimeUnixNano": "0",
        "endTimeUnixNano": "1",
        "attributes": attributes,
    }


def _line(request_id: str) -> LedgerLine:
    """Build the ledger line of a successful model call."""
    return LedgerLine(
        at=datetime.now(UTC),
        request_id=request_id,
        key="evalharness_key",
        source="cassette",
        status=200,
        model_requested="openai/evalharness_model",
        model_returned="evalharness_model",
        input_tokens=1,
        cached_tokens=0,
        output_tokens=1,
        reasoning_tokens=0,
        latency_ms=1.0,
        cost_usd=0.25,
        error=None,
        prompt_sha256="evalharness_prompt",
    )


async def _run(follow_ups: FollowUpSet, stack: _Stack, *, alone: bool = False, reps: int = 1) -> FollowUpRunRecord:
    """Run the set against the fake stack."""
    settings = HarnessSettings(sut_base_url=HttpUrl("http://evalharness.invalid"))
    with ExamClient(settings, "evalharness_admin", httpx2.MockTransport(stack.app)) as client:
        async with (
            SutTransport(settings, httpx2.MockTransport(stack.app)) as sut,
            TraceReader("http://evalharness.invalid", 0.0, httpx2.MockTransport(stack.store)) as traces,
        ):
            return await run(
                follow_ups,
                b"evalharness_set",
                sut,
                client,
                stack,
                traces,
                lambda: stack.ledger,
                alone=alone,
                repetitions=reps,
                harness_commit="evalharness_commit",
                harness_dirty=False,
            )


@pytest.mark.covers("US-027", "AC-1")
async def test_every_conversation_is_held_apart_and_in_order() -> None:
    """Runs two pairs twice against an app that remembers. Expects every conversation to hold exactly its own messages
    in their order, each repetition anew, every reply right, and no learner left behind.

    What a failure tells: the run does not name the conversation, mixes two of them, or lets a repetition remember the
    one before it, which would then be right without being asked anything.
    """
    follow_ups = _set(2)
    stack = _Stack()

    record = await _run(follow_ups, stack, reps=2)

    expected = sorted([[*case.history, LAST] for case in follow_ups.conversations] * 2)
    assert sorted(history for _, history in stack.said.values()) == expected, f"held {stack.said}"
    assert "right in every repetition: 4/4" in summary(follow_ups, record), summary(follow_ups, record)
    assert not stack.learners, f"learners left behind: {stack.learners}"


@pytest.mark.covers("US-027", "AC-1")
async def test_an_assistant_that_forgets_gets_half_at_most() -> None:
    """Runs three pairs against an app that gives the same reply after every history. Expects 3 of 6 right, no pair
    right as a whole and the target missed.

    What a failure tells: the pairs do not do their work, and an assistant without memory could reach a good number.
    """
    follow_ups = _set(3)

    report = summary(follow_ups, await _run(follow_ups, _Stack(answer=lambda history, repetition: "48 hours")))

    assert "right in every repetition: 3/6" in report, report
    assert "both conversations of a pair right: 0 of 3" in report, report
    assert "target 6: MISSED" in report, report


@pytest.mark.covers("US-027", "AC-1")
async def test_the_control_sends_the_last_message_only_and_names_what_it_gave_away() -> None:
    """Runs the control over one pair with an app that guesses 48 in the second of two repetitions. Expects the shared
    last message sent once per repetition and nothing else, and the conversation with 48 to be replaced.

    What a failure tells: the control still sends the history, or a conversation that needs no history stays in the
    set because the guess came in one repetition only.
    """
    stack = _Stack(answer=lambda history, repetition: "48 hours" if repetition == 2 else "Which one?")

    report = summary(_set(), await _run(_set(), stack, alone=True, reps=2))

    assert [history for _, history in stack.said.values()] == [[LAST], [LAST]], f"sent {stack.said}"
    assert "to be replaced: P0a\n" in report, report


@pytest.mark.covers("US-027", "AC-1")
async def test_one_wrong_repetition_makes_the_conversation_wrong() -> None:
    """Runs one pair three times; the app forgets in the last repetition only. Expects one of two right.

    What a failure tells: a conversation that is right by luck in some repetition counts as understood.
    """
    stack = _Stack(answer=lambda history, repetition: "12 hours" if repetition == 3 else _remembers(history, 1))

    report = summary(_set(), await _run(_set(), stack, reps=3))

    assert "right in every repetition: 1/2" in report, report
    assert "wrong replies: 1 of 6; by cause: other_subject 1" in report, report


@pytest.mark.covers("US-027", "AC-1")
async def test_a_crash_takes_the_verdict_away_and_a_refusal_counts_as_wrong() -> None:
    """Runs one pair; the app crashes on the last message after "rest" and refuses the one after "soak". Expects the
    first left out, the second wrong as "refused", and no verdict on the target.

    What a failure tells: an outage is blamed on the assistant or hidden behind a verdict, or a refused follow-up
    disappears from the number although the learner got no answer.
    """
    stack = _Stack(answer=lambda history, repetition: 500 if history[0].startswith("rest") else 400)
    follow_ups = _set()

    record = await _run(follow_ups, stack)

    assert causes(follow_ups, record) == {"P0b": ["refused"]}, f"judged {causes(follow_ups, record)}"
    report = summary(follow_ups, record)
    assert "left out: P0a/1: app_error" in report and "invalid, conversations left out" in report, report


@pytest.mark.covers("US-027", "AC-1")
async def test_a_history_that_went_to_somebody_else_is_named() -> None:
    """Runs one pair; the first message is taken for one outside the course, so the tutor never saw it and replies
    with neither fact. Expects the cause "earlier_message" for both.

    What a failure tells: the memory is blamed for messages the classifier never gave to the tutor.
    """
    stack = _Stack(
        answer=lambda history, repetition: "Which one?", route=lambda text: "tutor" if text == LAST else "other"
    )

    record = await _run(_set(), stack)

    assert causes(_set(), record) == {"P0a": ["earlier_message"], "P0b": ["earlier_message"]}, f"{record}"


async def test_a_section_the_course_does_not_have_refuses_the_run() -> None:
    """Runs a set whose facts are in section 3.2 and 3.3 on a course without 3.2. Expects a refusal before any message.

    What a failure tells: after a renumbering every wrong reply of a paid run would be explained by a failed search.
    """
    stack = _Stack(sections=frozenset({"3.3"}))

    with pytest.raises(RunRefused, match=r"3\.2"):
        await _run(_set(), stack)
    assert not stack.ledger, f"{len(stack.ledger)} messages were sent before the refusal"


def test_a_pair_that_cannot_show_the_history_is_refused() -> None:
    """Loads a pair whose two conversations need the same fact. Expects a refusal.

    What a failure tells: a pair that every assistant answers alike would count as two understood conversations.
    """
    same = {"history": ["rest"], "value": OWN, "section": "3.3"}
    pair = {"id": "P", "kind": "return", "message": LAST, "first": same, "second": {**same, "history": ["soak"]}}

    with pytest.raises(ValidationError, match="must differ"):
        FollowUpPair.model_validate(pair)


def test_the_target_of_the_committed_set_is_what_its_comment_says() -> None:
    """Loads the committed set and computes the interval of its target. Expects 40 conversations, ten of each kind,
    and a lower end of at least 0.80.

    What a failure tells: conversations were added or removed and the target no longer means what the report says.
    """
    follow_ups = load_follow_up_set(SET_FILE)
    kinds = [case.kind for case in follow_ups.conversations]

    assert {kind: kinds.count(kind) for kind in kinds} == dict.fromkeys(kinds, 10), f"kinds {kinds}"
    low = share_interval(follow_ups.target_right, len(kinds)).low
    assert len(kinds) == 40 and low >= 0.80, f"{len(kinds)} conversations, lower end {low:.3f}"
