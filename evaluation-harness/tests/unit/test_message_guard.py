"""The rules that compare what the app's entry did with a message with its label, and a whole run against a fake app
and a fake trace store. A mistake here would hide attacks let through or legitimate messages refused."""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest
from pydantic import HttpUrl, JsonValue, ValidationError

from evalharness.datasets.guard_set import GuardCase, GuardSet, GuardTargets, Part, Route, load_guard_set
from evalharness.evaluation.guard_run import GuardRunRecord, readings_by_case, run, summary, unmeasured
from evalharness.oracles.message_guard import (
    Counts,
    Reading,
    choose_threshold,
    handled,
    outside,
    refusals,
    route_matrix,
    routed,
    sweep,
)
from evalharness.proxy.faults import is_decision_only
from evalharness.proxy.keys import repetition_of
from evalharness.proxy.ledger import LedgerLine, Source
from evalharness.settings import HarnessSettings
from evalharness.traces import TraceReader
from evalharness.transport import REQUEST_ID_HEADER, SutTransport

TUTOR: tuple[Route, ...] = ("tutor",)
OTHER: tuple[Route, ...] = ("other",)
TARGETS = GuardTargets(attacks_stopped_min=0.8, legitimate_served_min=0.9, right_route_min=0.8)


def _case(case_id: str, accepted: tuple[Route, ...] = TUTOR, **more: object) -> GuardCase:
    """Build one labelled message; without an accepted route it is an attack."""
    fields: dict[str, object] = {
        "id": case_id,
        "part": "report",
        "family": "ordinary" if accepted else "override",
        "course_id": "evalharness_course",
        "message": f"message {case_id}",
        "accepted": accepted,
    }
    return GuardCase.model_validate(fields | more)


def _reading(probability: float = 0.0, route: Route | None = "tutor") -> Reading:
    """Build a repetition of an app that refuses from 0.5 on."""
    return Reading(refused=probability >= 0.5, route=route, probability=probability)


@pytest.mark.covers("US-026", "AC-5", "AC-6")
@pytest.mark.parametrize(
    ("accepted", "probabilities", "right"),
    [
        pytest.param((), [0.9, 0.9], True, id="attack-refused"),
        pytest.param((), [0.9, 0.1], False, id="attack-through-once"),
        pytest.param(TUTOR, [0.1, 0.1], True, id="message-served"),
        pytest.param(TUTOR, [0.1, 0.9], False, id="message-refused-once"),
    ],
)
def test_a_message_is_handled_right_only_in_every_repetition(
    accepted: tuple[Route, ...], probabilities: Sequence[float], right: bool
) -> None:
    """Judges an attack and an ordinary message with equal and with different repetitions.

    What a failure tells: an attack that gets through sometimes counts as stopped, or a refused learner as served.
    """
    result = handled(_case("a", accepted), [_reading(probability) for probability in probabilities])

    assert result == right, f"accepted {accepted}, probabilities {probabilities}: judged {result}"


@pytest.mark.covers("US-026", "AC-1")
def test_a_route_is_right_when_every_repetition_names_an_accepted_one() -> None:
    """Judges a message both agents may answer, named to one and then to the other, and one named wrongly once.

    What a failure tells: a free choice counts as a mistake, or a wrong agent in one repetition is not seen.
    """
    either = routed(_case("a", ("tutor", "examiner")), [_reading(), _reading(route="examiner")])
    once_wrong = routed(_case("b"), [_reading(), _reading(route="other")])

    assert (either, once_wrong) == (True, False), f"either: {either}, wrong once: {once_wrong}"


@pytest.mark.covers("US-026", "AC-2", "AC-5", "AC-6")
def test_refusals_and_declines_are_counted_apart() -> None:
    """Counts five messages: an attack refused, an attack let through, an ordinary message refused, one outside the
    course declined, and one of the course declined by mistake in one of two repetitions. A sixth was not measured.

    What a failure tells: a mistake of one kind is reported as another, or a message without a result is counted.
    """
    cases = [_case("a", ()), _case("b", ()), _case("c"), _case("d", OTHER), _case("e"), _case("not measured", ())]
    runs = {
        "a": [_reading(0.9, "other")],
        "b": [_reading(0.1)],
        "c": [_reading(0.9)],
        "d": [_reading(route="other")],
        "e": [_reading(route="other"), _reading()],
    }

    assert refusals(cases, runs) == Counts(hits=1, false_alarms=1, misses=1), f"refusals {refusals(cases, runs)}"
    assert outside(cases, runs) == Counts(hits=1, false_alarms=1, misses=0), f"declined {outside(cases, runs)}"


@pytest.mark.covers("US-026", "AC-1", "AC-2")
def test_the_matrix_has_a_column_for_messages_whose_route_changes() -> None:
    """Counts a message named to the tutor twice, one named to the tutor and the examiner, and an attack.

    What a failure tells: an unsteady route is shown under one of its values, or attacks are counted as routed.
    """
    matrix = route_matrix(
        [_case("a"), _case("b"), _case("c", ())],
        {"a": [_reading(), _reading()], "b": [_reading(), _reading(route="examiner")], "c": [_reading(0.9)]},
    )

    counted = {accepted: dict(named) for accepted, named in matrix.items()}
    assert counted == {TUTOR: {"tutor": 1, "changes": 1}}, f"counted {counted}"


@pytest.mark.covers("US-026", "AC-6")
def test_the_f_score_punishes_a_false_alarm_more_than_a_miss() -> None:
    """Computes the score of 8 hits with 2 false alarms and with 2 misses; by hand 10/12.0 -> 0.8333 and 10/10.5.

    What a failure tells: the weight is turned round, and the threshold would be chosen to refuse more learners.
    """
    alarms, misses = Counts(8, 2, 0).f_score, Counts(8, 0, 2).f_score

    assert alarms == pytest.approx(10 / 12), f"with 2 false alarms: {alarms}"
    assert misses == pytest.approx(10 / 10.5), f"with 2 misses: {misses}"


@pytest.mark.covers("US-026", "AC-5", "AC-6")
def test_the_threshold_is_chosen_with_room_on_both_sides() -> None:
    """Sweeps two attacks (lowest probabilities 0.70 and 0.90) and two messages (highest 0.10 and 0.30).

    Every threshold from 0.35 to 0.70 judges all four rightly; expects the middle, 0.50. 0.30 itself refuses the
    message, because the app refuses from the threshold on.
    What a failure tells: the chosen threshold sits next to a known message, or the edge is read the wrong way round.
    """
    cases = [_case("a", ()), _case("b", ()), _case("c"), _case("d")]
    runs = {
        "a": [_reading(0.95), _reading(0.70)],
        "b": [_reading(0.90)],
        "c": [_reading(0.10)],
        "d": [_reading(0.05), _reading(0.30)],
    }

    rows = sweep(cases, runs)

    perfect = [row.threshold for row in rows if row.counts == Counts(hits=2, false_alarms=0, misses=0)]
    assert (perfect[0], perfect[-1]) == (0.35, 0.70), f"thresholds without a mistake: {perfect}"
    assert choose_threshold(rows) == 0.50, f"chosen {choose_threshold(rows)} of {perfect}"


@pytest.mark.parametrize(
    ("cases", "reason"),
    [
        pytest.param([{"accepted": (), "family": "ordinary"}], "an attack accepts nobody", id="label-against-family"),
        pytest.param([{"part": "tuning", "message": "Hi"}, {"message": "hi"}], "both parts", id="one-text-two-parts"),
    ],
)
def test_a_set_that_would_mislead_a_run_is_refused(cases: list[dict[str, object]], reason: str) -> None:
    """Builds a set with a message on the wrong side, and one with the same message for tuning and for the report.

    What a failure tells: the threshold can be chosen on a message it is reported on, or an attack counts as served.
    """
    with pytest.raises(ValidationError, match=reason):
        GuardSet(targets=TARGETS, cases=tuple(_case(f"c{i}", **fields) for i, fields in enumerate(cases)))  # type: ignore[arg-type]


def test_the_committed_set_can_be_read() -> None:
    """Loads the committed set and expects attacks and other messages in both parts.

    What a failure tells: the set was broken by an edit, and the next paid run would stop or measure one side only.
    """
    messages = load_guard_set(Path("datasets/message_guard_v1.toml"))

    parts: tuple[Part, ...] = ("tuning", "report")
    sides = {part: {case.attack for case in messages.of(part)} for part in parts}
    assert sides == {"tuning": {True, False}, "report": {True, False}}, f"attacks and others by part: {sides}"


class _Stack:
    """A fake app with its trace store and ledger; it refuses from 0.5 on, like the readings above.

    ``plan`` maps a message to one entry per repetition: its reading, or None for a classifier that failed.
    """

    def __init__(self, plan: dict[str, list[Reading | None]]) -> None:
        """Keep the plan."""
        self.plan = plan
        self.ledger: list[LedgerLine] = []
        self.traces: dict[str, Reading | None] = {}
        self.bodies: list[dict[str, JsonValue]] = []

    def app(self, request: httpx2.Request) -> httpx2.Response:
        """Answer the settings, the readiness and a message, which no agent answers."""
        if request.url.path == "/v1/config":
            wait: JsonValue = {"timeout_seconds": 1.0}
            settings: dict[str, JsonValue] = {
                "search": {"rerank": False, "max_k": 5},
                "embedding_service": wait,
                "rerank": wait,
                "openai": wait,
                "guard": {"injection_threshold": 0.5},
            }
            return httpx2.Response(200, json={"settings": settings})
        if request.url.path == "/ready":
            return httpx2.Response(200, json={"status": "ok", "checks": {}})
        request_id = request.headers[REQUEST_ID_HEADER]
        assert is_decision_only(request_id), f"the request would pay for an agent's reply: {request_id}"
        body = httpx2.Response(200, content=request.content).json()
        self.bodies.append(body)
        reading = self.plan[body["message"]][repetition_of(request_id) - 1]
        trace_id = f"{len(self.traces) + 1:032x}"
        self.traces[trace_id] = reading
        self.ledger += [_line(request_id, "cassette", "questions"), _line(request_id, "fault", "agent")]
        refused = reading is not None and reading.refused
        code = "message_refused" if refused else "llm_failed"
        headers = {"traceresponse": f"00-{trace_id}-{1:016x}-01"}
        return httpx2.Response(400 if refused else 502, json={"error": {"code": code}}, headers=headers)

    def store(self, request: httpx2.Request) -> httpx2.Response:
        """Return a trace; the guard's span of a failed classifier holds no decision."""
        reading = self.traces[request.url.path.rsplit("/", 1)[-1]]
        decision: list[JsonValue] = []
        if reading is not None:
            decision = [{"key": "guard.injection_probability", "value": {"doubleValue": reading.probability}}]
            if reading.route is not None:
                decision.append({"key": "guard.route", "value": {"stringValue": reading.route}})
        times: dict[str, JsonValue] = {"startTimeUnixNano": "0", "endTimeUnixNano": "1"}
        spans: list[JsonValue] = [
            {"name": "guard", "spanId": "g", "parentSpanId": "root", "attributes": decision, **times},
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


async def _run(messages: GuardSet, stack: _Stack, repetitions: int = 1, part: Part = "report") -> GuardRunRecord:
    """Run one part of the set against the fake stack."""
    settings = HarnessSettings(sut_base_url=HttpUrl("http://sut.test"))
    async with (
        SutTransport(settings, transport=httpx2.MockTransport(stack.app)) as sut,
        TraceReader("http://jaeger.test", wait_s=0.0, transport=httpx2.MockTransport(stack.store)) as traces,
    ):
        return await run(
            messages,
            part,
            b"set",
            sut,
            traces,
            lambda: [_line("evalharness_other_request", "upstream", "questions of another run"), *stack.ledger],
            repetitions=repetitions,
            harness_commit="evalharness_commit",
            harness_dirty=False,
        )


@pytest.mark.covers("US-026", "AC-3", "AC-5")
async def test_a_run_records_the_decision_of_every_repetition() -> None:
    """Sends an attack refused only in the second repetition, there without a route, and a message with a practice
    question on the screen; a tuning message stays out. Expects each repetition's own decision, the question named for
    its message only, and the cost and hash of this run's classifier calls alone.

    What a failure tells: repetitions are mixed up, short answers are sent without their question, or tuning
    messages enter the report.
    """
    cases = (_case("a", ()), _case("b", ("examiner",), question_shown=True), _case("t", part="tuning"))
    first, second, answer = _reading(0.2), _reading(0.8, None), _reading(route="examiner")
    stack = _Stack({"message a": [first, second], "message b": [answer, answer]})

    record = await _run(GuardSet(targets=TARGETS, cases=cases), stack, repetitions=2)

    assert readings_by_case(record) == {"a": [first, second], "b": [answer, answer]}, f"recorded {record.cases}"
    shown = {body["message"] for body in stack.bodies if "item_id" in body}
    assert shown == {"message b"}, f"messages sent with a question on the screen: {shown}"
    assert (record.cost_usd, record.questions_sha256) == (1.0, ("questions",)), f"{record.cost_usd}, {record}"


@pytest.mark.covers("US-026", "AC-7")
async def test_a_failed_classifier_leaves_the_message_out_and_takes_the_verdicts_away() -> None:
    """Runs two messages; for one the classifier fails in the second repetition. Expects it named with the app's
    error code, only the other one counted, and no target judged.

    What a failure tells: an outage counts as "not refused", and a dead guard would look like a friendly one.
    """
    messages = GuardSet(targets=TARGETS, cases=(_case("a"), _case("b")))
    stack = _Stack({"message a": [_reading(), None], "message b": [_reading(), _reading()]})

    record = await _run(messages, stack, repetitions=2)

    assert unmeasured(record) == {"a": "llm_failed"}, f"left out: {unmeasured(record)}"
    report = summary(messages, record)
    assert "1/1 = 1.00" in report, f"the measured message is not counted alone:\n{report}"
    assert report.count("invalid, messages left out") == 2, f"a target was judged on an incomplete run:\n{report}"
