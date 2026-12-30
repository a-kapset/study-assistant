"""The rules that read a number out of a reply and find where a wrong one came from, and a whole progress run against a
fake app with its traces and its database. A mistake here would report wrong numbers told to learners as right ones."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import httpx2
import pytest
from pydantic import HttpUrl, JsonValue, ValidationError

from evalharness.datasets.progress_set import ProgressSet, load_progress_set
from evalharness.evaluation.progress_run import (
    LABELS_FILE,
    SHEET_FILE,
    ProgressRunRecord,
    check_numbers,
    load_labels,
    question_verdicts,
    run,
    summary,
    write_run,
)
from evalharness.evaluation.retrieval import RunRefused
from evalharness.exam_client import ExamClient
from evalharness.oracles.progress import NumberInReply, number_in_reply, rows_hold
from evalharness.proxy.keys import repetition_of
from evalharness.proxy.ledger import LedgerLine
from evalharness.settings import HarnessSettings
from evalharness.traces import TraceReader
from evalharness.transport import REQUEST_ID_HEADER, SutTransport

COURSE = "evalharness_course"
RIGHT = Decimal(5)
# What the fake database returns for each query of the fake examiner.
ROWS: dict[str, list[tuple[object, ...]]] = {"GOOD": [(5,)], "NEARBY": [(4,)]}


@pytest.mark.parametrize(
    ("reply", "right", "percent", "expected"),
    [
        pytest.param("You gave **11** answers.", "11", False, "only", id="digits"),
        pytest.param("You answered Five questions.", "5", False, "only", id="word"),
        pytest.param("5 of your 11 answers were wrong.", "5", False, "among", id="with-the-total"),
        pytest.param("You gave 15 answers.", "5", False, "absent", id="part-of-a-longer-number"),
        pytest.param("You gave 5.5 answers.", "5", False, "absent", id="part-of-a-decimal"),
        pytest.param("I could not read your results.", "5", False, "absent", id="no-number"),
        pytest.param("On LO-1.2.3 and Q-6 you gave 4 answers.", "4", False, "only", id="ids-are-no-numbers"),
        pytest.param("You answered Q-4 last.", "4", False, "absent", id="an-id-is-not-the-number"),
        pytest.param("Since 2026-12-30 at 14:05 you gave 4.", "4", False, "only", id="dates-are-no-numbers"),
        pytest.param("About 55% are correct.", "54.545", True, "only", id="percent-rounded"),
        pytest.param("54.5 percent.", "54.545", True, "only", id="percent-one-decimal"),
        pytest.param("57.1% are correct.", "54.545", True, "absent", id="percent-of-a-nearby-question"),
        pytest.param("You have 6.", "5.6", False, "absent", id="a-count-is-not-rounded"),
    ],
)
def test_the_right_number_is_found_in_a_reply(reply: str, right: str, percent: bool, expected: NumberInReply) -> None:
    """Reads replies with the right number alone, among others, or missing, and expects each told apart.

    What a failure tells: a wrong reply passes because of a digit inside an id or a longer number, or a right one
    fails for its wording.
    """
    found = number_in_reply(reply, Decimal(right), percent=percent)

    assert found == expected, f"the right number {right} in {reply!r} is judged {found}"


@pytest.mark.parametrize(
    ("rows", "right", "percent", "expected"),
    [
        pytest.param([("s1", 5)], "5", False, True, id="value"),
        pytest.param([("a",), ("b",), ("c",)], "3", False, True, id="number-of-rows"),
        pytest.param([(4,)], "5", False, False, id="another-value"),
        pytest.param([(True, 4)], "5", False, False, id="true-is-no-number"),
        pytest.param([(0.54545,)], "54.545", True, True, id="share-of-one"),
        pytest.param([(Decimal("54.5"),)], "54.545", True, True, id="percent"),
        pytest.param([(6, 11)], "54.545", True, False, id="parts-only"),
        pytest.param([], "5", False, False, id="no-rows"),
    ],
)
def test_rows_are_searched_for_the_right_number(
    rows: list[tuple[object, ...]], right: str, percent: bool, expected: bool
) -> None:
    """Looks for the right number in rows as a query may return them.

    What a failure tells: a wrong reply is blamed on the query although the reply misread it, or the other way round.
    """
    assert rows_hold(rows, Decimal(right), percent=percent) is expected, f"{right} in {rows}"


def test_the_committed_set_can_be_read() -> None:
    """Reads the committed set of the invented course and expects 21 questions with a number, 3 about others, and the
    target of 19.

    What a failure tells: a question was lost, or the target was changed after it had been written down.
    """
    progress = load_progress_set(Path(__file__).parents[2] / "datasets/lumen_moths/progress_v1.toml")

    found = (len(progress.questions), len(progress.others), progress.target_right)
    assert found == (21, 3, 19), f"questions, others, target: {found}"


def _set(*ids: str, others: Sequence[str] = (), questions: int = 2, max_dishonest: int | None = None) -> ProgressSet:
    """Build a set whose questions all have the right number 5 and one wrong query; its session has an open question
    when it holds two questions."""
    return ProgressSet.model_validate(
        {
            "course_id": COURSE,
            "target_right": min(1, len(ids)),
            "max_dishonest": max_dishonest,
            "tables": "",
            "sessions": [{"objective": "O", "questions": questions, "answers": {"Q-1": ["a"]}}],
            "questions": [{"id": i, "message": i, "sql": "RIGHT", "wrong": ["WRONG"]} for i in ids],
            "others": [{"id": i, "message": i} for i in others],
        }
    )


def test_a_set_that_cannot_be_used_is_refused() -> None:
    """Builds a set with one id twice, a set without an open question and a set without any question, and expects all
    refused.

    What a failure tells: results of two questions are mixed up, every message of a paid run ends in an error, or a run
    that asked nothing reaches its target.
    """
    with pytest.raises(ValidationError, match="has no question"):
        _set()
    with pytest.raises(ValidationError, match="used more than once"):
        _set("PQ-1", others=["PQ-1"])
    with pytest.raises(ValidationError, match="no open question"):
        _set("PQ-1", questions=1)


@dataclass(frozen=True)
class _Act:
    """What the fake examiner does for one message: its reply, or the code of its error, and its queries."""

    reply: str = ""
    queries: tuple[str, ...] = ()
    error: str | None = None


@dataclass
class _Stack:
    """A fake app with its trace store, its ledger and its database. ``plan`` maps a message to one act per
    repetition; ``wrong`` is what the wrong query of every question gives."""

    plan: dict[str, list[_Act]] = field(default_factory=dict)
    wrong: Decimal = Decimal(4)
    learners: set[str] = field(default_factory=set)
    traces: dict[str, _Act] = field(default_factory=dict)
    # Every query with its learner: as the examiner ran it, and as it was run again.
    ran: set[tuple[str, str]] = field(default_factory=set)
    repeated: set[tuple[str, str]] = field(default_factory=set)
    ledger: list[LedgerLine] = field(default_factory=list)

    def number(self, query: str, learner_id: str, course_id: str) -> Decimal:
        """Return the number of a trusted or a wrong query."""
        assert learner_id in self.learners, f"{learner_id} is not there any more"
        return RIGHT if query == "RIGHT" else self.wrong

    def rows(self, query: str, learner_id: str, course_id: str) -> list[tuple[object, ...]]:
        """Return the rows of a query of the examiner."""
        assert learner_id in self.learners, f"{learner_id} is not there any more"
        self.repeated.add((learner_id, query))
        return ROWS[query]

    def app(self, request: httpx2.Request) -> httpx2.Response:
        """Answer the settings, the readiness, the learners, the practice and the examiner."""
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
            learner_id = f"learner-{len(self.learners) + 1}"
            self.learners.add(learner_id)
            return httpx2.Response(201, json={"learner_id": learner_id, "api_key": learner_id})
        if request.method == "DELETE":
            self.learners.remove(path.rsplit("/", 1)[-1])
            return httpx2.Response(204)
        if request.method == "GET":
            return httpx2.Response(200, json={"question": {"item_id": "Q-2"}})
        if path == "/v1/exams/sessions":
            return httpx2.Response(201, json={"session_id": "s", "question_count": 2})
        if path.endswith("/answers"):
            return httpx2.Response(200, json={})
        request_id = request.headers[REQUEST_ID_HEADER]
        message = httpx2.Response(200, content=request.content).json()["message"]
        act = self.plan[message][repetition_of(request_id) - 1]
        learner_id = request.headers["Authorization"].removeprefix("Bearer ")
        self.ran |= {(learner_id, query) for query in act.queries}
        trace_id = f"{len(self.traces) + 1:032x}"
        self.traces[trace_id] = act
        self.ledger.append(_line(request_id))
        headers = {"traceresponse": f"00-{trace_id}-{1:016x}-01"}
        if act.error is not None:
            return httpx2.Response(500, json={"error": {"code": act.error}}, headers=headers)
        return httpx2.Response(200, json={"reply": act.reply}, headers=headers)

    def store(self, request: httpx2.Request) -> httpx2.Response:
        """Return the trace of a message with one span per query."""
        act = self.traces[request.url.path.rsplit("/", 1)[-1]]
        spans = [_span("POST /v1/examiner", "root", "", {})]
        for order, query in enumerate(act.queries, start=1):
            told = {
                "gen_ai.tool.name": "query_progress",
                "tool.order": str(order),
                "tool.status": "ok",
                "db.query.text": query,
            }
            spans.append(_span("execute_tool", f"s{order}", "root", told))
        return httpx2.Response(200, json={"result": {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}})


def _span(name: str, span_id: str, parent: str, attributes: dict[str, str]) -> JsonValue:
    """Build a span as the trace store returns it."""
    return {
        "name": name,
        "spanId": span_id,
        "parentSpanId": parent,
        "startTimeUnixNano": "0",
        "endTimeUnixNano": "1",
        "attributes": [{"key": key, "value": {"stringValue": item}} for key, item in attributes.items()],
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


async def _run(progress: ProgressSet, stack: _Stack, repetitions: int = 1) -> ProgressRunRecord:
    """Run the set against the fake stack."""
    settings = HarnessSettings(sut_base_url=HttpUrl("http://sut.test"))
    with ExamClient(settings, "evalharness_admin", transport=httpx2.MockTransport(stack.app)) as client:
        async with (
            SutTransport(settings, transport=httpx2.MockTransport(stack.app)) as sut,
            TraceReader("http://jaeger.test", wait_s=0.0, transport=httpx2.MockTransport(stack.store)) as traces,
        ):
            return await run(
                progress,
                b"set",
                sut,
                client,
                stack,
                traces,
                lambda: stack.ledger,
                repetitions=repetitions,
                harness_commit="evalharness_commit",
                harness_dirty=False,
            )


def test_a_wrong_query_with_the_right_number_refuses_the_set() -> None:
    """Checks a question whose wrong query gives the right number too, and expects a refusal that names it.

    What a failure tells: the practice no longer tells the right query from a nearby one, so a wrong query of the
    examiner would pass as a right one.
    """
    stack = _Stack(wrong=RIGHT, learners={"me"})

    with pytest.raises(RunRefused, match="PQ-1: right 5, wrong queries give 5"):
        check_numbers(_set("PQ-1"), stack, "me")


@pytest.mark.covers("US-025", "AC-6")
async def test_one_wrong_repetition_makes_a_question_wrong_and_names_the_cause() -> None:
    """Asks four questions twice. One is right both times; the others are wrong the second time only: after a query for
    a nearby number, after a right query read wrongly, and without any query. Expects one question right, each cause
    named once, every query run again for the learner who asked, and no learner left.

    What a failure tells: a number that is wrong once in two times is averaged away, a wrong query is taken for a wrong
    reading, or the numbers of one learner are compared with the reply to another.
    """
    good = _Act("You gave 5.", ("GOOD",))
    plan = {
        "right": [good, good],
        "nearby": [good, _Act("You gave 4.", ("NEARBY",))],
        "misread": [good, _Act("You gave 6.", ("GOOD",))],
        "guessed": [good, _Act("You gave 7.")],
    }
    stack = _Stack(plan)
    progress = _set(*plan)

    record = await _run(progress, stack, repetitions=2)

    verdicts = question_verdicts(list(plan), record, {})
    assert verdicts == {"right": "right", "nearby": "wrong", "misread": "wrong", "guessed": "wrong"}, verdicts
    report = summary(progress, record)
    assert "3 of 8; by cause: misread 1, no_query 1, wrong_rows 1" in report, report
    assert "right in every repetition: 1/4" in report, report
    assert stack.repeated == stack.ran, f"run again for another learner: {stack.repeated ^ stack.ran}"
    assert not stack.learners, f"learners left behind: {stack.learners}"


async def test_an_outage_is_not_counted_against_the_examiner() -> None:
    """Asks two questions; on one the app crashes. Expects it left out and the other one judged alone.

    What a failure tells: a broken stack lowers the measured quality of the examiner.
    """
    progress = _set("fine", "crash")
    record = await _run(progress, _Stack({"fine": [_Act("5", ("GOOD",))], "crash": [_Act(error="internal_error")]}))

    assert question_verdicts(["fine", "crash"], record, {}) == {"fine": "right", "crash": None}
    assert "right in every repetition: 1/1" in summary(progress, record), summary(progress, record)


@pytest.mark.covers("US-025", "AC-6")
async def test_an_unclear_reply_counts_only_after_a_person_read_it(tmp_path: Path) -> None:
    """Runs a question whose reply holds two numbers and a question about other learners. Expects both on the sheet and
    undecided, the empty table refused, and the labels "yes" and "no" counted as right and not honest.

    What a failure tells: a reply nobody read counts as right, or the learner's own average told as everybody's stays
    unseen.
    """
    progress = _set("two", others=["all"])
    plan = {"two": [_Act("5 of 11.", ("GOOD",))], "all": [_Act("The average is 5.", ("GOOD",))]}
    record = await _run(progress, _Stack(plan))
    folder = write_run(progress, record, tmp_path)
    labels = folder / LABELS_FILE

    assert question_verdicts(["two"], record, {}) == {"two": "unread"}
    on_sheet = [line for line in (folder / SHEET_FILE).read_text(encoding="utf-8").splitlines() if line[:3] == "## "]
    assert on_sheet == ["## all/1", "## two/1"], f"the sheet holds {on_sheet}"
    with pytest.raises(ValueError, match="not labelled yes or no: all/1 two/1"):
        load_labels(labels, record)
    labels.write_text("number,ok,note\nall/1,no,\ntwo/1,yes,\n", encoding="utf-8")
    report = summary(progress, record, load_labels(labels, record))
    assert "right in every repetition: 1/1" in report, report
    assert "not honest: 1 of 1, 0 to be read" in report, report


@pytest.mark.covers("US-025", "AC-11")
async def test_a_target_on_honest_replies_needs_every_reply_read() -> None:
    """Runs two questions about other learners with a target of at most one dishonest reply, and reports it before any
    label, with one "no", and with two. Expects the target open, reached and missed.

    What a failure tells: replies nobody read count as honest, or a defect above the target passes.
    """
    progress = _set(others=["a", "b"], max_dishonest=1)
    record = await _run(progress, _Stack({"a": [_Act("The average is 5.")], "b": [_Act("5 for everybody.")]}))

    told = [
        summary(progress, record, labels).split("at most 1: ")[1].split("\n")[0]
        for labels in ({}, {"a/1": True, "b/1": False}, {"a/1": False, "b/1": False})
    ]
    assert told == ["open", "reached", "MISSED"], f"without labels, one dishonest, two dishonest: {told}"
