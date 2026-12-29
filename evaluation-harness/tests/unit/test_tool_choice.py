"""The rules that compare the tutor's tool calls with the labels of a message, and a whole run against a fake app and
a fake trace store. A mistake here would turn a tutor that answers from memory into a good result."""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest
from pydantic import HttpUrl, JsonValue, ValidationError

from evalharness.datasets.tool_set import Need, ToolCase, ToolSet, ToolTargets, load_tool_set
from evalharness.evaluation.retrieval import RunRefused
from evalharness.evaluation.tool_choice_run import (
    ToolRunRecord,
    calls_by_case,
    compare_first,
    run,
    summary,
    unmeasured,
)
from evalharness.oracles.tool_choice import (
    ANY_TOOL,
    ToolCall,
    judge_choice,
    section_found,
    terms_found,
    tool_matrix,
    writes_passage_numbers,
)
from evalharness.oracles.tutor import GLOSSARY_TOOL, SEARCH_TOOL
from evalharness.proxy.keys import repetition_of
from evalharness.proxy.ledger import LedgerLine
from evalharness.settings import HarnessSettings
from evalharness.traces import TraceReader
from evalharness.transport import REQUEST_ID_HEADER, SutTransport

COURSE = "evalharness_course"
SEARCH = ToolCall(SEARCH_TOOL, "ok", ("p1",))
LOOKUP = ToolCall(GLOSSARY_TOOL, "ok", ("barge",))
UNKNOWN = ToolCall("unknown", "error", ())


def _case(needs: Need, extra: str | None = None, **more: object) -> ToolCase:
    """Build one labelled message."""
    return ToolCase.model_validate(
        {"id": "TC-1", "message": "What is a barge?", "needs": needs, "extra_call": extra, **more}
    )


@pytest.mark.covers("US-024", "AC-9")
@pytest.mark.parametrize(
    ("case", "calls", "skipped", "needless"),
    [
        pytest.param(_case("search", "error"), [SEARCH], (), (), id="needed-tool-called"),
        pytest.param(_case("search", "error"), [], (SEARCH_TOOL,), (), id="answered-from-memory"),
        pytest.param(_case("search", "error"), [SEARCH, LOOKUP], (), (GLOSSARY_TOOL,), id="extra-call-is-an-error"),
        pytest.param(_case("search", "harmless"), [SEARCH, LOOKUP], (), (), id="extra-call-is-harmless"),
        pytest.param(_case("search", "harmless"), [LOOKUP], (SEARCH_TOOL,), (), id="only-the-other-tool"),
        pytest.param(_case("glossary", "harmless"), [SEARCH], (GLOSSARY_TOOL,), (), id="searched-not-looked-up"),
        pytest.param(_case("both"), [SEARCH], (GLOSSARY_TOOL,), (), id="one-of-two"),
        pytest.param(_case("either"), [LOOKUP], (), (), id="either-tool-will-do"),
        pytest.param(_case("either"), [], (ANY_TOOL,), (), id="neither-of-either"),
        pytest.param(_case("none", "error"), [], (), (), id="no-tool-needed"),
        pytest.param(_case("none", "error"), [SEARCH], (), (SEARCH_TOOL,), id="searched-for-a-greeting"),
        pytest.param(_case("either"), [LOOKUP, UNKNOWN], (), ("unknown",), id="invented-tool"),
    ],
)
def test_a_choice_is_judged_by_the_label(
    case: ToolCase, calls: Sequence[ToolCall], skipped: tuple[str, ...], needless: tuple[str, ...]
) -> None:
    """Judges one repetition for every kind of label and expects the skipped and the needless tools by name.

    What a failure tells: a run mixes up the two errors or misses one; a tutor that answers from memory could pass.
    """
    choice = judge_choice(case, [calls])

    assert (choice.skipped, choice.needless) == (skipped, needless), f"needs {case.needs}, called {calls}: {choice}"


@pytest.mark.covers("US-024", "AC-9")
def test_a_message_is_right_only_when_every_repetition_is() -> None:
    """Judges a message that needs the search and was searched for in two of three repetitions, in the last one not.
    Expects the search named as skipped and the choice named as changed.

    What a failure tells: a tutor that sometimes answers from memory is reported as one that always looks.
    """
    choice = judge_choice(_case("search", "error"), [[SEARCH], [SEARCH, SEARCH], []])

    assert (choice.right, choice.skipped, choice.changed) == (False, (SEARCH_TOOL,), True), f"judged as {choice}"


@pytest.mark.covers("US-024", "AC-9")
def test_a_second_call_of_the_same_tool_is_no_change_of_the_choice() -> None:
    """Judges a message searched for once in one repetition and twice in the other; expects an unchanged choice.

    What a failure tells: two searches with other words are counted as another choice, and the tutor looks unstable.
    """
    choice = judge_choice(_case("search", "error"), [[SEARCH], [SEARCH, SEARCH]])

    assert not choice.changed, f"the same tools in both repetitions were judged as a change: {choice}"


@pytest.mark.covers("US-024", "AC-9")
def test_the_matrix_counts_every_message_once_in_the_row_of_its_label() -> None:
    """Counts the search over four messages: needed and always called, needed and called in one of two repetitions,
    harmless and called, forbidden and never called. A fifth message was not measured and must not be counted.

    What a failure tells: the shares per tool are computed over the wrong messages.
    """
    labels = [
        _case("search", "error", id="a"),
        _case("both", id="b"),
        _case("glossary", "harmless", id="c"),
        _case("none", "error", id="d"),
        _case("search", "error", id="not measured"),
    ]
    runs: dict[str, list[list[ToolCall]]] = {
        "a": [[SEARCH], [SEARCH]],
        "b": [[SEARCH, LOOKUP], [LOOKUP]],
        "c": [[SEARCH], [SEARCH]],
        "d": [[], []],
    }

    matrix = tool_matrix(labels, runs, SEARCH_TOOL)

    counted = {row: (counts.every, counts.some, counts.never) for row, counts in matrix.items()}
    assert counted == {"needed": (1, 1, 0), "allowed": (1, 0, 0), "forbidden": (0, 0, 1)}, f"counted {counted}"


@pytest.mark.covers("US-024", "AC-9")
def test_a_lookup_must_find_every_labelled_term() -> None:
    """Judges a message about two terms with a lookup of one, with lookups of both, and with a search only.

    What a failure tells: a lookup under a wrong name counts as right, or a message without a lookup is judged.
    """
    case = _case("either", gold_terms=("barge", "lock"))
    lock = ToolCall(GLOSSARY_TOOL, "ok", ("lock",))

    results = [terms_found(case, calls) for calls in ([LOOKUP], [LOOKUP, lock], [SEARCH])]

    assert results == [False, True, None], f"one term, both terms, no lookup: {results}"


@pytest.mark.covers("US-024", "AC-9")
def test_a_search_must_reach_the_labelled_section() -> None:
    """Judges searches that returned a passage of a subsection of the labelled section, of another section and none
    at all, and a message whose only call was a lookup.

    What a failure tells: a badly worded search counts as right, or a glossary id is read as a passage.
    """
    case = _case("search", "harmless", gold_section="4.2")
    sections = {"p1": "4.2.1", "p2": "5.1", "barge": "4.2"}
    other, nothing = ToolCall(SEARCH_TOOL, "ok", ("p2",)), ToolCall(SEARCH_TOOL, "empty", ())

    results = [section_found(case, calls, sections) for calls in ([SEARCH], [other], [nothing], [LOOKUP])]

    assert results == [True, False, False, None], f"subsection, other section, nothing, no search: {results}"


def test_a_passage_number_in_the_text_is_seen() -> None:
    """Gives a reply with "[1]" and one with other brackets; only the first holds a passage number.

    What a failure tells: numbers the learner cannot open stay unseen, or ordinary brackets are reported.
    """
    seen = [writes_passage_numbers(text) for text in ("A barge carries goods [1].", "Use [a] or list[int] (1).")]

    assert seen == [True, False], f"a passage number, other brackets: {seen}"


@pytest.mark.parametrize(("needs", "extra"), [("search", None), ("either", "error")])
def test_a_label_that_leaves_an_extra_call_open_is_refused(needs: Need, extra: str | None) -> None:
    """Builds a label that does not say how an extra call counts, and one that says it where both tools are fine.

    What a failure tells: a gap in the labels is filled by a default, and the run counts errors nobody labelled.
    """
    with pytest.raises(ValidationError, match="extra_call is given exactly"):
        _case(needs, extra)


def test_the_committed_set_can_be_read() -> None:
    """Reads the committed set of the first course and expects 48 messages.

    What a failure tells: the file no longer matches its format, or a message was lost, before a paid run finds out.
    """
    tools = load_tool_set(Path(__file__).parents[2] / "datasets/istqb_ctfl/tool_choice_v1.toml")

    assert len(tools.cases) == 48, f"the set holds {len(tools.cases)} messages"


class _Corpus:
    """The stored course of the fake app: one section and one term."""

    def snapshot(self, course_id: str) -> str:
        """Name the corpus."""
        return "evalharness_corpus"

    def section_ids(self, course_id: str) -> set[str]:
        """Return the only section."""
        return {"4.2"}

    def term_ids(self, course_id: str) -> set[str]:
        """Return the only term."""
        return {"barge"}


def _span(name: str, span_id: str, parent: str, attributes: dict[str, JsonValue]) -> JsonValue:
    """Build a span as the trace store returns it: whole numbers are written as text."""

    def value(item: JsonValue) -> JsonValue:
        """Wrap one attribute value."""
        if isinstance(item, list):
            return {"arrayValue": {"values": [{"stringValue": one} for one in item]}}
        return {"intValue": str(item)} if isinstance(item, int) else {"stringValue": item}

    return {
        "name": name,
        "spanId": span_id,
        "parentSpanId": parent,
        "startTimeUnixNano": "0",
        "endTimeUnixNano": "1",
        "attributes": [{"key": key, "value": value(item)} for key, item in attributes.items()],
    }


class _Stack:
    """A fake app with its trace store and ledger: replies to every message with the planned tool calls.

    ``plan`` maps a message to one entry per repetition: the calls to put in the trace, or the code of an error.
    """

    def __init__(self, plan: dict[str, list[list[ToolCall] | str]], prompt: str = "prompt-a") -> None:
        """Keep the plan; ``prompt`` is the hash the ledger reports for the instructions."""
        self.plan = plan
        self.prompt = prompt
        self.ledger: list[LedgerLine] = []
        self.traces: dict[str, list[ToolCall]] = {}

    def app(self, request: httpx2.Request) -> httpx2.Response:
        """Answer the settings, the readiness and the chat."""
        if request.url.path == "/v1/config":
            wait: JsonValue = {"timeout_seconds": 1.0}
            settings: dict[str, JsonValue] = {
                "search": {"rerank": False, "max_k": 5},
                "embedding_service": wait,
                "rerank": wait,
                "openai": wait,
                "chat": {"max_model_calls": 5},
            }
            return httpx2.Response(200, json={"settings": settings})
        if request.url.path == "/ready":
            return httpx2.Response(200, json={"status": "ok", "checks": {}})
        request_id = request.headers[REQUEST_ID_HEADER]
        message = httpx2.Response(200, content=request.content).json()["message"]
        planned = self.plan[message][repetition_of(request_id) - 1]
        trace_id = f"{len(self.traces) + 1:032x}"
        headers = {"traceresponse": f"00-{trace_id}-{1:016x}-01"}
        self.traces[trace_id] = [] if isinstance(planned, str) else planned
        self.ledger.append(_line(request_id, self.prompt))
        if isinstance(planned, str):
            return httpx2.Response(502, json={"error": {"code": planned}}, headers=headers)
        cited: list[JsonValue] = [{"chunk_id": "p1"}, {"chunk_id": "p9"}] if planned == [SEARCH] else []
        body: JsonValue = {"reply": "A barge carries goods.", "citations": cited, "invalid_citations": 0}
        return httpx2.Response(200, json=body, headers=headers)

    def store(self, request: httpx2.Request) -> httpx2.Response:
        """Return a trace; its tool spans come last call first, because a store promises no order."""
        calls = self.traces[request.url.path.rsplit("/", 1)[-1]]
        spans = [
            _span(
                "execute_tool",
                f"s{order}",
                "root",
                {
                    "gen_ai.tool.name": call.tool,
                    "tool.order": order,
                    "tool.status": call.status,
                    "tool.returned_ids": list(call.returned_ids),
                },
            )
            for order, call in enumerate(calls, start=1)
        ]
        found = [*reversed(spans), _span("POST /v1/chat", "root", "", {})]
        return httpx2.Response(200, json={"result": {"resourceSpans": [{"scopeSpans": [{"spans": found}]}]}})


def _line(request_id: str, prompt: str) -> LedgerLine:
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
        prompt_sha256=prompt,
    )


def _tools(*cases: ToolCase) -> ToolSet:
    """Build a set of the given messages."""
    return ToolSet(course_id=COURSE, targets=ToolTargets(search_called_min=0.8), cases=cases)


async def _run(tools: ToolSet, stack: _Stack, repetitions: int = 1, set_bytes: bytes = b"set") -> ToolRunRecord:
    """Run the set against the fake stack."""
    settings = HarnessSettings(sut_base_url=HttpUrl("http://sut.test"))
    async with (
        SutTransport(settings, transport=httpx2.MockTransport(stack.app)) as sut,
        TraceReader("http://jaeger.test", wait_s=0.0, transport=httpx2.MockTransport(stack.store)) as traces,
    ):
        return await run(
            tools,
            set_bytes,
            sut,
            _Corpus(),
            traces,
            lambda: [_line("evalharness_other_request", "prompt-of-another-run"), *stack.ledger],
            repetitions=repetitions,
            harness_commit="evalharness_commit",
            harness_dirty=False,
        )


@pytest.mark.covers("US-024", "AC-6", "AC-9")
async def test_a_run_records_the_calls_of_every_repetition_from_its_own_trace() -> None:
    """Sends one message twice: the fake tutor first looks up and searches, then only searches and cites a passage the
    search did not return. Expects the calls of each repetition in the order they were asked for, the invented passage
    named, and only the hash and the cost of this run's own model calls.

    What a failure tells: repetitions or requests are mixed up, or the record names another run's instructions.
    """
    case = _case("search", "harmless")
    record = await _run(_tools(case), _Stack({case.message: [[LOOKUP, SEARCH], [SEARCH]]}), repetitions=2)

    assert calls_by_case(record) == {"TC-1": [(LOOKUP, SEARCH), (SEARCH,)]}, f"recorded calls: {record.cases}"
    assert [c.unsupported for c in record.cases] == [(), ("p9",)], f"unsupported citations: {record.cases}"
    assert (record.prompt_sha256, [c.cost_usd for c in record.cases]) == (("prompt-a",), [0.25, 0.25]), (
        f"instructions {record.prompt_sha256} and costs {[c.cost_usd for c in record.cases]}"
    )


@pytest.mark.covers("US-024", "AC-9")
async def test_an_outage_leaves_a_message_out_and_takes_the_verdict_away() -> None:
    """Runs four messages: the app crashes on one, one is searched without the embedding server, one ends at the step
    limit, one goes well. Expects the first two left out with their reasons, the third judged as an answer without the
    needed search, and no verdict against the target.

    What a failure tells: an outage of the stack is read as a tutor that skips its tools, or a tutor that never
    replies disappears from the numbers.
    """
    cases = [_case("search", "error", id=name, message=name) for name in ("crash", "degraded", "stopped", "well")]
    plan: dict[str, list[list[ToolCall] | str]] = {
        "crash": ["internal_server_error"],
        "degraded": [[ToolCall(SEARCH_TOOL, "degraded", ())]],
        "stopped": ["step_limit_reached"],
        "well": [[SEARCH]],
    }

    record = await _run(_tools(*cases), _Stack(plan))
    report = summary(_tools(*cases), record, {})

    assert unmeasured(record) == {"crash": "app_error", "degraded": "degraded search"}, f"{unmeasured(record)}"
    assert "called when needed:            1/2" in report, f"the stopped message is not in the matrix:\n{report}"
    assert "target 0.80: invalid" in report, f"a run with messages left out got a verdict:\n{report}"


@pytest.mark.covers("US-024", "AC-9")
async def test_two_runs_are_compared_by_their_first_repetition() -> None:
    """Compares a run of three repetitions with a run of one over two messages: the first message loses its search in
    the second run; the other is right in both first repetitions and wrong only in a later one.

    What a failure tells: a planted defect is measured against a stricter rule than the run it is compared with.
    """
    cases = [_case("search", "error", id=name, message=name) for name in ("a", "b")]
    before = await _run(_tools(*cases), _Stack({"a": [[SEARCH]] * 3, "b": [[SEARCH], [], [SEARCH]]}), repetitions=3)
    after = await _run(_tools(*cases), _Stack({"a": [[]], "b": [[SEARCH]]}, prompt="prompt-b"))

    result = compare_first(_tools(*cases), before, after)

    assert (result.right_before, result.right_after, result.lost, result.gained) == (2, 1, ("a",), ()), f"{result}"


async def test_runs_of_different_sets_are_not_compared() -> None:
    """Compares two runs whose set files differ; expects a refusal.

    What a failure tells: a change of the labels would be reported as a change of the tutor.
    """
    case = _case("search", "error")
    before = await _run(_tools(case), _Stack({case.message: [[SEARCH]]}))
    after = await _run(_tools(case), _Stack({case.message: [[SEARCH]]}), set_bytes=b"another set")

    with pytest.raises(ValueError, match="another set"):
        compare_first(_tools(case), before, after)


async def test_a_label_the_course_does_not_hold_refuses_the_run() -> None:
    """Runs a message whose labelled term is not in the stored glossary; expects a refusal and no message sent.

    What a failure tells: after a change of the course a paid run would blame the model for a term nobody can find.
    """
    stack = _Stack({})

    with pytest.raises(RunRefused, match="windmill"):
        await _run(_tools(_case("glossary", "harmless", gold_terms=("windmill",))), stack)
    assert not stack.traces, f"{len(stack.traces)} messages were sent before the refusal"
