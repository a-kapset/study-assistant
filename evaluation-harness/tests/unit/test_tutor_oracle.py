"""The rule that compares the tutor's citations with the tool calls in the trace: the api test and every later run over
many messages trust it, so a mistake here would hide an invented source."""

import pytest
from pydantic import JsonValue

from evalharness.oracles.tutor import GLOSSARY_TOOL, RETURNED_IDS, SEARCH_TOOL, TOOL_NAME, TOOL_SPAN, check_citations
from evalharness.traces import Span, Trace


def _trace(*calls: tuple[str, list[JsonValue]]) -> Trace:
    """Build the trace of one request with a span for each tool call: the tool and the ids it returned."""
    spans = tuple(
        Span(TOOL_SPAN, f"s{place}", "tutor", "unset", 0.1, {TOOL_NAME: tool, RETURNED_IDS: ids})
        for place, (tool, ids) in enumerate(calls)
    )
    return Trace(spans=spans, raw="")


def test_passages_of_every_search_of_the_request_are_evidence() -> None:
    """Gives a reply that cites one passage of each of its two searches and expects nothing unsupported.

    What a failure tells: the rule reads only one of the searches, so it would accuse good replies of invented sources.
    """
    trace = _trace((SEARCH_TOOL, ["a", "b"]), (SEARCH_TOOL, ["c"]))

    check = check_citations({"r1": (["c", "a"], trace)})

    assert check.unsupported == {}, f"passages of the reply's own searches were refused: {check.unsupported}"


@pytest.mark.parametrize(
    "trace",
    [_trace((SEARCH_TOOL, ["a"])), _trace((SEARCH_TOOL, ["a"]), (GLOSSARY_TOOL, ["x"])), _trace((SEARCH_TOOL, []))],
    ids=["another passage", "id of a glossary entry", "search found nothing"],
)
def test_an_id_no_search_returned_is_named(trace: Trace) -> None:
    """Gives a reply that cites "x" when its search returned another passage, when "x" is only a glossary entry, and
    when the search found nothing. Expects "x" named each time.

    What a failure tells: the rule accepts a source that the learner cannot open as a passage of the course.
    """
    check = check_citations({"r1": (["x"], trace)})

    assert check.unsupported == {"r1": ("x",)}, f"the invented source was not named: {check.unsupported}"


def test_a_reply_is_judged_by_its_own_trace_only() -> None:
    """Gives two replies that both cite "a", which only the search of the first returned; expects the second named.

    What a failure tells: the evidence of all requests is mixed, so a passage that leaked from another request, maybe
    of another learner, would pass.
    """
    found, nothing = _trace((SEARCH_TOOL, ["a"])), _trace((SEARCH_TOOL, ["b"]))

    check = check_citations({"r1": (["a"], found), "r2": (["a"], nothing)})

    assert check.unsupported == {"r2": ("a",)}, f"expected only the second reply named, got {check.unsupported}"


def test_replies_without_citations_are_counted_apart() -> None:
    """Gives one reply that cites a passage and two that cite nothing; expects three replies, one of them citing.

    What a failure tells: a run whose replies cite nothing would look like a run whose citations are all right.
    """
    trace = _trace((SEARCH_TOOL, ["a"]))

    check = check_citations({"r1": (["a"], trace), "r2": ([], trace), "r3": ([], _trace())})

    assert (check.replies, check.citing) == (3, 1), f"expected 1 citing reply of 3, got {check}"
