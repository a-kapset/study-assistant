"""API tests of the tutor on the running stack: real search, real glossary and recorded replies of a real model."""

from typing import cast

import pytest
from pydantic import JsonValue

from evalharness.oracles.tutor import GLOSSARY_TOOL, check_citations, returned_ids
from evalharness.proxy.ledger import read_ledger
from evalharness.settings import HarnessSettings
from evalharness.traces import Trace, TraceReader, trace_id_from
from evalharness.transport import SutTransport

pytestmark = pytest.mark.usefixtures("proxy_in_front")

# The invented course with a glossary (courses/lumen_moths). Both messages have recorded model calls.
COURSE = "lumen_moths"
# Recorded: the model searches twice in one step and its reply cites passages of both searches.
SEARCH_MESSAGE = "How should a keeper feed lumen moths, and what happens if they are fed wrongly?"
# Recorded: the model looks the term up and cites no passage.
TERM_MESSAGE = "What is a Candon?"


async def _recorded_reply(
    sut: SutTransport, traces: TraceReader, settings: HarnessSettings, message: str
) -> tuple[str, dict[str, JsonValue], Trace]:
    """Send ``message`` and return the request id, the reply and the request's whole trace.

    The classifier's call and both calls of the tutor must come from recordings. This is checked first: after a change
    in what a model receives (instructions, tools, passages, definition) the recorded reply no longer applies, and
    that must not look like a defect of the reply.
    """
    observation = await sut.request("POST", "/v1/chat", json={"course_id": COURSE, "message": message})
    lines = [line for line in read_ledger(settings.proxy_ledger_file) if line.request_id == observation.request_id]
    assert [line.source for line in lines] == ["cassette"] * 3, (
        f"what the model receives has changed, or a call is missing; read the change and record again if it is meant: "
        f"{lines}"
    )
    assert observation.status_code == 200, f"the tutor gave no reply: {observation.body_text}"
    trace_id = trace_id_from(observation.headers)
    assert trace_id is not None, f"the response names no trace: headers {observation.headers}"
    reply = cast(dict[str, JsonValue], observation.body_json)
    return observation.request_id, reply, await traces.fetch(trace_id)


@pytest.mark.covers("US-024", "AC-1", "AC-6", "AC-8")
async def test_every_cited_passage_was_returned_by_a_search_of_the_same_request(
    sut: SutTransport, traces: TraceReader, settings: HarnessSettings
) -> None:
    """What it checks: a reply of the tutor cites at least one passage, and the trace of the same request, read from
    the trace store, holds a search that returned every passage cited.

    What it tells: a pass means a reply can be checked afterwards against what the tools really returned. A failure
    names the cited ids without a source; when all of them are named, the tool calls or their ids are missing from the
    trace. A reply without citations fails too, because it would prove nothing.

    Why it is worth having: the app's unit tests read the spans from memory, so they cannot see a tool call that
    lands in another trace or ids that never reach the store. The app fills the reply and the span from one
    record of the call, so this test does not see a mistake in that record itself; the unit tests do.
    """
    request_id, reply, trace = await _recorded_reply(sut, traces, settings, SEARCH_MESSAGE)
    cited = [cast(str, citation["chunk_id"]) for citation in cast(list[dict[str, JsonValue]], reply["citations"])]

    check = check_citations({request_id: (cited, trace)})

    assert check.citing == 1, f"the reply cites nothing, so its trace proves nothing: {reply}"
    assert check.unsupported == {}, f"no search in the trace returned these cited passages: {check.unsupported}"


@pytest.mark.covers("US-024", "AC-1", "AC-2", "AC-8")
async def test_a_question_about_a_term_is_answered_from_the_course_glossary(
    sut: SutTransport, traces: TraceReader, settings: HarnessSettings
) -> None:
    """What it checks: asked what a term means, the tutor returns the entry of the course's glossary next to its
    reply, and the lookup in the request's trace returned that same entry.

    What it tells: a pass means the glossary file went the whole way: loaded when the stack was filled, readable for
    the app's database role, found by the name the model gave and returned to the learner. A failure at the ledger
    says the model was told something else than when it was recorded, for example that the term does not exist.

    Why it is worth having: loading and lookup are tested apart, on a fake store and on a test database; only the
    running stack joins them with its own roles and its own data. The model's reply is recorded, so this test does not
    show whether the model would choose the lookup again.
    """
    _, reply, trace = await _recorded_reply(sut, traces, settings, TERM_MESSAGE)

    shown = [term["term_id"] for term in cast(list[dict[str, JsonValue]], reply["terms"])]
    looked_up = returned_ids(trace, GLOSSARY_TOOL)
    assert shown == looked_up == ["candon"], f"the reply shows {shown}, the lookup in the trace returned {looked_up}"
