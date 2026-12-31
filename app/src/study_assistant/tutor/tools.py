"""The tools of the tutor.

A tool gets from the model only what to look for. The course and the learner come from the request, as the run's
context, so no message and no tool call can reach another course or another learner's uploads.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, override
from uuid import UUID

from langchain.agents.middleware import AgentState
from langchain.tools import BaseTool, ToolRuntime, tool
from opentelemetry.util.types import AttributeValue
from pydantic import Field, TypeAdapter

from study_assistant.agent_run import ToolRecord, ToolResult, call_order, this_turn, tool_records
from study_assistant.answer.prompts import passages_block
from study_assistant.courses.models import CourseManifest
from study_assistant.embed.remote import EmbeddingServiceRequestError
from study_assistant.glossary.repository import FoundTerm, GlossaryStore
from study_assistant.retrieval.models import SearchHit
from study_assistant.retrieval.rerank import RerankServiceRequestError
from study_assistant.retrieval.service import CourseNotSearchableError, CourseSearch
from study_assistant.tutor.prompts import (
    GLOSSARY_DESCRIPTION,
    NO_PASSAGES,
    NO_TERM,
    QUERY_DESCRIPTION,
    SEARCH_DESCRIPTION,
    SEARCH_REDUCED,
    TERM_DESCRIPTION,
    term_block,
)

SEARCH_TOOL = "search_course_materials"
GLOSSARY_TOOL = "look_up_term"

# How a tool call went. "ok": it returned something. "empty": it worked and found nothing. "degraded": the search
# ran without a server it uses. "error": it failed or was called wrongly, and nothing was looked up.
type ToolStatus = Literal["ok", "empty", "degraded", "error"]

# The failures of a tool the tutor can go on after. Any other exception is a fault of the app and fails the request.
TOOL_FAILURES = (CourseNotSearchableError, EmbeddingServiceRequestError, RerankServiceRequestError)


@dataclass(frozen=True)
class TutorContext:
    """What the request fixes for every tool call: the course, and the learner when a key was sent."""

    course: CourseManifest
    learner_id: UUID | None


@dataclass(frozen=True)
class LookupResult(ToolResult):
    """What a tool of the tutor returned, next to the text the model reads."""

    status: ToolStatus
    # The passages the model was shown, by the number it was shown.
    passages: Mapping[int, SearchHit] = field(default_factory=dict)
    term: FoundTerm | None = None

    @override
    def span_attributes(self) -> Mapping[str, AttributeValue]:
        """Return the ids of everything the model was shown: passages in their order, or the term."""
        ids = [hit.chunk_id for hit in self.passages.values()]
        return {"tool.returned_ids": ids if self.term is None else [*ids, self.term.term_id]}


# What the record of a tutor's tool call is read back as from a stored conversation.
LOOKUP_RECORD = TypeAdapter(ToolRecord[LookupResult])


def search_tool(search: CourseSearch, k: int, min_score: float) -> BaseTool:
    """Build the tool that searches the course of the request, with ``k`` hits and the lowest score ``min_score``."""

    @tool(SEARCH_TOOL, description=SEARCH_DESCRIPTION, response_format="content_and_artifact")
    async def search_course_materials(
        query: Annotated[str, Field(description=QUERY_DESCRIPTION)], runtime: ToolRuntime[TutorContext, AgentState[Any]]
    ) -> tuple[str, LookupResult]:
        """Search and return the passages as the model reads them, with the same passages by number.

        Every call has its own block of ``k`` numbers by its place in the request, after the numbers of earlier
        messages, so a number names one passage in the whole conversation, and the same run always gives the same
        numbers. Passages ranked by words only
        (the embedding server is down) were never checked against the lowest score and are not shown.
        """
        context = runtime.context
        result = await search.search(context.course.id, query, k, min_score, context.learner_id)
        if result.degraded_reason == "embedder_unavailable":
            return SEARCH_REDUCED, LookupResult("degraded")
        if not result.hits:
            return NO_PASSAGES, LookupResult(result.status)
        messages = runtime.state["messages"]
        earlier = tool_records(messages[: len(messages) - len(this_turn(messages))], LOOKUP_RECORD)
        # Read from what was shown and not counted: ``k`` may have been another one then.
        used = max((number for record in earlier for number in record.result.passages), default=0)
        first = used + (call_order(messages, runtime.tool_call_id) - 1) * k + 1
        return passages_block(result.hits, first), LookupResult(
            result.status, dict(enumerate(result.hits, start=first))
        )

    return search_course_materials


def glossary_tool(glossary: GlossaryStore) -> BaseTool:
    """Build the tool that looks a term up in the glossary of the request's course."""

    @tool(GLOSSARY_TOOL, description=GLOSSARY_DESCRIPTION, response_format="content_and_artifact")
    async def look_up_term(
        term: Annotated[str, Field(description=TERM_DESCRIPTION)], runtime: ToolRuntime[TutorContext, AgentState[Any]]
    ) -> tuple[str, LookupResult]:
        """Return the term's definition and source, or say that the glossary has no such term."""
        found = await glossary.find(runtime.context.course.id, term)
        if found is None:
            return NO_TERM, LookupResult("empty")
        return term_block(found), LookupResult("ok", term=found)

    return look_up_term
