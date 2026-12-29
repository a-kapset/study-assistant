"""The tools of the tutor, and the record every call of a tool leaves.

A tool gets from the model only what to look for. The course and the learner come from the request, as the run's
context, so no message and no tool call can reach another course or another learner's uploads.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, override
from uuid import UUID

import structlog
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.tools import BaseTool, ToolRuntime, tool
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.types import Command
from opentelemetry.trace import Tracer
from pydantic import Field

from study_assistant.answer.prompts import passages_block
from study_assistant.courses.models import CourseManifest
from study_assistant.embed.remote import EmbeddingServiceRequestError
from study_assistant.glossary.repository import FoundTerm, GlossaryStore
from study_assistant.retrieval.models import SearchHit
from study_assistant.retrieval.rerank import RerankServiceRequestError
from study_assistant.retrieval.service import CourseNotSearchableError, CourseSearch
from study_assistant.tracing import stage_span
from study_assistant.tutor.prompts import (
    GLOSSARY_DESCRIPTION,
    NO_PASSAGES,
    NO_TERM,
    QUERY_DESCRIPTION,
    SEARCH_DESCRIPTION,
    SEARCH_REDUCED,
    TERM_DESCRIPTION,
    TOOL_FAILED,
    term_block,
)

SEARCH_TOOL = "search_course_materials"
GLOSSARY_TOOL = "look_up_term"
# What a call of a tool that does not exist is recorded as: the name is written by the model, maybe from the
# learner's words, so it is not copied into a trace.
UNKNOWN_TOOL = "unknown"

# The span of one tool call; the attribute names with "gen_ai" are OpenTelemetry's own for this purpose.
TOOL_SPAN = "execute_tool"

# How a tool call went. "ok": it returned something. "empty": it worked and found nothing. "degraded": the search
# ran without a server it uses. "error": it failed or was called wrongly, and nothing was looked up.
type ToolStatus = Literal["ok", "empty", "degraded", "error"]

# The failures of a tool the tutor can go on after. Any other exception is a fault of the app and fails the request.
_TOOL_FAILURES = (CourseNotSearchableError, EmbeddingServiceRequestError, RerankServiceRequestError)

type _ToolReply = ToolMessage | Command[Any]


@dataclass(frozen=True)
class TutorContext:
    """What the request fixes for every tool call: the course, and the learner when a key was sent."""

    course: CourseManifest
    learner_id: UUID | None


@dataclass(frozen=True)
class ToolResult:
    """What one tool call returned, next to the text the model reads."""

    status: ToolStatus
    # The passages the model was shown, by the number it was shown.
    passages: Mapping[int, SearchHit] = field(default_factory=dict)
    term: FoundTerm | None = None

    def returned_ids(self) -> list[str]:
        """Return the ids of everything the model was shown: passages in their order, or the term."""
        ids = [hit.chunk_id for hit in self.passages.values()]
        return ids if self.term is None else [*ids, self.term.term_id]


@dataclass(frozen=True)
class ToolRecord:
    """One tool call of a request: its place among them, the tool and the result."""

    order: int
    tool: str
    result: ToolResult


def call_order(messages: Sequence[AnyMessage], call_id: str | None) -> int:
    """Return the place of a tool call among all calls the model has asked for in this request, from 1.

    Calls of one step run at the same time and end in any order, so the place is read from the model's messages
    and not counted as calls end.
    """
    asked = [call["id"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]
    return asked.index(call_id) + 1


def search_tool(search: CourseSearch, k: int, min_score: float) -> BaseTool:
    """Build the tool that searches the course of the request, with ``k`` hits and the lowest score ``min_score``."""

    @tool(SEARCH_TOOL, description=SEARCH_DESCRIPTION, response_format="content_and_artifact")
    async def search_course_materials(
        query: Annotated[str, Field(description=QUERY_DESCRIPTION)], runtime: ToolRuntime[TutorContext, AgentState[Any]]
    ) -> tuple[str, ToolResult]:
        """Search and return the passages as the model reads them, with the same passages by number.

        Every call has its own block of ``k`` numbers by its place in the request, so a number names one passage
        in the whole request, and the same run always gives the same numbers. Passages ranked by words only
        (the embedding server is down) were never checked against the lowest score and are not shown.
        """
        context = runtime.context
        result = await search.search(context.course.id, query, k, min_score, context.learner_id)
        if result.degraded_reason == "embedder_unavailable":
            return SEARCH_REDUCED, ToolResult("degraded")
        if not result.hits:
            return NO_PASSAGES, ToolResult(result.status)
        first = (call_order(runtime.state["messages"], runtime.tool_call_id) - 1) * k + 1
        return passages_block(result.hits, first), ToolResult(result.status, dict(enumerate(result.hits, start=first)))

    return search_course_materials


def glossary_tool(glossary: GlossaryStore) -> BaseTool:
    """Build the tool that looks a term up in the glossary of the request's course."""

    @tool(GLOSSARY_TOOL, description=GLOSSARY_DESCRIPTION, response_format="content_and_artifact")
    async def look_up_term(
        term: Annotated[str, Field(description=TERM_DESCRIPTION)], runtime: ToolRuntime[TutorContext, AgentState[Any]]
    ) -> tuple[str, ToolResult]:
        """Return the term's definition and source, or say that the glossary has no such term."""
        found = await glossary.find(runtime.context.course.id, term)
        if found is None:
            return NO_TERM, ToolResult("empty")
        return term_block(found), ToolResult("ok", term=found)

    return look_up_term


class ToolCallRecorder(AgentMiddleware[AgentState[Any], TutorContext]):
    """Runs every tool call inside a span of its own and gives its message a ``ToolRecord``.

    It stands around the tools, so a call with wrong arguments or of a tool that does not exist is recorded too.
    """

    def __init__(self, tracer: Tracer) -> None:
        """Keep the tracer."""
        super().__init__()
        self._tracer = tracer
        self._log: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)

    @override
    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[_ToolReply]]
    ) -> _ToolReply:
        """Run the call and return its message with the record; a known failure becomes a message with "error".

        The span holds the order, the tool, the status and the returned ids, never the arguments: the model writes
        them from the learner's words. The status is "error" until the call has ended well, so a call that raises
        anything at all never looks like one that found nothing.
        """
        call = request.tool_call
        name = request.tool.name if request.tool is not None else UNKNOWN_TOOL
        order = call_order(request.state["messages"], call["id"])
        try:
            with stage_span(self._tracer, TOOL_SPAN) as span:
                span.set_attribute("gen_ai.operation.name", "execute_tool")
                span.set_attribute("gen_ai.tool.name", name)
                span.set_attribute("tool.order", order)
                span.set_attribute("tool.status", "error")
                span.set_attribute("tool.returned_ids", [])
                message = await handler(request)
                if not isinstance(message, ToolMessage):
                    raise TypeError(f"tool {name} returned a {type(message).__name__}, not a message")
                # Without a result the call never reached the tool: the arguments or the tool's name were wrong.
                result = message.artifact if isinstance(message.artifact, ToolResult) else ToolResult("error")
                span.set_attribute("tool.status", result.status)
                span.set_attribute("tool.returned_ids", result.returned_ids())
        except _TOOL_FAILURES as error:
            self._log.warning("tool_failed", tool=name, error=str(error))
            result = ToolResult("error")
            message = ToolMessage(TOOL_FAILED, name=name, tool_call_id=call["id"], status="error")
        return message.model_copy(update={"artifact": ToolRecord(order, name, result)})
