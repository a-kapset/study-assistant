"""The tutor's reply to one message of a learner, written by an agent that chooses its own tools."""

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.structured_output import ProviderStrategy, StructuredOutputValidationError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from opentelemetry.trace import Tracer
from pydantic import BaseModel, ConfigDict

from study_assistant.answer.models import Citation
from study_assistant.answer.service import EmptyAnswerError, MalformedAnswerError, citation_of
from study_assistant.courses.models import CourseManifest
from study_assistant.glossary.repository import FoundTerm, GlossaryStore
from study_assistant.llm.providers import provider_errors
from study_assistant.retrieval.service import CourseSearch
from study_assistant.settings import ChatSettings, SearchSettings
from study_assistant.tracing import stage_span
from study_assistant.tutor.prompts import tutor_agent_instructions
from study_assistant.tutor.tools import (
    ToolCallRecorder,
    ToolRecord,
    ToolStatus,
    TutorContext,
    glossary_tool,
    search_tool,
)

# The span of the request's trace that covers the whole run of the agent: its model calls and its tool calls.
TUTOR_SPAN = "tutor"


class StepLimitError(Exception):
    """The tutor used up its model calls without coming to a reply."""

    def __init__(self, limit: int) -> None:
        """Name the limit, so a reader of the error knows which setting it is about."""
        super().__init__(f"the tutor did not come to a reply within {limit} model calls")


class ToolCallReport(BaseModel):
    """One tool call the tutor made: which tool, and how it went."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    tool: str
    status: ToolStatus


class ChatReply(BaseModel):
    """What the tutor replied, and what the reply rests on."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    reply: str
    # The passages the reply cites, each once, in the order the model first cited them.
    citations: list[Citation]
    # Citations of numbers no tool call of this request returned; they are left out of ``citations``.
    invalid_citations: int
    # The glossary entries looked up, word for word, so the learner sees the definition itself and its source.
    terms: list[FoundTerm]
    # Every tool call in the order the model asked for them; empty when it replied without a tool.
    tool_calls: list[ToolCallReport]


class _TutorReply(BaseModel):
    """The final reply the model is asked for; the instructions name these fields."""

    model_config = ConfigDict(extra="forbid")
    reply: str
    # Numbers of the passages the reply uses, as the search tool gave them.
    citations: list[int]


class Tutor:
    """Reply to a learner's message about a course with an agent that has the tools the course allows."""

    def __init__(
        self,
        courses: Mapping[str, CourseManifest],
        model: BaseChatModel,
        search: CourseSearch,
        glossary: GlossaryStore,
        chat: ChatSettings,
        search_settings: SearchSettings,
        tracer: Tracer,
    ) -> None:
        """Build one agent per course, because the instructions and the tools differ; nothing is sent yet.

        The search tool uses the default number of hits and lowest score, as the other answers do. Only a course
        whose manifest lists a glossary gets the glossary tool: a tool that can never find anything would cost
        calls and tell the model that no term exists.
        """
        self._tracer = tracer
        self._max_model_calls = chat.max_model_calls
        searching = search_tool(search, search_settings.default_k, search_settings.min_score)
        looking_up = glossary_tool(glossary)
        # "error": the other behaviour ends the run with a made-up message in place of a reply.
        limit: AgentMiddleware[Any, TutorContext, Any] = ModelCallLimitMiddleware(
            run_limit=chat.max_model_calls, exit_behavior="error"
        )
        self._agents: dict[str, CompiledStateGraph[Any, TutorContext, Any, Any]] = {}
        for course in courses.values():
            has_glossary = any(source.role == "glossary" for source in course.sources)
            self._agents[course.id] = create_agent(
                model,
                [searching, looking_up] if has_glossary else [searching],
                system_prompt=tutor_agent_instructions(course),
                middleware=[limit, ToolCallRecorder(tracer)],
                response_format=ProviderStrategy(_TutorReply, strict=True),
                context_schema=TutorContext,
            )

    async def reply(self, course: CourseManifest, message: str, learner_id: UUID | None = None) -> ChatReply:
        """Return the tutor's reply to ``message``; with ``learner_id`` the search covers that learner's uploads too.

        A run that uses up its model calls raises ``StepLimitError``. A failed model call raises an ``LlmError``;
        so does a last message without the asked-for form or without text. A failed tool does not raise: the model
        is told, and the reply lists the call as "error". The run is one span of the request's trace.
        """
        with stage_span(self._tracer, TUTOR_SPAN):
            try:
                with provider_errors():
                    state = await self._agents[course.id].ainvoke(
                        {"messages": [HumanMessage(message)]}, context=TutorContext(course, learner_id)
                    )
            except ModelCallLimitExceededError as error:
                raise StepLimitError(self._max_model_calls) from error
            except StructuredOutputValidationError as error:
                raise MalformedAnswerError from error
            final = state.get("structured_response")
            if not isinstance(final, _TutorReply):
                raise MalformedAnswerError
            text = final.reply.strip()
            if not text:
                raise EmptyAnswerError
        artifacts = [message.artifact for message in state["messages"] if isinstance(message, ToolMessage)]
        records = sorted((a for a in artifacts if isinstance(a, ToolRecord)), key=lambda record: record.order)
        citations, invalid = _cite(final.citations, records)
        # A term looked up twice is shown once.
        terms = {record.result.term.term_id: record.result.term for record in records if record.result.term}
        return ChatReply(
            reply=text,
            citations=citations,
            invalid_citations=invalid,
            terms=list(terms.values()),
            tool_calls=[ToolCallReport(tool=record.tool, status=record.result.status) for record in records],
        )


def _cite(numbers: Sequence[int], records: Sequence[ToolRecord]) -> tuple[list[Citation], int]:
    """Turn the passage numbers the model cited into citations and count the numbers no tool call returned.

    Two searches can return the same passage under two numbers; it is cited once.
    """
    shown = {number: hit for record in records for number, hit in record.result.passages.items()}
    cited = {shown[number].chunk_id: citation_of(shown[number]) for number in numbers if number in shown}
    return list(cited.values()), sum(number not in shown for number in numbers)
