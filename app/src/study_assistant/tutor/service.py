"""The tutor's reply to one message of a learner, written by an agent that chooses its own tools."""

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy, StructuredOutputValidationError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from opentelemetry.trace import Tracer
from pydantic import BaseModel, ConfigDict

from study_assistant.agent_run import ToolCallRecorder, ToolRecord, call_limit, run_agent, this_turn, tool_records
from study_assistant.answer.models import Citation
from study_assistant.answer.service import EmptyAnswerError, MalformedAnswerError, citation_of
from study_assistant.conversations.service import Conversations
from study_assistant.courses.models import CourseManifest
from study_assistant.glossary.repository import FoundTerm, GlossaryStore
from study_assistant.guard.service import EntryGuard, Verdict
from study_assistant.retrieval.service import CourseSearch
from study_assistant.settings import ChatSettings, SearchSettings
from study_assistant.tracing import stage_span
from study_assistant.tutor.prompts import TOOL_FAILED, tutor_agent_instructions
from study_assistant.tutor.tools import (
    LOOKUP_RECORD,
    TOOL_FAILURES,
    LookupResult,
    ToolStatus,
    TutorContext,
    glossary_tool,
    search_tool,
)

# The span of the request's trace that covers the whole run of the agent: its model calls and its tool calls.
TUTOR_SPAN = "tutor"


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
    # Citations of numbers no tool call of this conversation returned; they are left out of ``citations``.
    invalid_citations: int
    # The glossary entries looked up, word for word, so the learner sees the definition itself and its source.
    terms: list[FoundTerm]
    # Every tool call in the order the model asked for them; empty when it replied without a tool.
    tool_calls: list[ToolCallReport]
    # To be named in the next message, so that the tutor remembers this one; absent without a learner's key.
    conversation_id: UUID | None


class _TutorReply(BaseModel):
    """The final reply the model is asked for; the instructions name these fields."""

    model_config = ConfigDict(extra="forbid")
    reply: str
    # Numbers of the passages the reply uses, as the search tool gave them.
    citations: list[int]


# The types of this module an agent's stored state holds.
STORED_TYPES = (_TutorReply,)


class Tutor:
    """Reply to a learner's message about a course with an agent that has the tools the course allows."""

    def __init__(
        self,
        courses: Mapping[str, CourseManifest],
        model: BaseChatModel,
        search: CourseSearch,
        glossary: GlossaryStore,
        guard: EntryGuard,
        chat: ChatSettings,
        search_settings: SearchSettings,
        conversations: Conversations,
        tracer: Tracer,
    ) -> None:
        """Build the agents of every course, because the instructions and the tools differ; nothing is sent yet.

        A course has two: one that remembers a conversation and one that does not, for messages without a learner.

        The search tool uses the default number of hits and lowest score, as the other answers do. Only a course
        whose manifest lists a glossary gets the glossary tool: a tool that can never find anything would cost
        calls and tell the model that no term exists.
        """
        self._guard = guard
        self._conversations = conversations
        self._tracer = tracer
        self._max_model_calls = chat.max_model_calls
        searching = search_tool(search, search_settings.default_k, search_settings.min_score)
        looking_up = glossary_tool(glossary)
        recorder = ToolCallRecorder(tracer, LookupResult("error"), TOOL_FAILURES, TOOL_FAILED)
        # By course and by whether the agent remembers.
        self._agents: dict[tuple[str, bool], CompiledStateGraph[Any, TutorContext, Any, Any]] = {}
        for course in courses.values():
            has_glossary = any(source.role == "glossary" for source in course.sources)
            for remembers in (False, True):
                self._agents[course.id, remembers] = create_agent(
                    model,
                    [searching, looking_up] if has_glossary else [searching],
                    system_prompt=tutor_agent_instructions(course),
                    middleware=[call_limit(chat.max_model_calls), recorder],
                    response_format=ProviderStrategy(_TutorReply, strict=True),
                    context_schema=TutorContext,
                    checkpointer=conversations.checkpointer if remembers else None,
                )

    async def reply(
        self,
        course: CourseManifest,
        message: str,
        learner_id: UUID | None = None,
        verdict: Verdict | None = None,
        conversation_id: UUID | None = None,
    ) -> ChatReply:
        """Return the tutor's reply to ``message``; with ``learner_id`` the search covers that learner's uploads too.

        A run that uses up its model calls raises ``StepLimitError``. A failed model call raises an ``LlmError``;
        so does a last message without the asked-for form or without text. A failed tool does not raise: the model
        is told, and the reply lists the call as "error". The run is one span of the request's trace.

        The guard reads the message first and raises ``MessageRefusedError`` for an attack; ``verdict`` is what it
        already said about this message, so that it is not asked twice.

        A learner's message is remembered: it goes on with ``conversation_id``, or starts a conversation. One that
        cannot be gone on with raises a ``ConversationError``. A message that was refused or failed is not remembered.
        """
        if verdict is None:
            history = await self._conversations.check(learner_id, course.id, conversation_id)
            await self._guard.check(course, message, history)
        async with self._conversations.turn("tutor", learner_id, course.id, conversation_id, message) as turn:
            with stage_span(self._tracer, TUTOR_SPAN):
                try:
                    state = await run_agent(
                        self._agents[course.id, turn is not None],
                        [HumanMessage(message)],
                        TutorContext(course, learner_id),
                        self._max_model_calls,
                        turn.config if turn is not None else None,
                    )
                except StructuredOutputValidationError as error:
                    raise MalformedAnswerError from error
                final = state.get("structured_response")
                if not isinstance(final, _TutorReply):
                    raise MalformedAnswerError
                text = final.reply.strip()
                if not text:
                    raise EmptyAnswerError
            # A reply may cite a passage shown for an earlier message; the rest of the report is about this one only.
            citations, invalid = _cite(final.citations, tool_records(state["messages"], LOOKUP_RECORD))
            records = tool_records(this_turn(state["messages"]), LOOKUP_RECORD)
            if turn is not None:
                turn.reply = text
        # A term looked up twice is shown once.
        terms = {record.result.term.term_id: record.result.term for record in records if record.result.term}
        return ChatReply(
            reply=text,
            citations=citations,
            invalid_citations=invalid,
            terms=list(terms.values()),
            tool_calls=[ToolCallReport(tool=record.tool, status=record.result.status) for record in records],
            conversation_id=turn.conversation_id if turn is not None else None,
        )


def _cite(numbers: Sequence[int], records: Sequence[ToolRecord[LookupResult]]) -> tuple[list[Citation], int]:
    """Turn the passage numbers the model cited into citations and count the numbers no tool call returned.

    Two searches can return the same passage under two numbers; it is cited once.
    """
    shown = {number: hit for record in records for number, hit in record.result.passages.items()}
    cited = {shown[number].chunk_id: citation_of(shown[number]) for number in numbers if number in shown}
    return list(cited.values()), sum(number not in shown for number in numbers)
