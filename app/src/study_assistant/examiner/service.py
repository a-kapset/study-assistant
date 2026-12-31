"""The examiner's reply to one message of a learner, written by an agent that chooses its own tools."""

from collections.abc import Mapping
from typing import Any
from uuid import UUID

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from opentelemetry.trace import Tracer
from pydantic import BaseModel, ConfigDict

from study_assistant.agent_run import ToolCallRecorder, call_limit, run_agent, this_turn, tool_records
from study_assistant.answer.service import EmptyAnswerError
from study_assistant.conversations.service import Conversations
from study_assistant.courses.models import CourseManifest
from study_assistant.examiner.prompts import examiner_instructions, open_question_block
from study_assistant.examiner.tools import (
    EXAM_RECORD,
    ExaminerRun,
    ExamToolResult,
    OneCallAtATime,
    OpenQuestion,
    RefreshedResults,
    ToolStatus,
    practice_tools,
    query_tool,
)
from study_assistant.exams.progress_sql import ProgressQueries
from study_assistant.exams.service import (
    ExamService,
    ItemNotInSessionError,
    Question,
    SessionNotFoundError,
    question_of,
)
from study_assistant.guard.service import EntryGuard, Verdict
from study_assistant.llm.providers import final_text
from study_assistant.settings import ChatSettings
from study_assistant.tracing import stage_span

# The span of the request's trace that covers the whole run of the agent: its model calls and its tool calls.
EXAMINER_SPAN = "examiner"


class ExaminerToolCall(BaseModel):
    """One tool call the examiner made: which tool, and how it went."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    tool: str
    status: ToolStatus


class ExaminerReply(BaseModel):
    """What the examiner replied, and where the practice stands after it."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    # Without the open question: the client shows it from ``question``.
    reply: str
    # The current session, to be named in the next message; absent when there is none.
    session_id: UUID | None
    # The question that waits for the learner's answer, as it is stored and not as the model put it, without its key.
    question: Question | None
    # Every tool call in the order the model asked for them; empty when it replied without a tool.
    tool_calls: list[ExaminerToolCall]
    # To be named in the next message, so that the examiner remembers this one.
    conversation_id: UUID


class Examiner:
    """Reply to a learner's message with an agent that runs practice sessions and reads the learner's results."""

    def __init__(
        self,
        courses: Mapping[str, CourseManifest],
        model: BaseChatModel,
        exams: ExamService,
        progress: ProgressQueries,
        guard: EntryGuard,
        chat: ChatSettings,
        conversations: Conversations,
        tracer: Tracer,
    ) -> None:
        """Build one agent per course, because the instructions name the course; nothing is sent yet."""
        self._exams = exams
        self._guard = guard
        self._conversations = conversations
        self._tracer = tracer
        self._max_model_calls = chat.max_model_calls
        tools = [*practice_tools(exams), query_tool(progress)]
        self._agents: dict[str, CompiledStateGraph[Any, ExaminerRun, Any, Any]] = {
            course.id: create_agent(
                model,
                tools,
                system_prompt=examiner_instructions(course),
                middleware=[
                    call_limit(chat.max_model_calls),
                    RefreshedResults(progress, tracer),
                    OneCallAtATime(),
                    ToolCallRecorder(tracer, ExamToolResult("error")),
                ],
                context_schema=ExaminerRun,
                checkpointer=conversations.checkpointer,
            )
            for course in courses.values()
        }

    async def reply(
        self,
        course: CourseManifest,
        learner_id: UUID,
        message: str,
        session_id: UUID | None = None,
        item_id: str | None = None,
        verdict: Verdict | None = None,
        conversation_id: UUID | None = None,
    ) -> ExaminerReply:
        """Return the examiner's reply to ``message``.

        ``session_id`` is the session the learner practises in and ``item_id`` its question the message is about.
        Because the request names the question, the same message sent twice cannot answer the question after it. A
        session the learner does not have in this course raises ``SessionNotFoundError`` and a question the session
        does not hold ``ItemNotInSessionError``; no model is called then.

        The message is remembered: it goes on with ``conversation_id``, or starts a conversation. One that cannot be
        gone on with raises a ``ConversationError``. A message that was refused or failed is not remembered.

        A run that uses up its model calls raises ``StepLimitError``; a failed model call or a reply without text
        raises an ``LlmError``. Before the first call the guard reads the message and raises ``MessageRefusedError``
        for an attack; ``verdict`` is what it already said about this message, so that it is not asked twice. What the
        tools stored before a failure stays stored. The run is one span of the request's trace.
        """
        run, messages = await self._prepare(course, learner_id, message, session_id, item_id)
        if verdict is None:
            history = await self._conversations.check(learner_id, course.id, conversation_id)
            await self._guard.check(course, message, history, question_shown=item_id is not None)
        async with self._conversations.learner_turn(
            "examiner", learner_id, course.id, conversation_id, message
        ) as turn:
            with stage_span(self._tracer, EXAMINER_SPAN):
                state = await run_agent(self._agents[course.id], messages, run, self._max_model_calls, turn.config)
                last = state["messages"][-1]
                text = final_text(last).strip() if isinstance(last, AIMessage) else ""
                if not text:
                    raise EmptyAnswerError
            turn.reply = text
        return ExaminerReply(
            reply=text,
            session_id=run.session_id,
            question=run.question,
            tool_calls=[
                ExaminerToolCall(tool=record.tool, status=record.result.status)
                for record in tool_records(this_turn(state["messages"]), EXAM_RECORD)
            ],
            conversation_id=turn.conversation_id,
        )

    async def _prepare(
        self, course: CourseManifest, learner_id: UUID, message: str, session_id: UUID | None, item_id: str | None
    ) -> tuple[ExaminerRun, list[AnyMessage]]:
        """Check the session and the question the request names; return the run's context and its first messages."""
        run = ExaminerRun(course, learner_id, message, asked=None, session_id=session_id, question=None)
        if session_id is None:
            if item_id is not None:
                raise ItemNotInSessionError(f"the question {item_id} was named without its session")
            return run, [HumanMessage(message)]
        state = await self._exams.state(learner_id, session_id)
        if state.course_id != course.id:
            raise SessionNotFoundError(f"no session {session_id} in the course {course.id}")
        if item_id is None:
            return run, [HumanMessage(message)]
        item = next((candidate for candidate in state.items if candidate.item_id == item_id), None)
        if item is None:
            raise ItemNotInSessionError(f"the session {session_id} has no question {item_id}")
        question = question_of(item)
        stored = state.answers.get(item_id)
        run.asked = OpenQuestion(session_id, item)
        run.question = question if stored is None else None
        given = None if stored is None else sorted(stored.selected)
        return run, [HumanMessage(open_question_block(question, given)), HumanMessage(message)]
