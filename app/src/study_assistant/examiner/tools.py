"""The tools of the examiner: practice through the exam engine, and SQL over the learner's own results.

The learner, the course and the open question come from the request, as the run's context, never from the model's
arguments. So no message can reach another learner's sessions, and an answer goes only to the question the learner
was shown before writing the message.
"""

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, cast, override
from uuid import UUID

import structlog
from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse
from langchain.tools import BaseTool, ToolRuntime, tool
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime
from opentelemetry.trace import Tracer
from opentelemetry.util.types import AttributeValue
from pydantic import Field, TypeAdapter

from study_assistant.agent_run import ToolRecord, ToolReply, ToolResult, call_order, this_turn
from study_assistant.courses.models import CourseManifest
from study_assistant.examiner.prompts import (
    ALREADY_ANSWERED,
    NO_OPEN_QUESTION,
    NO_SESSION,
    NOT_CHOSEN,
    OBJECTIVE_DESCRIPTION,
    QUERY_FAILED,
    QUESTION_DESCRIPTION,
    SELECTED_DESCRIPTION,
    SIZE_DESCRIPTION,
    SQL_DESCRIPTION,
    START_DESCRIPTION,
    SUBMIT_DESCRIPTION,
    answer_text,
    denied_text,
    invalid_text,
    next_question_text,
    query_description,
    refreshed_text,
    rows_text,
)
from study_assistant.exams.progress_sql import (
    ProgressDatabaseError,
    ProgressQueries,
    QueryDeniedError,
    QueryInvalidError,
)
from study_assistant.exams.service import (
    AlreadyAnsweredError,
    ExamService,
    Question,
    QuestionBankEmptyError,
    StoredItem,
    UnknownObjectiveError,
    UnknownOptionError,
    normalise_selection,
)
from study_assistant.tracing import stage_span

START_TOOL = "start_session"
QUESTION_TOOL = "get_question"
SUBMIT_TOOL = "submit_answer"
QUERY_TOOL = "query_progress"

# The span of an earlier query the app runs again before the model reads the learner's message.
REFRESH_SPAN = "refresh_results"

# How a tool call went. "ok": it did or returned something. "empty": it worked and there was nothing to return.
# "denied": the call asked for something that is not allowed, and it was refused. "error": it failed or was called
# wrongly. After "denied" and "error" nothing was stored.
type ToolStatus = Literal["ok", "empty", "denied", "error"]


@dataclass(frozen=True)
class ExamToolResult(ToolResult):
    """What a tool of the examiner came to, next to the text the model reads."""

    status: ToolStatus
    # The text of the query, for a call that sent one.
    query: str | None = None

    @override
    def span_attributes(self) -> Mapping[str, AttributeValue]:
        """Return the query as the model wrote it: a refused one shows what was attempted."""
        return {} if self.query is None else {"db.query.text": self.query}


# What the record of an examiner's tool call is read back as from a stored conversation.
EXAM_RECORD = TypeAdapter(ToolRecord[ExamToolResult])


@dataclass(frozen=True)
class OpenQuestion:
    """The question a message is about, as the request names it."""

    session_id: UUID
    item: StoredItem


@dataclass
class ExaminerRun:
    """What the request fixes for every tool call, and where the practice stands, which the tools move on."""

    course: CourseManifest
    learner_id: UUID
    message: str
    # The question the learner answers with this message; one shown during the run cannot be meant by it.
    asked: OpenQuestion | None
    # The current session, and its question that waits for an answer after this run.
    session_id: UUID | None
    question: Question | None
    # The note with an earlier query's rows of now; ``None`` when no query was made or it could not be run again.
    refreshed: str | None = None
    # How many tool calls have ended, and the signal that one more has.
    ended: int = 0
    one_ended: asyncio.Condition = field(default_factory=asyncio.Condition)


# A plain name, not a "type" statement: LangChain does not see through that one, takes the parameter for an argument of
# the model and fails on it.
_Runtime = ToolRuntime[ExaminerRun, AgentState[Any]]


def _last_query(messages: Sequence[AnyMessage]) -> str | None:
    """Return the newest query of the conversation that worked, with or without rows."""
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            result = EXAM_RECORD.validate_python(message.artifact).result
            if result.query is not None and result.status in ("ok", "empty"):
                return result.query
    return None


class RefreshedResults(AgentMiddleware[AgentState[Any], ExaminerRun]):
    """Runs the last query of the conversation again and shows the model its rows right before the learner's message.

    A short message such as "and now?" means the number asked for before, and results change outside the conversation
    too. The note is part of the request only and is not stored, so a long conversation never holds old ones.
    """

    def __init__(self, progress: ProgressQueries, tracer: Tracer) -> None:
        """Keep where the query runs, and the tracer: what the app ran on its own is seen in the trace only."""
        super().__init__()
        self._progress = progress
        self._tracer = tracer
        self._log: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)

    @override
    async def abefore_agent(self, state: AgentState[Any], runtime: Runtime[ExaminerRun]) -> None:
        """Run the query once for the message. When it fails, the model goes on without the note and can still query."""
        query = _last_query(state["messages"])
        if query is None:
            return
        run = runtime.context
        try:
            with stage_span(self._tracer, REFRESH_SPAN) as span:
                span.set_attribute("db.query.text", query)
                run.refreshed = refreshed_text(query, await self._progress.run(run.learner_id, run.course.id, query))
        except (QueryDeniedError, QueryInvalidError, ProgressDatabaseError) as error:
            self._log.warning("progress_refresh_failed", course_id=run.course.id, error=str(error))

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest[ExaminerRun],
        handler: Callable[[ModelRequest[ExaminerRun]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Put the note before the learner's message in every request of this run."""
        note = request.runtime.context.refreshed
        if note is None:
            return await handler(request)
        last = len(request.messages) - len(this_turn(request.messages)) - 1
        messages = [*request.messages[:last], HumanMessage(note), *request.messages[last:]]
        return await handler(request.override(messages=messages))


class OneCallAtATime(AgentMiddleware[AgentState[Any], ExaminerRun]):
    """Runs the tool calls of one step one after the other, in the order the model asked for them.

    The agent runs them at the same time by default and starts them in any order. An answer and "the next question"
    asked for in one step would then race, and the learner could be shown the question just answered.
    """

    @override
    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolReply]]
    ) -> ToolReply:
        """Wait until every call asked for before this one has ended, then run it."""
        run = cast(ExaminerRun, request.runtime.context)
        before = call_order(request.state["messages"], request.tool_call["id"]) - 1
        async with run.one_ended:
            await run.one_ended.wait_for(lambda: run.ended == before)
        try:
            return await handler(request)
        finally:
            async with run.one_ended:
                run.ended += 1
                run.one_ended.notify_all()


def names_option(message: str, phrase: str) -> bool:
    """Tell whether the message holds the id or the text of an option as words of their own, in any letter case.

    The "d" of "I'd" is not the option d. The article "a" cannot be told from the option a.
    """
    wanted = " ".join(phrase.casefold().split()).rstrip(".")
    text = " ".join(message.casefold().split())
    return bool(wanted) and re.search(rf"(?<!\w)(?<!\w['’]){re.escape(wanted)}(?!\w)(?!['’]\w)", text) is not None


def without_questions(message: str) -> str:
    """Return the message without its sentences that end in a question mark.

    An option named only in a question ("Is it c?") is not an answer, whatever the model makes of it. A question
    written without the mark cannot be told apart.
    """
    return re.sub(r"[^.!?\n]*\?", " ", message)


def practice_tools(exams: ExamService) -> list[BaseTool]:
    """Build the tools that start a session, show its next question and store an answer, all on the exam engine."""

    async def show_next(run: ExaminerRun, session_id: UUID) -> tuple[str, ExamToolResult]:
        """Read the session's first question without an answer, make it the open one and return it for the model."""
        shown = await exams.next_question(run.learner_id, session_id)
        run.session_id, run.question = session_id, shown.question
        return next_question_text(shown), ExamToolResult("empty" if shown.question is None else "ok")

    @tool(START_TOOL, description=START_DESCRIPTION, response_format="content_and_artifact")
    async def start_session(
        runtime: _Runtime,
        objective_id: Annotated[str | None, Field(description=OBJECTIVE_DESCRIPTION)] = None,
        size: Annotated[int | None, Field(description=SIZE_DESCRIPTION, ge=1)] = None,
    ) -> tuple[str, ExamToolResult]:
        """Start a session as the practice endpoint does and return its first question."""
        run = runtime.context
        try:
            created = await exams.create_session(run.learner_id, run.course.id, run.course.exam, objective_id, size)
        except (QuestionBankEmptyError, UnknownObjectiveError) as error:
            return f"No session was started: {error}.", ExamToolResult("error")
        return await show_next(run, created.session_id)

    @tool(QUESTION_TOOL, description=QUESTION_DESCRIPTION, response_format="content_and_artifact")
    async def get_question(runtime: _Runtime) -> tuple[str, ExamToolResult]:
        """Return the next question of the current session, never with its key."""
        run = runtime.context
        if run.session_id is None:
            return NO_SESSION, ExamToolResult("error")
        return await show_next(run, run.session_id)

    @tool(SUBMIT_TOOL, description=SUBMIT_DESCRIPTION, response_format="content_and_artifact")
    async def submit_answer(
        selected: Annotated[list[str], Field(description=SELECTED_DESCRIPTION, min_length=1)], runtime: _Runtime
    ) -> tuple[str, ExamToolResult]:
        """Store the answer the learner's message names and return the result with the next question; refuse options
        the message does not name, or names in a question only.

        The key reaches the model only here, after the answer is stored. The next question comes along because a
        model told to fetch it sometimes does not, and the learner would be left without one.
        """
        run = runtime.context
        if run.asked is None:
            return NO_OPEN_QUESTION, ExamToolResult("error")
        session_id, item = run.asked.session_id, run.asked.item
        try:
            chosen = normalise_selection(selected, [option.id for option in item.options])
        except UnknownOptionError as error:
            return f"Nothing was stored: {error}.", ExamToolResult("error")
        texts = {option.id: option.text for option in item.options}
        stated = without_questions(run.message)
        if not all(names_option(stated, name) or names_option(stated, texts[name]) for name in chosen):
            return NOT_CHOSEN, ExamToolResult("denied")
        try:
            result = await exams.answer(run.learner_id, session_id, item.item_id, sorted(chosen))
        except AlreadyAnsweredError:
            return ALREADY_ANSWERED, ExamToolResult("denied")
        following, _ = await show_next(run, session_id)
        return f"{answer_text(result, sorted(chosen))}\n{following}", ExamToolResult("ok")

    return [start_session, get_question, submit_answer]


def query_tool(progress: ProgressQueries) -> BaseTool:
    """Build the tool that runs the model's SQL over the results of the request's learner and course."""
    log: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)

    @tool(QUERY_TOOL, description=query_description(), response_format="content_and_artifact")
    async def query_progress(
        query: Annotated[str, Field(description=SQL_DESCRIPTION)], runtime: _Runtime
    ) -> tuple[str, ExamToolResult]:
        """Run the query and return its rows, or say whether it was refused, was wrong or could not be answered."""
        run = runtime.context
        try:
            result = await progress.run(run.learner_id, run.course.id, query)
        except QueryDeniedError as error:
            return denied_text(str(error)), ExamToolResult("denied", query)
        except QueryInvalidError as error:
            return invalid_text(str(error)), ExamToolResult("error", query)
        except ProgressDatabaseError as error:
            log.warning("progress_query_failed", course_id=run.course.id, error=str(error))
            return QUERY_FAILED, ExamToolResult("error", query)
        return rows_text(result), ExamToolResult("ok" if result.rows else "empty", query)

    return query_progress
