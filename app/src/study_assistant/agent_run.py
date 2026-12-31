"""What the app's agents share: how a run is bounded, how its failures are named, and the record of every tool call."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

import structlog
from langchain.agents.middleware import AgentMiddleware, AgentState, ModelCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from opentelemetry.trace import Tracer
from opentelemetry.util.types import AttributeValue
from pydantic import TypeAdapter

from study_assistant.llm.providers import provider_errors
from study_assistant.tracing import stage_span

# What a call of a tool that does not exist is recorded as: the name is written by the model, maybe from the
# learner's words, so it is not copied into a trace.
UNKNOWN_TOOL = "unknown"

# The span of one tool call; the attribute names with "gen_ai" are OpenTelemetry's own for this purpose.
TOOL_SPAN = "execute_tool"

type ToolReply = ToolMessage | Command[Any]


class StepLimitError(Exception):
    """An agent used up its model calls without coming to a reply."""

    def __init__(self, limit: int) -> None:
        """Name the limit, so a reader of the error knows which setting it is about."""
        super().__init__(f"the agent did not come to a reply within {limit} model calls")


@dataclass(frozen=True)
class ToolResult:
    """What one tool call came to, next to the text the model reads. Each agent adds what its tools return."""

    status: str

    def span_attributes(self) -> Mapping[str, AttributeValue]:
        """Return what the span of the call says besides its order, tool and status."""
        return {}


@dataclass(frozen=True)
class ToolRecord[R: ToolResult]:
    """One tool call of a request: its place among them, the tool and the result."""

    order: int
    tool: str
    result: R


def call_limit(max_model_calls: int) -> AgentMiddleware[Any, Any, Any]:
    """Return the part of an agent that ends its run after ``max_model_calls`` calls of the model."""
    # "error": the other behaviour ends the run with a made-up message in place of a reply.
    return ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="error")


async def run_agent(
    agent: CompiledStateGraph[Any, Any, Any, Any],
    messages: Sequence[AnyMessage],
    context: object,
    max_model_calls: int,
    conversation: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Run the agent on the messages and return its final state.

    ``conversation`` names the history an agent with a checkpointer goes on from; the state then holds the earlier
    messages too.

    ``max_model_calls`` is the limit the agent was built with; reaching it raises ``StepLimitError``. A failed model
    call raises an ``LlmError``.
    """
    try:
        with provider_errors():
            return await agent.ainvoke(
                {"messages": list(messages)},
                conversation,
                context=context,
                # The state is stored once, at the end: no run is ever taken up again in its middle.
                durability=None if conversation is None else "exit",
            )
    except ModelCallLimitExceededError as error:
        raise StepLimitError(max_model_calls) from error


def this_turn(messages: Sequence[AnyMessage]) -> Sequence[AnyMessage]:
    """Return what the agent did for the message it answers now: everything after the learner's last message."""
    return messages[max(i for i, message in enumerate(messages) if isinstance(message, HumanMessage)) + 1 :]


def call_order(messages: Sequence[AnyMessage], call_id: str | None) -> int:
    """Return the place of a tool call among all calls the model has asked for in this request, from 1.

    Calls made for earlier messages of the conversation do not count.

    Calls of one step run at the same time and end in any order, so the place is read from the model's messages
    and not counted as calls end.
    """
    answers = [message for message in this_turn(messages) if isinstance(message, AIMessage)]
    asked = [call["id"] for message in answers for call in message.tool_calls]
    return asked.index(call_id) + 1


def tool_records[R: ToolResult](
    messages: Sequence[AnyMessage], record_type: TypeAdapter[ToolRecord[R]]
) -> list[ToolRecord[R]]:
    """Return the records of the tool calls among ``messages``, for one message of the learner in the order the model
    asked for them.

    A record that was stored with the conversation comes back as a plain dictionary; ``record_type`` makes a record
    of it again. One that does not fit raises, so a passage shown earlier never gets lost silently.
    """
    records = [record_type.validate_python(m.artifact) for m in messages if isinstance(m, ToolMessage)]
    return sorted(records, key=lambda record: record.order)


class ToolCallRecorder[R: ToolResult](AgentMiddleware[AgentState[Any], Any]):
    """Runs every tool call inside a span of its own and gives its message a ``ToolRecord``.

    It stands around the tools, so a call with wrong arguments or of a tool that does not exist is recorded too.
    """

    def __init__(
        self, tracer: Tracer, failed: R, failures: tuple[type[Exception], ...] = (), failure_text: str = ""
    ) -> None:
        """Keep the tracer and what a failed call is recorded as.

        ``failures`` are the errors of a tool the agent can go on after; the model then reads ``failure_text``. Any
        other exception is a fault of the app and fails the request.
        """
        super().__init__()
        self._tracer = tracer
        self._failed = failed
        self._failures = failures
        self._failure_text = failure_text
        self._log: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)

    @override
    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolReply]]
    ) -> ToolReply:
        """Run the call and return its message with the record; a known failure becomes a message with "error".

        The span holds the order, the tool, the status and what the result itself gives it, never the arguments as
        such: the model writes them from the learner's words. The status is "error" until the call has ended well,
        so a call that raises anything at all never looks like one that found nothing.
        """
        call = request.tool_call
        name = request.tool.name if request.tool is not None else UNKNOWN_TOOL
        order = call_order(request.state["messages"], call["id"])
        try:
            with stage_span(self._tracer, TOOL_SPAN) as span:
                span.set_attribute("gen_ai.operation.name", "execute_tool")
                span.set_attribute("gen_ai.tool.name", name)
                span.set_attribute("tool.order", order)
                span.set_attribute("tool.status", self._failed.status)
                span.set_attributes(self._failed.span_attributes())
                message = await handler(request)
                if not isinstance(message, ToolMessage):
                    raise TypeError(f"tool {name} returned a {type(message).__name__}, not a message")
                # Without a result the call never reached the tool: the arguments or the tool's name were wrong.
                result = message.artifact if isinstance(message.artifact, type(self._failed)) else self._failed
                span.set_attribute("tool.status", result.status)
                span.set_attributes(result.span_attributes())
        except self._failures as error:
            self._log.warning("tool_failed", tool=name, error=str(error))
            result = self._failed
            message = ToolMessage(self._failure_text, name=name, tool_call_id=call["id"], status="error")
        return message.model_copy(update={"artifact": ToolRecord(order, name, result)})
