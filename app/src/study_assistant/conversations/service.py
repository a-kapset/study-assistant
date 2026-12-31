"""Whose a conversation is, and which part of it an agent goes on from.

A learner's message is one turn. The turn reserves the conversation, the agent goes on from its last complete
checkpoint, and only a turn that ended with a reply moves that checkpoint on. So a message that failed half-way is
not part of the conversation and can be sent again.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, get_checkpoint_id

# The agents that remember; each sees only its own exchange with the learner.
type Agent = Literal["tutor", "examiner"]

# How many answered messages are kept for the classifier: the last one says what a short "yes" answers, the one before
# it what the learner goes back to.
EXCHANGES_KEPT = 2


class ConversationError(Exception):
    """A message cannot be taken into the conversation it names; no agent has replied to it."""

    code: ClassVar[str]


class ConversationNotFoundError(ConversationError):
    """The learner has no such conversation in this course."""

    code = "conversation_not_found"

    def __init__(self, conversation_id: UUID) -> None:
        """Name the id only: whether somebody else has it is not told."""
        super().__init__(f"there is no conversation {conversation_id} in this course")


class ConversationBusyError(ConversationError):
    """Another message of the conversation is being answered."""

    code = "conversation_busy"

    def __init__(self) -> None:
        """Say what to do: the same message can be sent later."""
        super().__init__("another message of this conversation is being answered; send this one after its reply")


class ConversationFullError(ConversationError):
    """The conversation has reached its limit of messages."""

    code = "conversation_full"

    def __init__(self, max_turns: int) -> None:
        """Name the limit, and say what to do."""
        super().__init__(f"the conversation has reached its limit of {max_turns} messages; start a new one")


@dataclass(frozen=True)
class Exchange:
    """One answered message of a conversation."""

    agent: Agent
    message: str
    reply: str


@dataclass(frozen=True)
class ConversationState:
    """What decides whether a conversation takes one more message, and how it went on last."""

    turns: int
    busy: bool
    # The last ``EXCHANGES_KEPT`` answered messages, of either agent, oldest first.
    recent: tuple[Exchange, ...]


@dataclass
class Turn:
    """One message being answered in a conversation it has reserved."""

    conversation_id: UUID
    # Proves the reservation: one that ran out and was given to another message has another token.
    token: UUID
    agent: Agent
    # Where the agent goes on from; ``None`` when it has said nothing in this conversation yet.
    checkpoint_id: str | None
    # What the agent replied; set by the agent when it has a reply the learner can be given.
    reply: str | None = None

    @property
    def config(self) -> RunnableConfig:
        """Return what tells an agent's run which history to read and where to write."""
        configurable: dict[str, Any] = {"thread_id": f"{self.conversation_id}:{self.agent}", "checkpoint_ns": ""}
        if self.checkpoint_id is not None:
            configurable["checkpoint_id"] = self.checkpoint_id
        return {"configurable": configurable}


class ConversationStore(Protocol):
    """Where conversations are kept. A conversation is only ever found for its own learner and course."""

    async def state(self, learner_id: UUID, course_id: str, conversation_id: UUID) -> ConversationState | None:
        """Return the state of the conversation, or ``None`` when the learner has none with this id."""
        ...

    async def start(self, learner_id: UUID, course_id: str, agent: Agent) -> Turn:
        """Create a conversation, reserved for its first message."""
        ...

    async def reserve(
        self, learner_id: UUID, course_id: str, conversation_id: UUID, agent: Agent, max_turns: int
    ) -> Turn | None:
        """Reserve the conversation for one message; ``None`` when it is not there, busy or full."""
        ...

    async def complete(self, turn: Turn, checkpoint_id: str, exchange: Exchange) -> bool:
        """Count the turn, move its agent on to ``checkpoint_id``, keep ``exchange`` as the newest one and end the
        reservation; return ``False`` and change nothing when the reservation is no longer the turn's."""
        ...

    async def abandon(self, turn: Turn) -> None:
        """End the reservation of a failed turn; a conversation without any answered message is deleted."""
        ...


class Conversations:
    """Decides whether a message may go on with a conversation, and keeps what was said when it was answered."""

    def __init__(self, store: ConversationStore, checkpointer: BaseCheckpointSaver[Any], max_turns: int) -> None:
        """Keep the store, the checkpointer the agents write their histories with, and the limit of messages."""
        self._store = store
        self.checkpointer = checkpointer
        self._max_turns = max_turns

    async def check(
        self, learner_id: UUID | None, course_id: str, conversation_id: UUID | None
    ) -> tuple[Exchange, ...]:
        """Return the last exchanges of the conversation, oldest first, or raise a ``ConversationError`` when it
        cannot take a message now.

        It is asked before the classifier, so a message that cannot be answered costs no model call. A message
        without a learner or without a conversation always passes and has no exchanges.
        """
        if learner_id is None or conversation_id is None:
            return ()
        state = await self._store.state(learner_id, course_id, conversation_id)
        if state is None:
            raise ConversationNotFoundError(conversation_id)
        if state.turns >= self._max_turns:
            raise ConversationFullError(self._max_turns)
        if state.busy:
            raise ConversationBusyError
        return state.recent

    @asynccontextmanager
    async def turn(
        self, agent: Agent, learner_id: UUID | None, course_id: str, conversation_id: UUID | None, message: str
    ) -> AsyncGenerator[Turn | None]:
        """As ``learner_turn``; without a learner there is nothing to remember and the block gets ``None``."""
        if learner_id is None:
            yield None
            return
        async with self.learner_turn(agent, learner_id, course_id, conversation_id, message) as turn:
            yield turn

    @asynccontextmanager
    async def learner_turn(
        self, agent: Agent, learner_id: UUID, course_id: str, conversation_id: UUID | None, message: str
    ) -> AsyncGenerator[Turn]:
        """Reserve the conversation, or a new one, while the block answers ``message``.

        The block puts the agent's reply into the turn. A block that ends well makes the agent's newest checkpoint the
        one the next message goes on from. A block that raises leaves the conversation as it was. A
        reservation lost in the meantime raises ``ConversationBusyError``: another message has gone on from the same
        place, so this reply cannot be part of the conversation.
        """
        if conversation_id is None:
            turn = await self._store.start(learner_id, course_id, agent)
        else:
            reserved = await self._store.reserve(learner_id, course_id, conversation_id, agent, self._max_turns)
            if reserved is None:
                # The check gives the reason; when it finds none, the other message has just ended.
                await self.check(learner_id, course_id, conversation_id)
                raise ConversationBusyError
            turn = reserved
        try:
            yield turn
            if turn.reply is None:
                raise RuntimeError(f"the {agent} ended its turn without a reply")
            exchange = Exchange(agent, message, turn.reply)
            if not await self._store.complete(turn, await self._newest_checkpoint(turn), exchange):
                raise ConversationBusyError
        except BaseException:
            # Also when the request is cancelled: the learner should not wait for the reservation to run out.
            await self._store.abandon(turn)
            raise

    async def _newest_checkpoint(self, turn: Turn) -> str:
        """Return the id of the last checkpoint the turn's agent has written."""
        thread: RunnableConfig = {
            "configurable": {"thread_id": turn.config["configurable"]["thread_id"], "checkpoint_ns": ""}
        }
        stored = await self.checkpointer.aget_tuple(thread)
        checkpoint_id = get_checkpoint_id(stored.config) if stored is not None else None
        if checkpoint_id is None or checkpoint_id == turn.checkpoint_id:
            raise RuntimeError(f"the {turn.agent} replied and stored no checkpoint")
        return checkpoint_id
