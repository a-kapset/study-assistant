"""Conversations in PostgreSQL: whose they are, and the checkpoints that hold what was said."""

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, override
from uuid import UUID

import psycopg
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata, CheckpointTuple
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.postgres.base import BasePostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import sql
from psycopg.types.json import Jsonb

from study_assistant.conversations.service import (
    EXCHANGES_KEPT,
    Agent,
    ConversationNotFoundError,
    ConversationState,
    Exchange,
    Turn,
)
from study_assistant.db import Connection, Database

# How long a message keeps others out when the app dies before answering it. Longer than a message normally takes;
# one that takes even longer loses its place only if another message comes.
_RESERVED_FOR = "5 minutes"

# The learner and the course are part of every condition: a conversation of another learner or course is not found.
_STATE = """
SELECT turns, coalesce(turn_until > now(), false), recent FROM conversations
WHERE conversation_id = %s AND learner_id = %s AND course_id = %s
"""

_START = f"""
INSERT INTO conversations (learner_id, course_id, turn_token, turn_until)
VALUES (%s, %s, gen_random_uuid(), now() + interval '{_RESERVED_FOR}')
RETURNING conversation_id, turn_token
"""

# One statement, so of two messages sent at once only one finds the conversation free.
_RESERVE = f"""
UPDATE conversations SET turn_token = gen_random_uuid(), turn_until = now() + interval '{_RESERVED_FOR}'
WHERE conversation_id = %s AND learner_id = %s AND course_id = %s AND turns < %s
  AND (turn_until IS NULL OR turn_until <= now())
RETURNING turn_token, {{checkpoint}}
"""

# The new exchange is added at the end, and only the last ones are kept.
_COMPLETE = f"""
UPDATE conversations SET turns = turns + 1, {{checkpoint}} = %s, turn_token = NULL, turn_until = NULL, recent = (
    SELECT jsonb_agg(exchange ORDER BY place) FROM (
        SELECT exchange, place FROM jsonb_array_elements(recent || %s) WITH ORDINALITY AS said (exchange, place)
        ORDER BY place DESC LIMIT {EXCHANGES_KEPT}
    ) AS last_said
)
WHERE conversation_id = %s AND turn_token = %s
"""

_DELETE_EMPTY = "DELETE FROM conversations WHERE conversation_id = %s AND turn_token = %s AND turns = 0"

_RELEASE = """
UPDATE conversations SET turn_token = NULL, turn_until = NULL WHERE conversation_id = %s AND turn_token = %s
"""


class PostgresConversationStore:
    """The conversation store of the running app, on the app's connection pool."""

    def __init__(self, database: Database) -> None:
        """Keep the database; connections are taken from it per call."""
        self._database = database

    async def state(self, learner_id: UUID, course_id: str, conversation_id: UUID) -> ConversationState | None:
        """Read how many messages the conversation has, whether one is being answered, and the last exchanges."""
        async with self._database.connection() as conn:
            cursor = await conn.execute(_STATE, (conversation_id, learner_id, course_id))
            row = await cursor.fetchone()
        if row is None:
            return None
        return ConversationState(turns=row[0], busy=row[1], recent=tuple(Exchange(**said) for said in row[2]))

    async def start(self, learner_id: UUID, course_id: str, agent: Agent) -> Turn:
        """Insert a conversation that is reserved from the start."""
        async with self._database.connection() as conn:
            cursor = await conn.execute(_START, (learner_id, course_id))
            row = await cursor.fetchone()
        if row is None:
            raise RuntimeError("the database returned no id for the new conversation")
        return Turn(conversation_id=row[0], token=row[1], agent=agent, checkpoint_id=None)

    async def reserve(
        self, learner_id: UUID, course_id: str, conversation_id: UUID, agent: Agent, max_turns: int
    ) -> Turn | None:
        """Reserve the conversation if it is free and not full, and read where the agent goes on from."""
        async with self._database.connection() as conn:
            cursor = await conn.execute(
                sql.SQL(_RESERVE).format(checkpoint=_checkpoint_column(agent)),
                (conversation_id, learner_id, course_id, max_turns),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return Turn(conversation_id=conversation_id, token=row[0], agent=agent, checkpoint_id=row[1])

    async def complete(self, turn: Turn, checkpoint_id: str, exchange: Exchange) -> bool:
        """Move the agent on, keep the exchange and free the conversation, if the turn still holds it."""
        # PostgreSQL cannot store the character with code 0 in JSON; without this the answered message would fail here.
        said = {name: value.replace(chr(0), "") for name, value in asdict(exchange).items()}
        async with self._database.connection() as conn:
            cursor = await conn.execute(
                sql.SQL(_COMPLETE).format(checkpoint=_checkpoint_column(turn.agent)),
                (checkpoint_id, Jsonb(said), turn.conversation_id, turn.token),
            )
            return cursor.rowcount == 1

    async def abandon(self, turn: Turn) -> None:
        """Delete the conversation if nothing was ever answered in it, otherwise free it."""
        async with self._database.connection() as conn:
            await conn.execute(_DELETE_EMPTY, (turn.conversation_id, turn.token))
            await conn.execute(_RELEASE, (turn.conversation_id, turn.token))


def _checkpoint_column(agent: Agent) -> sql.Identifier:
    """Return the column that holds the agent's last complete checkpoint."""
    return sql.Identifier(f"{agent}_checkpoint")


class PostgresCheckpoints(BasePostgresSaver):
    """The checkpointer of the running app: LangGraph's own, on a connection borrowed from the app's pool per call.

    The library's saver keeps one connection or a pool of its own and can be made only while an event loop runs;
    the app builds its agents before that.
    """

    def __init__(self, database: Database, stored_types: Sequence[type]) -> None:
        """Keep the database. ``stored_types`` are the app's own types an agent's state holds: the serializer makes
        no other type from what it reads, apart from the library's own."""
        super().__init__(serde=JsonPlusSerializer(allowed_msgpack_modules=stored_types))
        self._database = database

    def _on(self, conn: Connection) -> AsyncPostgresSaver:
        """Return the library's saver on a borrowed connection."""
        # The saver asks for rows as dictionaries itself, so the row type of the connection does not matter.
        return AsyncPostgresSaver(conn, serde=self.serde)  # type: ignore[arg-type]

    @override
    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Read the checkpoint the config names, or the newest one of its thread."""
        async with self._database.connection() as conn:
            return await self._on(conn).aget_tuple(config)

    @override
    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Store a checkpoint. A conversation deleted while its message was answered raises
        ``ConversationNotFoundError``."""
        try:
            async with self._database.connection() as conn:
                return await self._on(conn).aput(config, checkpoint, metadata, new_versions)
        except psycopg.errors.ForeignKeyViolation as error:
            raise ConversationNotFoundError(_conversation_id(config)) from error

    @override
    async def aput_writes(
        self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str, task_path: str = ""
    ) -> None:
        """Store what a step has written before its checkpoint is complete."""
        try:
            async with self._database.connection() as conn:
                await self._on(conn).aput_writes(config, writes, task_id, task_path)
        except psycopg.errors.ForeignKeyViolation as error:
            raise ConversationNotFoundError(_conversation_id(config)) from error


def _conversation_id(config: RunnableConfig) -> UUID:
    """Return the conversation a thread belongs to."""
    return UUID(str(config["configurable"]["thread_id"]).partition(":")[0])
