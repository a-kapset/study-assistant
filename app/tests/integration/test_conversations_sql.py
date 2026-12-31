"""Conversations against a real PostgreSQL, as the app's own role, on the tables the migration run makes.

The unit tests keep conversations and histories in memory. These tests check what only the database can show: a
history that outlives the app, one reservation for two simultaneous messages, and nothing left after a deletion. The
model is played by a script and reached through the app's real client library.
"""

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import pytest
from opentelemetry.trace import NoOpTracer, NoOpTracerProvider
from pydantic import SecretStr

from study_assistant.answer.service import EmptyAnswerError
from study_assistant.conversations.repository import PostgresCheckpoints, PostgresConversationStore
from study_assistant.conversations.service import (
    ConversationBusyError,
    ConversationNotFoundError,
    Conversations,
    ConversationState,
    Exchange,
)
from study_assistant.courses.registry import load_courses
from study_assistant.db import PostgresDatabase
from study_assistant.glossary.repository import PostgresGlossaryStore
from study_assistant.learners.repository import PostgresLearnerStore
from study_assistant.learners.service import Learners
from study_assistant.retrieval.service import CourseSearch
from study_assistant.settings import (
    AdminSettings,
    ChatSettings,
    DbSettings,
    ProgressRoleSettings,
    SearchSettings,
    Settings,
)
from study_assistant.tutor.service import STORED_TYPES, ChatReply, Tutor
from study_assistant.tutor.tools import SEARCH_TOOL

from ..unit.conftest import (
    ADMIN_KEY,
    EMBEDDING,
    EMBEDDING_SERVICE,
    LLM,
    OPENAI,
    PASSAGE,
    RERANK,
    FakeEmbedder,
    FakeSearchStore,
    ScriptedProvider,
    ScriptStep,
    json_reply,
    passing_guard,
    tool_calls_reply,
)
from .conftest import APP_ROLE, APP_ROLE_PASSWORD

if TYPE_CHECKING:
    from .conftest import MigratedDatabase

pytestmark = [pytest.mark.database, pytest.mark.anyio]

# The repository's own course folder: app/tests/integration/<this file> -> repository root.
COURSE = load_courses(Path(__file__).resolve().parents[3] / "courses", ("demo",))["demo"]
# No course of these tests was ever ingested, so none has a row: a served course can be talked about before that.
OTHER_COURSE = "hill_board"
SEARCH = tool_calls_reply((SEARCH_TOOL, {"query": "dice"}))
# Only the model's settings are used, and the model is played by a script.
SETTINGS = Settings(
    db=DbSettings(password=SecretStr("unused")),
    progress_role=ProgressRoleSettings(password=SecretStr("unused")),
    embedding=EMBEDDING,
    embedding_service=EMBEDDING_SERVICE,
    rerank=RERANK,
    llm=LLM,
    openai=OPENAI,
    admin=AdminSettings(api_key=SecretStr(ADMIN_KEY)),
)
TABLES = ("conversations", "checkpoints", "checkpoint_blobs", "checkpoint_writes")


def _says(text: str, *citations: int) -> dict[str, object]:
    """The model replies with this text and cites these passages."""
    return json_reply({"reply": text, "citations": list(citations)})


def _conversations(database: PostgresDatabase) -> Conversations:
    """The conversations of the running app."""
    return Conversations(PostgresConversationStore(database), PostgresCheckpoints(database, STORED_TYPES), 20)


async def _send(
    database: PostgresDatabase, learner: UUID, message: str, *script: ScriptStep, conversation: UUID | None = None
) -> tuple[ChatReply, list[dict[str, Any]]]:
    """Send one message to a newly built tutor; return its reply and the requests the model got."""
    provider = ScriptedProvider(*script)
    tracer = NoOpTracer()
    search = CourseSearch(FakeSearchStore([PASSAGE]), FakeEmbedder(), tracer, strategy="vector", window=10)
    tutor = Tutor(
        {COURSE.id: COURSE},
        provider.model(SETTINGS),
        search,
        PostgresGlossaryStore(database),
        passing_guard(),
        ChatSettings(),
        SearchSettings(),
        _conversations(database),
        tracer,
    )
    reply = await tutor.reply(COURSE, message, learner, conversation_id=conversation)
    return reply, provider.requests


async def _learner(database: PostgresDatabase) -> UUID:
    """Register a learner as the admin endpoint does."""
    learner_id, _key = await Learners(PostgresLearnerStore(database)).register()
    return learner_id


def _rows(postgres: MigratedDatabase, learner: UUID) -> dict[str, int]:
    """Count the rows of the learner's conversations in each table, as the database owner."""
    with postgres.owner_connection() as conn:
        ids = [
            row[0]
            for row in conn.execute("SELECT conversation_id FROM conversations WHERE learner_id = %s", (learner,))
        ]
        counts = {}
        for table in TABLES:
            row = conn.execute(f"SELECT count(*) FROM {table} WHERE conversation_id = ANY(%s)", (ids,)).fetchone()  # noqa: S608
            counts[table] = row[0] if row is not None else 0
    return counts


@pytest.mark.covers("US-027", "AC-1", "AC-8")
async def test_a_conversation_goes_on_after_the_app_was_started_again(
    postgres: MigratedDatabase, app_database: PostgresDatabase
) -> None:
    """Sends a message, closes the app's connections and sends the next one through a new pool and a new tutor.

    Expects the model to see the first exchange, and the passage found then to be cited. Catches a history kept in
    memory only, and one the app's role cannot write or read back from the real tables.
    """
    learner = await _learner(app_database)
    first, _ = await _send(app_database, learner, "How many dice?", SEARCH, _says("Two dice.", 1))
    await app_database.close()
    again = PostgresDatabase(postgres.settings(APP_ROLE, APP_ROLE_PASSWORD), NoOpTracerProvider())
    await again.open()
    try:
        second, requests = await _send(
            again, learner, "Are you sure?", _says("Yes.", 1), conversation=first.conversation_id
        )
    finally:
        await again.close()

    shown = json.dumps(requests[0]["input"])
    assert "How many dice?" in shown and "Two dice." in shown, f"the model was shown {shown}"
    assert [c.chunk_id for c in second.citations] == [PASSAGE.chunk_id], f"the reply cites {second.citations}"


@pytest.mark.covers("US-027", "AC-5")
async def test_a_failed_message_is_not_in_the_stored_history(app_database: PostgresDatabase) -> None:
    """Lets a message end in an empty reply after a search, sends it again and reads what the model is shown.

    The failed try has stored its state in the real tables. Catches a next message that goes on from the newest
    state there instead of the last one that ended with a reply.
    """
    learner = await _learner(app_database)
    first, _ = await _send(app_database, learner, "How many dice?", _says("Two dice."))
    with pytest.raises(EmptyAnswerError):
        await _send(app_database, learner, "Why?", SEARCH, _says(" "), conversation=first.conversation_id)

    _, requests = await _send(app_database, learner, "Why?", _says("Fun."), conversation=first.conversation_id)

    shown = json.dumps(requests[0]["input"])
    assert (shown.count("Why?"), PASSAGE.text in shown) == (1, False), f"the model was shown {shown}"


@pytest.mark.covers("US-027", "AC-10")
async def test_deleting_a_learner_deletes_everything_that_was_said(
    postgres: MigratedDatabase, app_database: PostgresDatabase
) -> None:
    """Two learners talk to the tutor; one of them is deleted as the admin endpoint does it.

    Expects no row of that learner in any of the four tables and every row of the other one. Catches histories that
    outlive their owner: the library's own tables know nothing of learners.
    """
    gone, stays = await _learner(app_database), await _learner(app_database)
    for learner in (gone, stays):
        await _send(app_database, learner, "How many dice?", SEARCH, _says("Two dice.", 1))
    before = _rows(postgres, stays)
    assert before["checkpoints"] > 0 and before["checkpoint_blobs"] > 0, f"nothing was stored to delete: {before}"
    with postgres.owner_connection() as conn:
        threads = [
            row[0] for row in conn.execute("SELECT conversation_id FROM conversations WHERE learner_id = %s", (gone,))
        ]

    await Learners(PostgresLearnerStore(app_database)).remove(gone)

    with postgres.owner_connection() as conn:
        for table in TABLES:
            left = conn.execute(
                f"SELECT count(*) FROM {table} WHERE conversation_id = ANY(%s)",  # noqa: S608
                (threads,),
            ).fetchone()
            assert left == (0,), f"{left} rows of the deleted learner are left in {table}"
    assert _rows(postgres, stays) == before, "the deletion touched another learner's conversation"


@pytest.mark.covers("US-027", "AC-6")
async def test_of_messages_sent_at_the_same_time_one_gets_the_conversation(app_database: PostgresDatabase) -> None:
    """Asks for a free conversation four times at once, on four connections, and expects one to get it. Catches a
    check and a reservation in two steps, between which another message fits."""
    store = PostgresConversationStore(app_database)
    learner = await _learner(app_database)
    first, _ = await _send(app_database, learner, "How many dice?", _says("Two dice."))
    assert first.conversation_id is not None, "the first reply names no conversation"

    turns = await asyncio.gather(
        *(store.reserve(learner, COURSE.id, first.conversation_id, "tutor", 20) for _ in range(4))
    )

    assert sum(turn is not None for turn in turns) == 1, f"the conversation was given out as {turns}"


@pytest.mark.covers("US-027", "AC-6")
async def test_a_reservation_runs_out_and_its_late_reply_is_refused(
    postgres: MigratedDatabase, app_database: PostgresDatabase
) -> None:
    """Holds a conversation, moves the end of the reservation into the past instead of waiting five minutes, and
    lets another message in; then the first one ends.

    Expects the second message to get the conversation and the first to raise. Catches a conversation that stays
    closed for ever after a crash, and a late reply that overwrites what was said after it.
    """
    conversations = _conversations(app_database)
    learner = await _learner(app_database)
    first, _ = await _send(app_database, learner, "How many dice?", _says("Two dice."))

    with pytest.raises(ConversationBusyError):
        async with conversations.learner_turn("tutor", learner, COURSE.id, first.conversation_id, "Late?") as late:
            late.reply = "Too late."
            with postgres.owner_connection() as conn:
                conn.execute(
                    "UPDATE conversations SET turn_until = now() - interval '1 second' WHERE conversation_id = %s",
                    (first.conversation_id,),
                )
            await _send(app_database, learner, "Why?", _says("Fun."), conversation=first.conversation_id)

    _, requests = await _send(app_database, learner, "Really?", _says("Yes."), conversation=first.conversation_id)
    assert "Fun." in json.dumps(requests[0]["input"]), "the message that got the conversation was lost"


@pytest.mark.covers("US-027", "AC-10")
async def test_nothing_is_stored_for_a_conversation_deleted_during_a_message(
    postgres: MigratedDatabase, app_database: PostgresDatabase
) -> None:
    """Deletes the learner while the model is still replying, and expects a typed error and no row left. Catches a
    history that comes back after its deletion, and a database error that reaches the client as a fault of the app."""
    learner = await _learner(app_database)

    def delete_then_reply(_request: dict[str, Any]) -> dict[str, object]:
        """Delete the learner before the reply arrives."""
        with postgres.owner_connection() as conn:
            conn.execute("DELETE FROM learners WHERE learner_id = %s", (learner,))
        return _says("Two dice.")

    with postgres.owner_connection() as conn:
        before = conn.execute("SELECT count(*) FROM checkpoint_blobs").fetchone()
    with pytest.raises(ConversationNotFoundError):
        await _send(app_database, learner, "How many dice?", delete_then_reply)

    with postgres.owner_connection() as conn:
        after = conn.execute("SELECT count(*) FROM checkpoint_blobs").fetchone()
    assert after == before, f"{after} rows of histories, {before} before the message"


@pytest.mark.covers("US-027", "AC-3", "AC-7")
async def test_a_conversation_is_found_only_for_its_learner_and_course_and_below_its_limit(
    app_database: PostgresDatabase,
) -> None:
    """Asks for one stored conversation with the right names, with another learner, another course and an unknown id,
    and with a limit it has already reached.

    Expects the state and the reservation for the right names only. The unit tests of the endpoints assume this of
    the store; catches a condition missing from either statement.
    """
    store = PostgresConversationStore(app_database)
    learner, stranger = await _learner(app_database), await _learner(app_database)
    first, _ = await _send(app_database, learner, "How many dice?", _says("Two dice."))
    here = first.conversation_id
    assert here is not None, "the first reply names no conversation"

    for who, course, conversation in (
        (stranger, COURSE.id, here),
        (learner, OTHER_COURSE, here),
        (learner, COURSE.id, uuid4()),
    ):
        found = (
            await store.state(who, course, conversation),
            await store.reserve(who, course, conversation, "tutor", 20),
        )
        assert found == (None, None), f"found for ({who}, {course}, {conversation}): {found}"
    assert await store.state(learner, COURSE.id, here) == ConversationState(
        turns=1, busy=False, recent=(Exchange("tutor", "How many dice?", "Two dice."),)
    ), "wrong state"
    assert await store.reserve(learner, COURSE.id, here, "tutor", 1) is None, "a full conversation was reserved"
    assert await store.reserve(learner, COURSE.id, here, "tutor", 2) is not None, "a free conversation was refused"


@pytest.mark.covers("US-026", "AC-11")
async def test_the_last_two_exchanges_are_kept_in_order(app_database: PostgresDatabase) -> None:
    """Answers three messages in one conversation, the second one by the examiner, and reads the state.

    The texts hold a quote, a letter outside ASCII and the character with code 0, which PostgreSQL refuses in JSON.
    Expects the last two exchanges, oldest first, unchanged but for that character. The unit tests assume this of the
    store; catches a wrong order or number in the statement, and an answered message that fails when it is stored.
    """
    store = PostgresConversationStore(app_database)
    learner = await _learner(app_database)
    first, _ = await _send(app_database, learner, "How many dice?", _says("Two dice."))
    assert first.conversation_id is not None, "the first reply names no conversation"
    said = (Exchange("examiner", 'My "results"?\0', "One of two."), Exchange("tutor", "Où?", "East."))
    for exchange in said:
        turn = await store.reserve(learner, COURSE.id, first.conversation_id, exchange.agent, 20)
        assert turn is not None, "the conversation was not free"
        assert await store.complete(turn, "a checkpoint", exchange), "the turn was not completed"

    state = await store.state(learner, COURSE.id, first.conversation_id)

    assert state is not None, "the conversation is gone"
    assert state.recent == (Exchange("examiner", 'My "results"?', "One of two."), said[1]), f"kept: {state.recent}"
