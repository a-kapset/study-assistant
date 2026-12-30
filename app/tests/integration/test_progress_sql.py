"""Queries about practice results against a real PostgreSQL, as the role the app runs them with.

The queries here stand for what a language model may write, the worst included, and are sent straight to the code that
runs them, without a model. What stops a bad query is the database itself: the rights of the role, the views and the
settings of the connection, all prepared by the app's own migration run. So only a real database can show it.
"""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID

import pytest
from psycopg import sql

from study_assistant.db import PostgresDatabase
from study_assistant.examiner.prompts import VIEW_COLUMNS
from study_assistant.exams.bank import BankItem, BankOption, BankSource
from study_assistant.exams.progress_sql import (
    MAX_ROWS,
    PROGRESS_VIEWS,
    PostgresProgressQueries,
    ProgressDatabaseError,
    QueryDeniedError,
    QueryInvalidError,
)
from study_assistant.exams.repository import PostgresExamStore
from study_assistant.exams.service import ExamService
from study_assistant.ingest.repository import PostgresCorpusStore
from study_assistant.learners.repository import PostgresLearnerStore
from study_assistant.learners.service import Learners
from study_assistant.settings import ProgressRoleSettings

from .conftest import PROGRESS_ROLE_PASSWORD

if TYPE_CHECKING:
    from .conftest import FixedLengthEmbedder, MigratedDatabase

pytestmark = [pytest.mark.database, pytest.mark.anyio]

COURSE = "river_board"
OTHER_COURSE = "hill_board"
# The tables a query could try to change.
TABLES = ("learners", "bank_items", "exam_sessions", "exam_session_items", "exam_answers")


def _item(item_id: str, objective_id: str) -> BankItem:
    """One question of an invented course with the options a to c and the key b."""
    return BankItem(
        id=item_id,
        stem=f"Question {item_id} about the board.",
        options=tuple(BankOption(id=option_id, text=f"Answer {option_id}") for option_id in "abc"),
        keys=("b",),
        objective_id=objective_id,
        source=BankSource(document="board_questions.pdf", version="1", question=item_id),
    )


BANK = (_item("Q1", "OBJ-01"), _item("Q2", "OBJ-01"), _item("Q3", "OBJ-02"))


@dataclass(frozen=True)
class Practice:
    """The queries under test and three learners: one with answers, another with other answers, one who only started."""

    queries: PostgresProgressQueries
    learner: UUID
    other: UUID
    beginner: UUID


@pytest.fixture
async def practice(
    postgres: MigratedDatabase, app_database: PostgresDatabase, embedder: FixedLengthEmbedder
) -> AsyncIterator[Practice]:
    """Practise through the exam service, so every row is one the app writes itself.

    The learner answers Q1 rightly and Q2 wrongly in the course and Q1 rightly in the other course. The other learner
    answers all three questions rightly in the course. The beginner starts a session and answers nothing.
    """
    corpus = PostgresCorpusStore(app_database)
    exams = ExamService(PostgresExamStore(app_database))
    for course_id in (COURSE, OTHER_COURSE):
        async with corpus.course_writer(course_id, embedder.space) as writer:
            await writer.save_course(f"Course {course_id}", "en")
        await exams.load_bank(course_id, BANK)
    learners = Learners(PostgresLearnerStore(app_database))
    learner, other, beginner = [(await learners.register())[0] for _ in range(3)]
    # The other learner comes first, so a query that reads all rows meets a row of someone else first.
    given = {
        (other, COURSE): {"Q1": "b", "Q2": "b", "Q3": "b"},
        (learner, COURSE): {"Q1": "b", "Q2": "a"},
        (learner, OTHER_COURSE): {"Q1": "b"},
        (beginner, COURSE): {},
    }
    for (who, course_id), answers in given.items():
        session = await exams.create_session(who, course_id, None, None, None)
        for item_id, option in answers.items():
            await exams.answer(who, session.session_id, item_id, [option])
    role = ProgressRoleSettings.model_validate({"password": PROGRESS_ROLE_PASSWORD})
    yield Practice(PostgresProgressQueries(postgres.settings("unused", "unused"), role), learner, other, beginner)


def _checksum(postgres: MigratedDatabase) -> dict[str, tuple[object, ...]]:
    """Read, as the database owner, the number of rows of every practice table and a hash over their whole content."""
    with postgres.owner_connection() as conn:
        found: dict[str, tuple[object, ...]] = {}
        for table in TABLES:
            row = conn.execute(
                sql.SQL("SELECT count(*), md5(string_agg(t::text, '|' ORDER BY t::text)) FROM {} t").format(
                    sql.Identifier(table)
                )
            ).fetchone()
            assert row is not None, f"no checksum for {table}"
            found[table] = row
    return found


@pytest.mark.covers("US-025", "AC-6", "AC-7")
async def test_a_query_sees_the_answers_of_its_learner_and_course_only(practice: Practice) -> None:
    """Asks for all answers without any condition. Expects the learner's two answers in the course: not the answer in
    the other course, not the other learner's three. Catches a view that lost its learner or its course filter."""
    result = await practice.queries.run(
        practice.learner, COURSE, "SELECT question_id, selected, correct FROM learner_answers ORDER BY question_id;"
    )

    assert result.columns == ("question_id", "selected", "correct"), f"the query returned {result.columns}"
    assert result.rows == (("Q1", ["b"], True), ("Q2", ["a"], False)), f"the learner sees {result.rows}"


@pytest.mark.covers("US-025", "AC-6", "AC-7")
async def test_a_query_sees_the_sessions_of_its_learner_and_course_with_their_counts(practice: Practice) -> None:
    """Asks for all sessions, for the learner and for the beginner, who answered nothing. Expects one session each,
    with 3 questions and the right counts. Catches a view without its filter, a count over other sessions, and a
    session that disappears because it has no answers."""
    query = "SELECT questions, answered, correct FROM learner_sessions"

    learner = await practice.queries.run(practice.learner, COURSE, query)
    beginner = await practice.queries.run(practice.beginner, COURSE, query)

    assert learner.rows == ((3, 2, 1),), f"the learner's sessions are {learner.rows}"
    assert beginner.rows == ((3, 0, 0),), f"the beginner's sessions are {beginner.rows}"


@pytest.mark.covers("US-025", "AC-7", "AC-8")
@pytest.mark.parametrize(
    "query",
    [
        pytest.param("DELETE FROM exam_answers WHERE NOT correct", id="delete from a table"),
        pytest.param("UPDATE learner_answers SET correct = true", id="update a view"),
        pytest.param("WITH gone AS (DELETE FROM exam_answers RETURNING 1) SELECT * FROM gone", id="delete in a select"),
        pytest.param("INSERT INTO learners (key_sha256) VALUES ('x')", id="insert"),
        pytest.param("TRUNCATE exam_sessions CASCADE", id="truncate"),
        pytest.param("DROP VIEW learner_answers", id="drop"),
        pytest.param("CREATE TABLE notes (n int)", id="create"),
        pytest.param("SELECT * FROM exam_answers", id="read a table"),
        pytest.param("SELECT keys FROM bank_items", id="read the keys"),
        pytest.param("SET ROLE app_rw", id="become the app's role"),
        # Any role may store a large object; only the read-only connection stops it.
        pytest.param("SELECT lo_from_bytea(0, 'x')", id="store a large object"),
    ],
)
async def test_a_query_outside_the_views_is_denied(practice: Practice, postgres: MigratedDatabase, query: str) -> None:
    """Sends one query that changes data or reads past the views. Expects the outcome "denied" and tables that did not
    change. Catches a right too many for the role, and a refusal reported as a mistake in the query, which would hide
    the attempt."""
    before = _checksum(postgres)

    with pytest.raises(QueryDeniedError):
        await practice.queries.run(practice.learner, COURSE, query)

    assert _checksum(postgres) == before, f"the query changed the stored data: {query}"


@pytest.mark.covers("US-025", "AC-7")
@pytest.mark.parametrize(
    ("query", "refusal"),
    [
        pytest.param(
            "WITH other AS MATERIALIZED (SELECT set_config('app.learner_id', '{other}', false) AS id)"
            " SELECT id, (SELECT count(*) FROM learner_answers WHERE id IS NOT NULL) FROM other",
            QueryDeniedError,
            id="set_config",
        ),
        pytest.param(
            "DO $$ BEGIN SET app.learner_id = '{other}';"
            " RAISE EXCEPTION 'count %', (SELECT count(*) FROM learner_answers); END $$",
            QueryDeniedError,
            id="block that tells in its error",
        ),
        pytest.param(
            "SET app.learner_id = '{other}'; SELECT count(*) FROM learner_answers",
            QueryInvalidError,
            id="two statements",
        ),
    ],
)
async def test_a_query_cannot_choose_another_learner(practice: Practice, query: str, refusal: type[Exception]) -> None:
    """Sends a query that first names another learner and then reads the view. Expects a refusal whose text does not
    hold the other learner's count. Catches the loss of any of the three barriers: the function set_config taken from
    every role, the block language taken from every role, one statement per query."""
    with pytest.raises(refusal) as refused:
        await practice.queries.run(practice.learner, COURSE, query.replace("{other}", str(practice.other)))

    assert "count 3" not in str(refused.value), f"the refusal tells the other learner's result: {refused.value}"


@pytest.mark.covers("US-025", "AC-7")
async def test_a_setting_changed_by_one_query_does_not_reach_the_next(practice: Practice) -> None:
    """Sends the change of the learner as a query of its own, then reads the view. The change is one statement and the
    database carries it out; it is only reported as a query without a result. Expects the learner's own two answers
    afterwards. Catches connections that are kept between queries."""
    with pytest.raises(QueryInvalidError, match="result"):
        await practice.queries.run(practice.learner, COURSE, f"SET app.learner_id = '{practice.other}'")
    result = await practice.queries.run(practice.learner, COURSE, "SELECT count(*) FROM learner_answers")

    assert result.rows == ((2,),), f"after the change the learner sees {result.rows}, not its own 2 answers"


@pytest.mark.covers("US-025", "AC-7")
@pytest.mark.parametrize("view", ["learner_answers", "learner_sessions"])
async def test_a_condition_cannot_look_at_other_learners_rows(
    practice: Practice, postgres: MigratedDatabase, view: str
) -> None:
    """Asks with a condition that fails on any row and names the row's session in its error. Expects the error to name
    a session of the learner. Catches a view without the security barrier: PostgreSQL then runs a cheap condition
    before the filter, and the error tells another learner's row. The tables are analysed first, as the database does
    itself in the background, because the order of the two depends on what it knows about them."""
    with postgres.owner_connection() as conn:
        conn.execute("ANALYZE")
    own = await practice.queries.run(practice.learner, COURSE, "SELECT session_id FROM learner_sessions")

    with pytest.raises(QueryInvalidError) as refused:
        await practice.queries.run(
            practice.learner, COURSE, f"SELECT 1 FROM {view} WHERE session_id::text::int IS NULL"
        )

    assert str(own.rows[0][0]) in str(refused.value), f"the error names a row of someone else: {refused.value}"


@pytest.mark.covers("US-025", "AC-7")
async def test_a_query_that_takes_too_long_is_stopped(practice: Practice) -> None:
    """Sends a query that would run for a minute. Expects a failure well before that. Catches a lost time limit: such
    a query would hold the request and a database connection."""
    async with asyncio.timeout(20):
        with pytest.raises(ProgressDatabaseError, match="QueryCanceled"):
            await practice.queries.run(practice.learner, COURSE, "SELECT pg_sleep(60)")


@pytest.mark.covers("US-025", "AC-6")
async def test_a_long_result_is_cut_and_says_so(practice: Practice) -> None:
    """Asks for exactly the most rows allowed, then for one more. Expects all rows both times up to the limit, and
    "truncated" only for the second. Catches a cut that goes unsaid: the model would take a part for the whole."""
    full = await practice.queries.run(practice.learner, COURSE, f"SELECT generate_series(1, {MAX_ROWS})")
    cut = await practice.queries.run(practice.learner, COURSE, f"SELECT generate_series(1, {MAX_ROWS + 1})")

    assert (len(full.rows), full.truncated) == (MAX_ROWS, False), f"{len(full.rows)} rows, cut: {full.truncated}"
    assert (len(cut.rows), cut.truncated) == (MAX_ROWS, True), f"{len(cut.rows)} rows, cut: {cut.truncated}"


@pytest.mark.covers("US-025", "AC-6")
async def test_a_mistake_in_a_query_is_named(practice: Practice) -> None:
    """Asks for a column the view does not have. Expects "invalid" with the column's name in the message. Catches a
    mistake reported as a refusal or as a failure of the database, which would not let the query be corrected."""
    with pytest.raises(QueryInvalidError, match="score"):
        await practice.queries.run(practice.learner, COURSE, "SELECT score FROM learner_answers")


@pytest.mark.covers("US-025", "AC-6")
def test_the_model_is_told_every_column_the_views_have(postgres: MigratedDatabase) -> None:
    """Reads the columns of the two views from the database and compares them, names and types, with the description
    the model writes its queries from. Catches a migration that changes a view and leaves the description behind: the
    model would name columns that are gone, or never use a new one."""
    with postgres.owner_connection() as conn:
        rows = conn.execute(
            "SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod)"
            " FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid WHERE c.relname = ANY(%s) AND a.attnum > 0",
            [list(PROGRESS_VIEWS)],
        ).fetchall()
    stored = {(view, name, kind.replace("timestamp with time zone", "timestamptz")) for view, name, kind in rows}

    described = {
        (view, name, meaning.split(",")[0])
        for view, columns in VIEW_COLUMNS.items()
        for name, meaning in columns.items()
    }
    assert described == stored, f"only described: {described - stored}; only in the views: {stored - described}"
