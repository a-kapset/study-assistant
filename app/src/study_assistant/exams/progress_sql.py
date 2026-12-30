"""Runs SQL written by a language model over the practice results of one learner in one course.

The text of the query is not trusted and not inspected: the database decides what it may do. The query runs under a
role that may only read two views, and the views show only the rows of the learner and the course the connection was
opened for. The query cannot change that choice, so nothing it says reaches another learner's results.

Every query gets a new connection, closed right after it: a lock or a setting it takes ends with it.
"""

from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Protocol, cast
from uuid import UUID

import psycopg
from psycopg import errors
from psycopg.conninfo import make_conninfo

from study_assistant.settings import DbSettings, RoleSettings

# The views a query may read; the migration run grants the role these and nothing else.
PROGRESS_VIEWS = ("learner_answers", "learner_sessions")

# How the database refuses a query that goes past the views. The last one is its answer to a change of a view that joins
# tables: the view cannot be changed by anyone, and that is said before the rights are looked at.
_DENIALS = (errors.InsufficientPrivilege, errors.ReadOnlySqlTransaction, errors.ObjectNotInPrerequisiteState)

# The most rows one query returns; more would only fill the model's context.
MAX_ROWS = 50
# A query over one learner's rows takes milliseconds; the limit stops one that was written to keep the server busy.
_TIMEOUT_MS = 2000


class QueryDeniedError(Exception):
    """The query asked for something its role may not do, such as changing data or reading another table."""


class QueryInvalidError(Exception):
    """The query cannot run as it is written: wrong syntax, an unknown column, several statements, no result."""


class ProgressDatabaseError(Exception):
    """The query was not answered for a reason outside its text, or it took too long."""


@dataclass(frozen=True)
class QueryRows:
    """What a query returned: at most ``MAX_ROWS`` rows and the names of their columns; no names without rows."""

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    # True when the query had more rows than are returned here.
    truncated: bool


class ProgressQueries(Protocol):
    """Where the queries about a learner's practice results run."""

    async def run(self, learner_id: UUID, course_id: str, query: str) -> QueryRows:
        """Run ``query`` over the learner's results in the course and return its rows.

        Raises ``QueryDeniedError``, ``QueryInvalidError`` or ``ProgressDatabaseError``; nothing is returned then.
        """
        ...


class PostgresProgressQueries:
    """The queries of the running app, on the app's database under the role that reads the progress views."""

    def __init__(self, db: DbSettings, role: RoleSettings) -> None:
        """Keep where the database is and which role to connect as; nothing connects until ``run``."""
        self._db = db
        self._role = role

    async def run(self, learner_id: UUID, course_id: str, query: str) -> QueryRows:
        """Open a connection for this learner and course, run the one query on it and close it.

        The connection is read-only by default and has a time limit. The query is sent on its own, in the form of
        the protocol that takes one statement only, so nothing can follow it on the same connection.
        """
        try:
            async with await psycopg.AsyncConnection.connect(
                self._conninfo(learner_id, course_id), autocommit=True
            ) as conn:
                return await _fetch(conn, query)
        except _DENIALS as exc:
            raise QueryDeniedError(_reason(exc)) from exc
        except psycopg.OperationalError as exc:
            # A cancelled query is one of these too: it ran into the time limit.
            raise ProgressDatabaseError(type(exc).__name__) from exc
        except (psycopg.Error, UnicodeError) as exc:
            # UnicodeError: the text cannot be sent as UTF-8, e.g. half of a surrogate pair.
            raise QueryInvalidError(_reason(exc)) from exc

    def _conninfo(self, learner_id: UUID, course_id: str) -> str:
        """Build the connection string; the learner, the course and the limits are settings of the connection.

        A course id has no spaces or backslashes (the manifest's rule), so it needs no escaping here.
        """
        options = {
            "app.learner_id": str(learner_id),
            "app.course_id": course_id,
            "default_transaction_read_only": "on",
            "statement_timeout": str(_TIMEOUT_MS),
        }
        return make_conninfo(
            host=self._db.host,
            port=self._db.port,
            dbname=self._db.name,
            user=self._role.name,
            password=self._role.password.get_secret_value(),
            connect_timeout=self._db.connect_timeout_s,
            options=" ".join(f"-c {name}={value}" for name, value in options.items()),
        )


async def _fetch(conn: psycopg.AsyncConnection, query: str) -> QueryRows:
    """Read the rows of the query one by one and stop after ``MAX_ROWS``, so a huge result is never held in memory."""
    rows: list[tuple[object, ...]] = []
    truncated = False
    # The query is the model's own text, so it cannot be a literal of this code, which is what the type asks for.
    async with conn.cursor() as cursor:
        # An async generator, though typed as an iterator: closing it cancels a query that still has rows.
        stream = cast(AsyncGenerator[tuple[object, ...]], cursor.stream(query.encode()))
        async with aclosing(stream):
            async for row in stream:
                if len(rows) == MAX_ROWS:
                    truncated = True
                    break
                rows.append(row)
        columns: Sequence[psycopg.Column] = cursor.description or ()
        names = tuple(column.name for column in columns)
    return QueryRows(columns=names, rows=tuple(rows), truncated=truncated)


def _reason(error: Exception) -> str:
    """Return the first line of the database's message: what was wrong, without the position in the query."""
    lines = str(error).splitlines()
    return lines[0] if lines else type(error).__name__
