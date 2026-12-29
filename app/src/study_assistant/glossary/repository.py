"""Course glossaries in PostgreSQL. Every statement names the course, so a term is only ever found in its own."""

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from study_assistant.db import Database
from study_assistant.glossary.terms import GlossaryTerm, name_key

_DELETE_TERMS = "DELETE FROM glossary_terms WHERE course_id = %s"

_INSERT_TERM = """
INSERT INTO glossary_terms (course_id, term_id, term, names, definition, source_file) VALUES (%s, %s, %s, %s, %s, %s)
"""

# The files are refused when two terms share a name, so at most one row matches.
_FIND_TERM = """
SELECT term_id, term, definition, source_file FROM glossary_terms WHERE course_id = %s AND %s = ANY(names)
"""


class FoundTerm(BaseModel):
    """A term of a course's glossary with its definition and the file it comes from."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    term_id: str
    term: str
    definition: str
    source_file: str


class GlossaryStore(Protocol):
    """Where the terms of the courses are stored."""

    async def replace_terms(self, course_id: str, terms: Sequence[GlossaryTerm]) -> int:
        """Make ``terms`` the whole glossary of the course and return how many there are."""
        ...

    async def find(self, course_id: str, name: str) -> FoundTerm | None:
        """Return the course's term with this name or synonym; ``None`` when the course defines no such term."""
        ...


class PostgresGlossaryStore:
    """The glossary store of the running app, on the app's connection pool."""

    def __init__(self, database: Database) -> None:
        """Keep the database; connections are taken from it per call."""
        self._database = database

    async def replace_terms(self, course_id: str, terms: Sequence[GlossaryTerm]) -> int:
        """Delete the course's terms and store the given ones in one transaction, so a lookup never sees half of a
        glossary."""
        async with self._database.connection() as conn, conn.transaction():
            await conn.execute(_DELETE_TERMS, (course_id,))
            async with conn.cursor() as cursor:
                await cursor.executemany(
                    _INSERT_TERM,
                    [(course_id, t.names[0], t.term, list(t.names), t.definition, t.source_file) for t in terms],
                )
        return len(terms)

    async def find(self, course_id: str, name: str) -> FoundTerm | None:
        """Look the name up in the form names are compared in; only a whole name matches, never a part of one."""
        async with self._database.connection() as conn:
            cursor = await conn.execute(_FIND_TERM, (course_id, name_key(name)))
            row = await cursor.fetchone()
        if row is None:
            return None
        term_id, term, definition, source_file = row
        return FoundTerm(term_id=term_id, term=term, definition=definition, source_file=source_file)
