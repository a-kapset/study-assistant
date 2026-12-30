"""Direct reads of the app's stored course corpus, as a second source of truth next to what its API reports.

An API that reports counts can be wrong in ways its own responses never show: counts taken from what it meant
to write, rows left over from an older edition, rows written under another course. Reading the tables
themselves catches those. Every read goes through the stack's read-only role.
"""

import hashlib
from typing import Self

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr

from evalharness.settings import HarnessSettings, StackSettings

# Everything practice reads or writes: who the learners are, the questions with their keys, sessions and answers.
PRACTICE_TABLES = ("learners", "bank_items", "exam_sessions", "exam_session_items", "exam_answers")

# Sections are counted only when they have a heading, as the app counts them.
_COUNTS = """
SELECT
    (SELECT count(*) FROM documents WHERE course_id = %(course)s),
    (SELECT count(*) FROM sections WHERE course_id = %(course)s AND section_id IS NOT NULL),
    (SELECT count(*) FROM learning_objectives WHERE course_id = %(course)s),
    (SELECT count(*) FROM chunks WHERE course_id = %(course)s)
"""


def conninfo(settings: HarnessSettings, stack: StackSettings, user: str, password: SecretStr) -> str:
    """Build a connection string to the stack's published database port for ``user``."""
    return make_conninfo(
        host=settings.db_host,
        port=stack.db_published_port,
        dbname=stack.db_name,
        user=user,
        password=password.get_secret_value(),
        connect_timeout=5,
    )


class CorpusReader:
    """Read-only access to the corpus tables; use it as a context manager so the connection is closed."""

    def __init__(self, settings: HarnessSettings, stack: StackSettings) -> None:
        """Connect as the read-only role; autocommit, so each read sees everything committed before it."""
        self._conn = psycopg.connect(
            conninfo(settings, stack, stack.db_reader_user, stack.db_reader_password), autocommit=True
        )

    def __enter__(self) -> Self:
        """Return the open reader."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the connection."""
        self._conn.close()

    def counts(self, course_id: str) -> dict[str, int]:
        """Count a course's documents, headed sections, learning objectives and chunks in the tables."""
        row = self._conn.execute(_COUNTS, {"course": course_id}).fetchone()
        if row is None:
            raise RuntimeError("a query of four counts returned no row")
        return dict(zip(("documents", "sections", "learning_objectives", "chunks"), row, strict=True))

    def chunk_ids(self, course_id: str) -> list[str]:
        """List a course's chunk ids in reading order: by source file, then position."""
        rows = self._conn.execute(
            "SELECT chunk_id FROM chunks WHERE course_id = %s ORDER BY source_file, position", (course_id,)
        ).fetchall()
        return [row[0] for row in rows]

    def chunk_texts(self, course_id: str) -> list[str]:
        """Return the text of every stored chunk of a course, in reading order."""
        rows = self._conn.execute(
            "SELECT text FROM chunks WHERE course_id = %s ORDER BY source_file, position", (course_id,)
        ).fetchall()
        return [row[0] for row in rows]

    def section_passages(self, course_id: str) -> list[tuple[str | None, str]]:
        """Return the section and the text of every stored chunk of a course, in reading order."""
        rows = self._conn.execute(
            "SELECT section_id, text FROM chunks WHERE course_id = %s ORDER BY source_file, position", (course_id,)
        ).fetchall()
        return [(section, text) for section, text in rows]

    def chunk_sections(self, course_id: str) -> dict[str, str | None]:
        """Map the id of every stored chunk of a course to its section; None for text before any heading."""
        rows = self._conn.execute(
            "SELECT chunk_id, section_id FROM chunks WHERE course_id = %s", (course_id,)
        ).fetchall()
        return {chunk_id: section for chunk_id, section in rows}

    def term_ids(self, course_id: str) -> set[str]:
        """Return the ids of a course's glossary terms, in the form a lookup's trace names them."""
        rows = self._conn.execute("SELECT term_id FROM glossary_terms WHERE course_id = %s", (course_id,)).fetchall()
        return {row[0] for row in rows}

    def section_ids(self, course_id: str) -> set[str]:
        """Return the ids of a course's headed sections, in the form search hits name them (e.g. "4.2")."""
        rows = self._conn.execute(
            "SELECT DISTINCT section_id FROM sections WHERE course_id = %s AND section_id IS NOT NULL", (course_id,)
        ).fetchall()
        return {row[0] for row in rows}

    def snapshot(self, course_id: str) -> str:
        """Name the course's current corpus: the SHA-256 of its chunk ids, sorted.

        The app makes a chunk id from the source file's hash, the section, the position and the text, so the name
        changes when the text or the section of any chunk changes, and stays the same when an unchanged course is
        ingested again.
        """
        ids = sorted(self.chunk_ids(course_id))
        return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()

    def bank_questions(self, course_id: str) -> dict[str, tuple[tuple[tuple[str, str], ...], tuple[str, ...]]]:
        """Return, for every question of a course's bank that sessions may ask, its options as (id, text) in their
        stored order and its key, by question id."""
        rows = self._conn.execute(
            "SELECT item_id, options, keys FROM bank_items WHERE course_id = %s AND NOT retired", (course_id,)
        ).fetchall()
        return {
            item_id: (tuple((option["id"], option["text"]) for option in options), tuple(keys))
            for item_id, options, keys in rows
        }

    def practice_rows(self) -> dict[str, frozenset[str]]:
        """Return every stored row of the practice tables of all learners and courses, per table, as JSON texts.

        Two such states show every row added, removed or edited between them, whoever it belongs to.
        """
        rows = {
            table: self._conn.execute(
                sql.SQL("SELECT to_jsonb(t)::text FROM {} AS t").format(sql.Identifier(table))
            ).fetchall()
            for table in PRACTICE_TABLES
        }
        return {table: frozenset(row[0] for row in found) for table, found in rows.items()}

    def uploads_named(self, prefix: str) -> list[tuple[str, str, str]]:
        """List the learners' uploads whose file name starts with ``prefix``: course, upload id and learner id."""
        rows = self._conn.execute(
            "SELECT course_id, upload_id::text, learner_id::text FROM documents"
            " WHERE learner_id IS NOT NULL AND starts_with(file_name, %s) ORDER BY course_id, upload_id",
            (prefix,),
        ).fetchall()
        return [(course_id, upload_id, learner_id) for course_id, upload_id, learner_id in rows]

    def upload_rows(self, upload_id: str) -> dict[str, int]:
        """Count what is stored for one upload: its document row, its chunks and its vectors in every space."""
        file = f"uploads/{upload_id}"
        counts = {
            "documents": self._count("SELECT count(*) FROM documents WHERE upload_id = %s::uuid", upload_id),
            "chunks": self._count("SELECT count(*) FROM chunks WHERE source_file = %s", file),
            "vectors": 0,
        }
        for (space_id,) in self._conn.execute("SELECT space_id FROM embedding_spaces").fetchall():
            statement = sql.SQL(
                "SELECT count(*) FROM {table} v JOIN chunks c ON c.chunk_id = v.chunk_id WHERE c.source_file = %s"
            ).format(table=sql.Identifier(f"vectors_{space_id}"))
            counts["vectors"] += self._count(statement, file)
        return counts

    def upload_chunks(self, upload_id: str) -> list[tuple[str, str]]:
        """Return the id and the text of every chunk of one upload, in the order the app cut them."""
        rows = self._conn.execute(
            "SELECT chunk_id, text FROM chunks WHERE source_file = %s ORDER BY position", (f"uploads/{upload_id}",)
        ).fetchall()
        return [(chunk_id, text) for chunk_id, text in rows]

    def section_pages(self, course_id: str, source_file: str) -> dict[str, set[int]]:
        """Map every section of one source file of a course to the pages its stored chunks come from."""
        rows = self._conn.execute(
            "SELECT section_id, page_start, page_end FROM chunks"
            " WHERE course_id = %s AND source_file = %s AND section_id IS NOT NULL",
            (course_id, source_file),
        ).fetchall()
        pages: dict[str, set[int]] = {}
        for section_id, first, last in rows:
            pages.setdefault(section_id, set()).update(range(first, last + 1))
        return pages

    def _count(self, statement: str | sql.Composed, value: str) -> int:
        """Run a count statement with one parameter and return its number."""
        row = self._conn.execute(statement, (value,)).fetchone()
        if row is None:
            raise RuntimeError("a count query returned no row")
        count: int = row[0]
        return count

    def documents(self, course_id: str) -> dict[str, str]:
        """Map each stored document of a course to the SHA-256 of the file it was made from."""
        rows = self._conn.execute(
            "SELECT source_file, sha256 FROM documents WHERE course_id = %s", (course_id,)
        ).fetchall()
        return {file: sha256 for file, sha256 in rows}
