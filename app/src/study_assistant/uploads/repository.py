"""Learners' uploads in PostgreSQL.

An upload is a row of the documents table with an owner; its chunks and vectors hang on that row and are deleted
with it. Every read and delete names the learner in its condition, so an id of another learner's upload finds
nothing, exactly like an id that does not exist.
"""

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from psycopg import sql
from psycopg.errors import ForeignKeyViolation, UniqueViolation

from study_assistant.db import Database
from study_assistant.embed.base import EmbeddingSpace
from study_assistant.uploads.service import (
    UPLOAD_RULES,
    CourseNotIngestedError,
    PreparedUpload,
    Upload,
    source_file,
    upload_status,
)

# What the documents table records for every upload where a course source has its role and authority.
_ROLE = "upload"
_AUTHORITY = "learner"

_INSERT_DOCUMENT = """
INSERT INTO documents (course_id, source_file, sha256, chunker_version, rules_sha256, role, authority,
                       parser, parser_version, engine_version, page_count,
                       learner_id, upload_id, file_name, pages_without_text, ocr_pages, ocr_engine)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

_INSERT_CHUNK = """
INSERT INTO chunks (chunk_id, course_id, source_file, position, section_id, objective_ids, page_start, page_end,
                    language, text)
VALUES (%s, %s, %s, %s, NULL, '{}', %s, %s, %s, %s)
"""

# A list of floats arrives as a float array, which the cast turns into a vector of the table's length.
_INSERT_VECTOR = "INSERT INTO {table} (chunk_id, course_id, embedding) VALUES (%s, %s, %s::vector)"

# One upload with the number of its chunks. Each statement below adds its own condition, always with the learner.
_SELECT = """
SELECT d.upload_id, d.course_id, d.file_name, d.page_count, d.pages_without_text, d.ocr_pages, d.ocr_engine,
       (SELECT count(*) FROM chunks c WHERE c.course_id = d.course_id AND c.source_file = d.source_file)
FROM documents d
"""

_FIND_SAME = _SELECT + "WHERE d.course_id = %s AND d.learner_id = %s AND d.sha256 = %s"
_LIST = _SELECT + "WHERE d.learner_id = %s ORDER BY d.ingested_at, d.upload_id"
_GET = _SELECT + "WHERE d.learner_id = %s AND d.upload_id = %s"
_DELETE = "DELETE FROM documents WHERE learner_id = %s AND upload_id = %s RETURNING course_id"

# A conversation keeps the passages an agent was shown, and a deleted file must not be told on from there. Which
# conversations showed this file is not recorded, so all of the learner's in the course go.
_DELETE_CONVERSATIONS = "DELETE FROM conversations WHERE learner_id = %s AND course_id = %s"


class PostgresUploadStore:
    """The upload store of the running app, on the app's connection pool."""

    def __init__(self, database: Database) -> None:
        """Keep the database; connections are taken from it per call."""
        self._database = database

    async def find_same(self, course_id: str, learner_id: UUID, sha256: str) -> Upload | None:
        """Return the learner's upload of exactly these bytes in the course, or ``None``."""
        async with self._database.connection() as conn:
            cursor = await conn.execute(_FIND_SAME, (course_id, learner_id, sha256))
            row = await cursor.fetchone()
        return None if row is None else _upload(row)

    async def add(
        self,
        course_id: str,
        learner_id: UUID,
        file_name: str,
        prepared: PreparedUpload,
        vectors: Sequence[list[float]],
        space: EmbeddingSpace,
    ) -> Upload | None:
        """Store the document, its chunks and their vectors in one transaction and return the upload.

        When the learner already has these bytes in the course, the database refuses the document; nothing is
        stored and ``None`` is returned. One vector more or less than there are chunks is an error, never a vector
        stored for another chunk. A course that was never ingested raises ``CourseNotIngestedError``.
        """
        file = source_file(prepared.upload_id)
        pages_without_text = list(prepared.pages_without_text)
        ocr_pages = list(prepared.ocr_pages)
        chunk_rows = [
            (chunk.id, course_id, file, position, chunk.page_start, chunk.page_end, chunk.language, chunk.text)
            for position, chunk in enumerate(prepared.chunks)
        ]
        vector_rows = [(chunk.id, course_id, vector) for chunk, vector in zip(prepared.chunks, vectors, strict=True)]
        insert_vector = sql.SQL(_INSERT_VECTOR).format(table=sql.Identifier(space.vector_table))
        try:
            async with self._database.connection() as conn, conn.transaction():
                await conn.execute(
                    _INSERT_DOCUMENT,
                    (
                        course_id,
                        file,
                        prepared.sha256,
                        prepared.chunker_version,
                        UPLOAD_RULES,
                        _ROLE,
                        _AUTHORITY,
                        prepared.parser.name,
                        prepared.parser.version,
                        prepared.parser.engine_version,
                        prepared.page_count,
                        learner_id,
                        prepared.upload_id,
                        file_name,
                        pages_without_text,
                        ocr_pages,
                        prepared.ocr_engine,
                    ),
                )
                async with conn.cursor() as cursor:
                    await cursor.executemany(_INSERT_CHUNK, chunk_rows)
                    await cursor.executemany(insert_vector, vector_rows)
        except UniqueViolation as exc:
            # Only the "same bytes twice" rule is an expected refusal; any other broken key is a fault to see.
            if exc.diag.constraint_name != "documents_upload_once":
                raise
            return None
        except ForeignKeyViolation as exc:
            # A document points at its course's row, which the first ingestion of the course creates.
            if exc.diag.constraint_name != "documents_course_id_fkey":
                raise
            raise CourseNotIngestedError(course_id) from exc
        return Upload(
            upload_id=prepared.upload_id,
            course_id=course_id,
            file_name=file_name,
            status=upload_status(pages_without_text),
            page_count=prepared.page_count,
            pages_without_text=pages_without_text,
            ocr_pages=ocr_pages,
            ocr_engine=prepared.ocr_engine,
            chunks=len(prepared.chunks),
        )

    async def list(self, learner_id: UUID) -> list[Upload]:
        """Return the learner's uploads in every course, oldest first."""
        async with self._database.connection() as conn:
            cursor = await conn.execute(_LIST, (learner_id,))
            rows = await cursor.fetchall()
        return [_upload(row) for row in rows]

    async def get(self, learner_id: UUID, upload_id: UUID) -> Upload | None:
        """Return the learner's upload with this id, or ``None`` when the learner has none."""
        async with self._database.connection() as conn:
            cursor = await conn.execute(_GET, (learner_id, upload_id))
            row = await cursor.fetchone()
        return None if row is None else _upload(row)

    async def remove(self, learner_id: UUID, upload_id: UUID) -> bool:
        """Delete the learner's upload with its chunks and vectors, and the learner's conversations in its course, in
        one transaction. Return whether the learner had it."""
        async with self._database.connection() as conn, conn.transaction():
            cursor = await conn.execute(_DELETE, (learner_id, upload_id))
            row = await cursor.fetchone()
            if row is None:
                return False
            await conn.execute(_DELETE_CONVERSATIONS, (learner_id, row[0]))
            return True


def _upload(row: tuple[Any, ...]) -> Upload:
    """Turn a row of upload id, course, file name, page count, pages without text, pages read by OCR, OCR tool and
    chunk count into an upload."""
    upload_id, course_id, file_name, page_count, pages_without_text, ocr_pages, ocr_engine, chunks = row
    return Upload(
        upload_id=upload_id,
        course_id=course_id,
        file_name=file_name,
        status=upload_status(pages_without_text),
        page_count=page_count,
        pages_without_text=list(pages_without_text),
        ocr_pages=list(ocr_pages),
        ocr_engine=ocr_engine,
        chunks=chunks,
    )
