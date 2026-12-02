"""A learner's own files in a course: a PDF the learner uploads becomes passages that only this learner's searches
and questions can use.

An upload goes through the same steps as a course source (text of every page, cleaning, chunks, one vector per
chunk) but without the course's structure rules: a learner's file has no known headings, so its text is one
unnamed section. Everything is prepared and embedded before anything is written, and the document, its chunks and
its vectors are written in one transaction, so a file that is refused or fails half-way leaves nothing behind.

A file is known to be a PDF by being read as one, never by its name or declared type. The name the client sent is
kept as a label and is never used to read or write anything.
"""

import asyncio
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol
from uuid import UUID, uuid4

from opentelemetry.trace import Tracer
from pydantic import BaseModel, ConfigDict

from study_assistant.courses.models import CourseManifest
from study_assistant.embed.base import Embedder, EmbeddingSpace
from study_assistant.ingest.chunker import Chunk, ChunkSize, chunk_source, chunker_version
from study_assistant.ingest.normalize import normalize_document
from study_assistant.ingest.parser import ParserVersion, SourceParseError, TooManyPagesError, parse_pdf_bytes
from study_assistant.ingest.structure import DocumentStructure, Section, SourceLine
from study_assistant.tracing import stage_span

# Name of the span that covers one upload, from reading the file to storing it.
UPLOAD_SPAN = "upload"
# The longest file name kept; a longer one is cut, since the name is only a label.
MAX_FILE_NAME_LENGTH = 255
# What the documents table records as the rules an upload's rows were made by: uploads have no course rules, so
# this names the revision of the upload preparation itself. Raise the number when the preparation changes.
UPLOAD_RULES = hashlib.sha256(b"upload/1").hexdigest()

# "ready": every page gave text. "partial": some pages gave none; the upload names them.
type UploadStatus = Literal["ready", "partial"]


class UploadRefusedError(Exception):
    """A file cannot be accepted as an upload; nothing of it was stored. ``code`` names the reason for programs."""

    code: str = "upload_refused"


class UploadTooLargeError(UploadRefusedError):
    """The file has more bytes than an upload may have."""

    code = "upload_too_large"

    def __init__(self, limit: int) -> None:
        """Keep the limit; the message states it."""
        super().__init__(f"the file is larger than the limit of {limit} bytes")
        self.limit = limit


class NotAPdfError(UploadRefusedError):
    """The file cannot be read as a PDF, whatever its name says."""

    code = "not_a_pdf"

    def __init__(self) -> None:
        """Say what is wrong; the PDF engine's own message is left out, it can quote bytes of the file."""
        super().__init__("the file cannot be read as a PDF")


class UploadTooManyPagesError(UploadRefusedError):
    """The file has more pages than an upload may have."""

    code = "too_many_pages"

    def __init__(self, pages: int, limit: int) -> None:
        """Keep both numbers; the message states them."""
        super().__init__(f"the file has {pages} pages, the limit is {limit}")
        self.pages = pages
        self.limit = limit


class NoTextFoundError(UploadRefusedError):
    """No page of the file gave any text, so there is nothing to search."""

    code = "no_text_found"

    def __init__(self, pages: int) -> None:
        """Keep the page count; the message states it."""
        super().__init__(f"none of the file's {pages} pages gave any text")
        self.pages = pages


class CourseNotIngestedError(Exception):
    """The course has never been ingested, so it has no row an upload could belong to; nothing was stored."""

    def __init__(self, course_id: str) -> None:
        """Keep the course id; the message names it."""
        super().__init__(f"Course '{course_id}' has not been ingested yet, so it cannot take uploads")
        self.course_id = course_id


class Upload(BaseModel):
    """One stored upload, as its owner sees it."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    upload_id: UUID
    course_id: str
    # The name the client sent, shown back so the learner recognises the file.
    file_name: str
    status: UploadStatus
    page_count: int
    # Numbers of the pages that gave no text, from 1, in page order; empty exactly when the status is "ready". The
    # app cannot tell an empty page from one whose text could not be read, so both are listed.
    pages_without_text: list[int]
    # How many passages the upload added to the learner's searches.
    chunks: int


@dataclass(frozen=True)
class PreparedUpload:
    """One file read, cleaned and chunked, ready to be embedded and stored."""

    upload_id: UUID
    sha256: str
    parser: ParserVersion
    chunker_version: str
    page_count: int
    pages_without_text: tuple[int, ...]
    chunks: tuple[Chunk, ...]


class UploadStore(Protocol):
    """Where uploads are stored. Every read and delete names the learner, so one learner never reaches another's."""

    async def find_same(self, course_id: str, learner_id: UUID, sha256: str) -> Upload | None:
        """Return the learner's upload of exactly these bytes in the course, or ``None``."""
        ...

    async def add(
        self,
        course_id: str,
        learner_id: UUID,
        file_name: str,
        prepared: PreparedUpload,
        vectors: Sequence[list[float]],
        space: EmbeddingSpace,
    ) -> Upload | None:
        """Store the document, its chunks and one vector per chunk in ``space`` in one transaction, and return the
        upload; return ``None`` and store nothing when the learner already has these bytes in the course. A course
        that was never ingested raises ``CourseNotIngestedError``."""
        ...

    async def list(self, learner_id: UUID) -> list[Upload]:
        """Return the learner's uploads in every course, oldest first."""
        ...

    async def get(self, learner_id: UUID, upload_id: UUID) -> Upload | None:
        """Return the learner's upload with this id, or ``None`` when the learner has none."""
        ...

    async def remove(self, learner_id: UUID, upload_id: UUID) -> bool:
        """Delete the learner's upload with its chunks and vectors; return whether the learner had it."""
        ...


class Uploads:
    """Accept, list, read and delete learners' uploads."""

    def __init__(
        self,
        store: UploadStore,
        embedder: Embedder,
        size: ChunkSize,
        tracer: Tracer,
        *,
        max_bytes: int,
        max_pages: int,
    ) -> None:
        """Keep the store, the embedder, the chunk size, the tracer and the limits of one file; nothing is read
        yet."""
        self._store = store
        self._embedder = embedder
        self._size = size
        self._tracer = tracer
        self._max_bytes = max_bytes
        self._max_pages = max_pages

    @property
    def max_bytes(self) -> int:
        """The most bytes one file may have, so the endpoint can stop reading a longer one."""
        return self._max_bytes

    async def add(self, course: CourseManifest, learner_id: UUID, file_name: str, data: bytes) -> tuple[Upload, bool]:
        """Store ``data`` as an upload of the learner in the course; return it and whether it is new.

        The same bytes uploaded again by the same learner into the same course return the stored upload and add
        nothing. A file that is too large, is not a PDF, has too many pages or gives no text raises an
        ``UploadRefusedError`` and nothing is stored; an embedding server that fails raises its own errors and
        nothing is stored either. The whole upload is one span of the request's trace; it holds counts and the
        upload's id, never the file's name or text.
        """
        with stage_span(self._tracer, UPLOAD_SPAN) as span:
            span.set_attribute("upload.bytes", len(data))
            if len(data) > self._max_bytes:
                raise UploadTooLargeError(self._max_bytes)
            # Reading a PDF is CPU work; a worker thread keeps the server answering other requests meanwhile.
            prepared = await asyncio.to_thread(
                prepare_upload, data, course.id, course.language, learner_id, self._size, self._max_pages
            )
            span.set_attribute("upload.pages", prepared.page_count)
            span.set_attribute("upload.pages_without_text", len(prepared.pages_without_text))
            span.set_attribute("upload.chunks", len(prepared.chunks))
            existing = await self._store.find_same(course.id, learner_id, prepared.sha256)
            if existing is None:
                vectors = await self._embedder.aembed_documents([chunk.text for chunk in prepared.chunks])
                label = file_name[:MAX_FILE_NAME_LENGTH]
                stored = await self._store.add(course.id, learner_id, label, prepared, vectors, self._embedder.space)
                if stored is not None:
                    span.set_attribute("upload.id", str(stored.upload_id))
                    span.set_attribute("upload.created", True)
                    return stored, True
                # The same bytes arrived twice at once and the other request stored them first.
                existing = await self._store.find_same(course.id, learner_id, prepared.sha256)
                if existing is None:
                    raise RuntimeError("an upload was reported as already stored but cannot be found")
            span.set_attribute("upload.id", str(existing.upload_id))
            span.set_attribute("upload.created", False)
            return existing, False

    async def list(self, learner_id: UUID) -> list[Upload]:
        """Return the learner's uploads, oldest first."""
        return await self._store.list(learner_id)

    async def get(self, learner_id: UUID, upload_id: UUID) -> Upload | None:
        """Return the learner's upload with this id; ``None`` also when the id is another learner's upload."""
        return await self._store.get(learner_id, upload_id)

    async def remove(self, learner_id: UUID, upload_id: UUID) -> bool:
        """Delete the learner's upload; False also when the id is another learner's upload, which stays."""
        return await self._store.remove(learner_id, upload_id)


def upload_status(pages_without_text: Sequence[int]) -> UploadStatus:
    """Name the status of an upload: "partial" as soon as one page gave no text."""
    return "partial" if pages_without_text else "ready"


def source_file(upload_id: UUID) -> str:
    """The name an upload has where course sources have their file path; made from the upload's id only."""
    return f"uploads/{upload_id}"


def prepare_upload(
    data: bytes, course_id: str, language: str, learner_id: UUID, size: ChunkSize, max_pages: int
) -> PreparedUpload:
    """Read ``data`` as a PDF, clean its pages and cut the text into chunks; raise an ``UploadRefusedError`` for a
    file that is not a PDF, has more than ``max_pages`` pages or gives no text.

    The chunk ids are derived from the learner and the file together, so the same file uploaded by two learners,
    or equal to a course source, gives different ids and each owner keeps their own rows.
    """
    upload_id = uuid4()
    name = Path(source_file(upload_id))
    try:
        parsed = parse_pdf_bytes(data, name, max_pages)
    except TooManyPagesError as exc:
        raise UploadTooManyPagesError(exc.pages, exc.limit) from exc
    except SourceParseError as exc:
        raise NotAPdfError from exc
    cleaned = normalize_document(parsed, noise_lines=())
    without_text = tuple(page.number for page in cleaned.pages if page.status != "ok")
    lines = tuple(
        SourceLine(page=page.number, text=text)
        for page in cleaned.pages
        if page.status == "ok"
        for text in page.text.split("\n")
    )
    if not lines:
        raise NoTextFoundError(len(parsed.pages))
    owner_key = hashlib.sha256(f"{learner_id}\x1f{parsed.sha256}".encode()).hexdigest()
    structure = DocumentStructure(
        path=name,
        sha256=owner_key,
        sections=(Section(id=None, title="", parent_id=None, lines=lines),),
        objectives=(),
    )
    chunks = chunk_source(structure, course_id=course_id, language=language, authority="learner", size=size)
    return PreparedUpload(
        upload_id=upload_id,
        sha256=parsed.sha256,
        parser=parsed.parser,
        chunker_version=chunker_version(size),
        page_count=len(parsed.pages),
        pages_without_text=without_text,
        chunks=chunks,
    )
