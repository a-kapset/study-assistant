"""Learners' uploads against a real PostgreSQL with pgvector: who a search returns an upload's passages to, what
ingesting the course again does to them, and what deleting an upload or its learner removes.

These rules live in SQL conditions and foreign keys, so a fake store could not show them. Every state is reached
the way the app reaches it: the course by a real ingestion, learners through the learner store, uploads through
the upload service with a PDF made for the test, a new embedding space through the migration run.
"""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

import pytest
from opentelemetry.trace import NoOpTracerProvider
from psycopg import sql

from study_assistant.conversations.repository import PostgresConversationStore
from study_assistant.courses.models import CourseManifest
from study_assistant.courses.registry import load_course
from study_assistant.db import PostgresDatabase
from study_assistant.ingest.chunker import ChunkSize
from study_assistant.ingest.repository import PostgresCorpusStore
from study_assistant.ingest.service import CourseIngestor
from study_assistant.learners.repository import PostgresLearnerStore
from study_assistant.learners.service import Learners
from study_assistant.retrieval.repository import HybridQuery, Passage, PostgresSearchStore
from study_assistant.uploads.ocr import OcrmypdfReader
from study_assistant.uploads.repository import PostgresUploadStore
from study_assistant.uploads.service import CourseNotIngestedError, Upload, Uploads, prepare_upload

from ..pdf_files import pdf_bytes

if TYPE_CHECKING:
    from .conftest import FixedLengthEmbedder, MigratedDatabase

from .conftest import APP_ROLE, APP_ROLE_PASSWORD

pytestmark = [pytest.mark.database, pytest.mark.anyio]

# The repository's own course folder: app/tests/integration/<this file> -> repository root.
REPO_COURSES = Path(__file__).resolve().parents[3] / "courses"
SIZE = ChunkSize(size=1000, overlap=100)
# Every page of these tests' files has a text layer, so OCR is never run.
OCR = OcrmypdfReader(["eng"], page_timeout_s=60)
DEMO_CHUNKS = 12
# A word no text of the demo course holds, so a search by words for it can only find the upload.
MARKER = "quizzleplank"
NOTES = pdf_bytes([f"My own notes. The {MARKER} rule says the oldest player starts.", "A second page of notes."])
# An invented revision of the configured model that only this file configures, so its space is new here.
NEW_REVISION = "0a1b2c3d4e5f60718293a4b5c6d7e8f901234567"
# More hits than the course and one upload hold together, so a limit never hides a passage.
ALL = 50


@dataclass(frozen=True)
class Stores:
    """The app's stores on one connection pool, with the demo course ingested and two registered learners."""

    database: PostgresDatabase
    corpus: PostgresCorpusStore
    search: PostgresSearchStore
    upload_store: PostgresUploadStore
    uploads: Uploads
    learners: Learners
    course: CourseManifest
    owner: UUID
    stranger: UUID
    root: Path


@pytest.fixture
async def stores(postgres: MigratedDatabase, embedder: FixedLengthEmbedder, tmp_path: Path) -> AsyncIterator[Stores]:
    """Empty the corpus, ingest the demo course and register two learners, all as the app's role."""
    postgres.empty_corpus()
    database = PostgresDatabase(postgres.settings(APP_ROLE, APP_ROLE_PASSWORD), NoOpTracerProvider())
    await database.open()
    try:
        corpus = PostgresCorpusStore(database)
        course = load_course(REPO_COURSES, "demo")
        await CourseIngestor(corpus, embedder, REPO_COURSES, SIZE).ingest(course)
        learners = Learners(PostgresLearnerStore(database))
        owner, _ = await learners.register()
        stranger, _ = await learners.register()
        upload_store = PostgresUploadStore(database)
        yield Stores(
            database=database,
            corpus=corpus,
            search=PostgresSearchStore(database),
            upload_store=upload_store,
            uploads=_uploads(upload_store, embedder),
            learners=learners,
            course=course,
            owner=owner,
            stranger=stranger,
            root=tmp_path,
        )
    finally:
        await database.close()


def _uploads(store: PostgresUploadStore, embedder: FixedLengthEmbedder) -> Uploads:
    """The upload service on the real store, with limits no file of these tests reaches."""
    tracer = NoOpTracerProvider().get_tracer("tests")
    return Uploads(store, embedder, OCR, SIZE, tracer, max_bytes=1_000_000, max_pages=10)


async def _upload(stores: Stores, learner_id: UUID, data: bytes = NOTES) -> Upload:
    """Upload ``data`` into the demo course as the learner and return what was stored."""
    upload, _created = await stores.uploads.add(stores.course, learner_id, "notes.pdf", data)
    return upload


async def _found(stores: Stores, embedder: FixedLengthEmbedder, path: str, learner_id: UUID | None) -> list[Passage]:
    """Search the demo course for the marker word on one search path, for one learner or for nobody."""
    question = f"what is the {MARKER} rule"
    vector = await embedder.aembed_query(question)
    if path == "nearest":
        return await stores.search.nearest("demo", embedder.space, vector, ALL, learner_id)
    if path == "hybrid":
        # The lowest possible score, so every passage the statement may return is ranked.
        query = HybridQuery(vector=vector, text=question, min_score=-1.0, k=ALL, window=ALL, rrf_constant=60)
        return (await stores.search.hybrid("demo", embedder.space, query, learner_id)).passages
    return await stores.search.lexical("demo", question, ALL, learner_id)


def _vector_rows(postgres: MigratedDatabase, embedder: FixedLengthEmbedder) -> int:
    """Count every vector stored in the configured space, read as the database owner."""
    with postgres.owner_connection() as conn:
        statement = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(embedder.space.vector_table))
        row = conn.execute(statement).fetchone()
    assert row is not None, "a count returned no row"
    count: int = row[0]
    return count


@pytest.mark.parametrize("path", ["nearest", "hybrid", "lexical"])
@pytest.mark.covers("US-023", "AC-2", "AC-3")
async def test_a_passage_of_an_upload_is_returned_only_to_its_owner(
    stores: Stores, embedder: FixedLengthEmbedder, path: str
) -> None:
    """One learner uploads notes with a word found nowhere else; the same search then runs for the owner, for
    another learner and for nobody, on each of the three search statements.

    Expects the upload's passages, marked as an upload, for the owner, and only course passages for the other two.
    Catches a search statement that lost its owner condition: the upload would be returned to everybody.
    """
    await _upload(stores, stores.owner)

    for_owner = await _found(stores, embedder, path, stores.owner)
    for_stranger = await _found(stores, embedder, path, stores.stranger)
    for_nobody = await _found(stores, embedder, path, None)

    owned = [p.source_file for p in for_owner if p.origin == "upload"]
    assert owned, f"the owner's search by '{path}' did not return the upload: {[p.source_file for p in for_owner]}"
    assert all(MARKER not in p.text and p.origin == "course" for p in for_stranger), (
        f"another learner's search by '{path}' returned the upload: {[p.source_file for p in for_stranger]}"
    )
    assert all(MARKER not in p.text and p.origin == "course" for p in for_nobody), (
        f"a search by '{path}' without a learner returned the upload: {[p.source_file for p in for_nobody]}"
    )


@pytest.mark.covers("US-023", "AC-2")
async def test_ingesting_the_course_again_keeps_a_learners_upload(
    stores: Stores, embedder: FixedLengthEmbedder
) -> None:
    """A learner uploads notes, then the course is ingested again from its unchanged files.

    Expects the ingestion to report nothing removed and the owner's search to still find the upload. Catches an
    ingestion that takes an upload for a document the manifest no longer lists and deletes it.
    """
    await _upload(stores, stores.owner)

    report = await CourseIngestor(stores.corpus, embedder, REPO_COURSES, SIZE).ingest(stores.course)

    assert report.removed == [], f"the ingestion removed documents that are not course material: {report.removed}"
    found = await _found(stores, embedder, "lexical", stores.owner)
    assert any(p.origin == "upload" for p in found), "the upload is gone after the course was ingested again"


@pytest.mark.covers("US-023", "AC-3")
async def test_the_counts_of_a_course_leave_uploads_out(stores: Stores, embedder: FixedLengthEmbedder) -> None:
    """Reads the course's stored counts and its vector count, then a learner uploads notes and both are read again.

    Expects the same numbers: what a course holds is shown to everybody, so a learner's file must not change it.
    Catches a count statement without the owner condition.
    """
    before = (await stores.corpus.counts("demo"), await stores.corpus.vector_count("demo", embedder.space))

    await _upload(stores, stores.owner)

    after = (await stores.corpus.counts("demo"), await stores.corpus.vector_count("demo", embedder.space))
    assert after == before, f"an upload changed the course's counts: {before} -> {after}"


async def test_an_upload_made_in_an_earlier_embedding_space_does_not_stop_the_course_from_being_searched(
    postgres: MigratedDatabase, stores: Stores, embedder: FixedLengthEmbedder
) -> None:
    """A learner uploads notes; then the embedding model changes: the migration run prepares the new space and the
    course is ingested again with it, which gives vectors to the course material only.

    Expects the course to count as fully embedded in the new space. Catches a coverage count that includes
    uploads: the upload's chunks have no vector in the new space, so every search of the course would be refused
    for every learner because of one learner's file.
    """
    await _upload(stores, stores.owner)
    new_settings = embedder.settings.model_copy(update={"revision": NEW_REVISION})
    postgres.migrate(new_settings)
    new_embedder = embedder.with_settings(new_settings)
    await CourseIngestor(stores.corpus, new_embedder, REPO_COURSES, SIZE).ingest(stores.course)

    coverage = await stores.search.coverage("demo", new_embedder.space)

    assert (coverage.chunks, coverage.vectors) == (DEMO_CHUNKS, DEMO_CHUNKS), (
        f"the course counts {coverage.vectors} vectors for {coverage.chunks} chunks in the new space; "
        f"its own {DEMO_CHUNKS} chunks all have one"
    )


@pytest.mark.covers("US-023", "AC-8")
async def test_the_same_bytes_uploaded_twice_by_one_learner_are_one_upload(
    postgres: MigratedDatabase, stores: Stores, embedder: FixedLengthEmbedder
) -> None:
    """A learner uploads the same file twice into the same course.

    Expects the second call to return the first upload, marked as not new, and no new vector rows. Catches a
    second upload that doubles the learner's passages, so every search returns each of them twice.
    """
    first, first_created = await stores.uploads.add(stores.course, stores.owner, "notes.pdf", NOTES)
    vectors = _vector_rows(postgres, embedder)

    second, second_created = await stores.uploads.add(stores.course, stores.owner, "the same again.pdf", NOTES)

    assert (first_created, second_created) == (True, False), "the second upload of the same bytes counted as new"
    assert second == first, f"the second upload returned another document: {second} instead of {first}"
    assert _vector_rows(postgres, embedder) == vectors, "the second upload of the same bytes stored more passages"


@pytest.mark.covers("US-023", "AC-8")
async def test_the_same_bytes_stored_by_two_requests_at_once_are_one_upload(
    postgres: MigratedDatabase, stores: Stores, embedder: FixedLengthEmbedder
) -> None:
    """Two requests of one learner with the same file both pass the "is it stored already?" look-up before either
    has written, as happens when a client sends a file twice at once: each prepares the file and then asks the
    store to write it.

    Expects the second write to be refused by the store (it returns nothing) and one document to be left. Catches
    a database that lets both in: the look-up alone cannot stop two requests that run at the same time.
    """
    writes = []
    for _request in range(2):
        prepared = prepare_upload(
            NOTES, "demo", stores.course.language, stores.owner, SIZE, 10, OCR, NoOpTracerProvider().get_tracer("t")
        )
        vectors = await embedder.aembed_documents([chunk.text for chunk in prepared.chunks])
        writes.append(
            await stores.upload_store.add("demo", stores.owner, "notes.pdf", prepared, vectors, embedder.space)
        )

    assert writes[0] is not None and writes[1] is None, f"the two writes returned {writes}"
    with postgres.owner_connection() as conn:
        left = conn.execute("SELECT count(*) FROM documents WHERE learner_id IS NOT NULL").fetchone()
    assert left == (1,), f"{left} documents are stored for one file sent twice at once"


@pytest.mark.covers("US-023", "AC-3")
async def test_the_same_file_from_two_learners_is_stored_for_each_of_them(
    stores: Stores, embedder: FixedLengthEmbedder
) -> None:
    """Two learners upload the same file into the same course.

    Expects both uploads to be stored and each learner's search to return exactly their own. Catches chunk ids
    made from the file alone: the second learner's chunks would collide with the first learner's and the upload
    would fail, or one learner would be given the other's rows.
    """
    mine = await _upload(stores, stores.owner)
    theirs = await _upload(stores, stores.stranger)

    assert mine.upload_id != theirs.upload_id, "two learners got one upload for the same file"
    for learner, upload in ((stores.owner, mine), (stores.stranger, theirs)):
        files = {p.source_file for p in await _found(stores, embedder, "lexical", learner) if p.origin == "upload"}
        assert files == {f"uploads/{upload.upload_id}"}, f"a learner's search returned the uploads {files}"


@pytest.mark.covers("US-023", "AC-5")
async def test_an_upload_is_not_read_or_deleted_with_another_learners_id(stores: Stores) -> None:
    """One learner uploads notes; another learner asks for the upload by its id and then deletes it by its id.

    Expects the other learner to get nothing and to delete nothing, and the owner to still have the upload.
    Catches a read or a delete that looks an upload up by its id alone.
    """
    upload = await _upload(stores, stores.owner)

    seen = await stores.uploads.get(stores.stranger, upload.upload_id)
    removed = await stores.uploads.remove(stores.stranger, upload.upload_id)

    assert seen is None, f"another learner read the upload: {seen}"
    assert removed is False, "another learner's delete was reported as done"
    assert await stores.uploads.get(stores.owner, upload.upload_id) == upload, "the owner's upload is gone or changed"


@pytest.mark.covers("US-023", "AC-6")
async def test_a_deleted_upload_leaves_no_passage_and_no_vector(
    postgres: MigratedDatabase, stores: Stores, embedder: FixedLengthEmbedder
) -> None:
    """A learner uploads notes and deletes them.

    Expects the owner's search to return course passages only and the vector table to hold as many rows as before
    the upload. Catches a delete that removes the document's row but leaves its chunks or vectors searchable.
    """
    vectors = _vector_rows(postgres, embedder)
    upload = await _upload(stores, stores.owner)

    removed = await stores.uploads.remove(stores.owner, upload.upload_id)

    assert removed is True, "the owner's delete was not reported as done"
    found = await _found(stores, embedder, "nearest", stores.owner)
    assert all(p.origin == "course" for p in found), "a deleted upload is still returned by the owner's search"
    assert _vector_rows(postgres, embedder) == vectors, "a deleted upload left vectors behind"


@pytest.mark.covers("US-023", "AC-6")
async def test_deleting_a_learner_removes_the_learners_uploads(
    postgres: MigratedDatabase, stores: Stores, embedder: FixedLengthEmbedder
) -> None:
    """A learner uploads notes, then an operator deletes the learner.

    Expects no document with an owner to be left and the vector table to hold as many rows as before the upload.
    Catches an upload that outlives its learner: nobody could reach it or delete it any more.
    """
    vectors = _vector_rows(postgres, embedder)
    await _upload(stores, stores.owner)

    await stores.learners.remove(stores.owner)

    with postgres.owner_connection() as conn:
        left = conn.execute("SELECT count(*) FROM documents WHERE learner_id IS NOT NULL").fetchone()
    assert left == (0,), f"{left} uploads are left after their learner was deleted"
    assert _vector_rows(postgres, embedder) == vectors, "the uploads of a deleted learner left vectors behind"


@pytest.mark.covers("US-027", "AC-10")
@pytest.mark.covers("US-023", "AC-6")
async def test_deleting_an_upload_deletes_the_owners_conversations_in_its_course(stores: Stores) -> None:
    """The owner of an upload talks about its course and about another one, and a stranger about the same course.
    The stranger first tries to delete the upload, then the owner does.

    Expects only the owner's conversation in that course to be gone, and only after the owner's request. Catches
    passages of a deleted file that live on in a history and are told on from there, and a deletion that takes
    conversations it should not.
    """
    upload = await _upload(stores, stores.owner)
    talks = PostgresConversationStore(stores.database)
    kept = {
        "the owner's here": (stores.owner, "demo"),
        "the owner's elsewhere": (stores.owner, "hill_board"),
        "the stranger's here": (stores.stranger, "demo"),
    }
    ids = {name: (await talks.start(*whose, "tutor")).conversation_id for name, whose in kept.items()}

    async def left() -> set[str]:
        """Return the names of the conversations that are still there."""
        return {name for name, whose in kept.items() if await talks.state(*whose, ids[name]) is not None}

    assert not await stores.uploads.remove(stores.stranger, upload.upload_id), "a stranger deleted the upload"
    assert await left() == set(kept), f"a refused deletion left only {await left()}"
    await stores.uploads.remove(stores.owner, upload.upload_id)
    assert await left() == set(kept) - {"the owner's here"}, f"after the deletion there is {await left()}"


async def test_an_upload_into_a_course_never_ingested_is_refused_and_stores_nothing(
    postgres: MigratedDatabase, stores: Stores, embedder: FixedLengthEmbedder
) -> None:
    """A learner uploads notes into a course that the app serves but that was never ingested, so it has no row.

    Expects the typed error and no document left. Catches the database's refusal reaching the learner as a server
    error, and a half-stored upload.
    """
    never_ingested = stores.course.model_copy(update={"id": "demo_never_ingested"})

    with pytest.raises(CourseNotIngestedError):
        await stores.uploads.add(never_ingested, stores.owner, "notes.pdf", NOTES)

    with postgres.owner_connection() as conn:
        left = conn.execute("SELECT count(*) FROM documents WHERE learner_id IS NOT NULL").fetchone()
    assert left == (0,), f"{left} documents were stored for a course that has no row"


class OneScannedPage:
    """OCR that reads the same sentence on every page it is asked for; the upload store never sees the tool."""

    engine = "test-ocr 1.0"

    def available(self) -> bool:
        """Say the tool is installed."""
        return True

    def read_pages(self, data: bytes, pages: Sequence[int]) -> bytes:
        """Return a one-page PDF holding the sentence, as OCRmyPDF returns the scan with a text layer added."""
        return pdf_bytes([f"Scanned notes on the {MARKER} rule."])


@pytest.mark.covers("US-023", "AC-10")
async def test_a_stored_upload_keeps_which_pages_ocr_read_and_with_which_tool(
    stores: Stores, embedder: FixedLengthEmbedder
) -> None:
    """A learner uploads a one-page scan that OCR reads; the upload is then read back by its id.

    Expects the stored upload to list page 1 as read by OCR and to name the OCR tool, as the reply did. Catches the
    two values not written, written into each other's column, or not read back, so a learner who opens the upload
    later no longer sees where its text came from.
    """
    tracer = NoOpTracerProvider().get_tracer("tests")
    uploads = Uploads(stores.upload_store, embedder, OneScannedPage(), SIZE, tracer, max_bytes=1_000_000, max_pages=10)
    added, _created = await uploads.add(stores.course, stores.owner, "scan.pdf", pdf_bytes([""]))

    read = await stores.upload_store.get(stores.owner, added.upload_id)

    found = None if read is None else (read.ocr_pages, read.ocr_engine, read.pages_without_text)
    assert found == ([1], "test-ocr 1.0", []), f"(OCR pages, OCR tool, pages without text) read back as {found}"
