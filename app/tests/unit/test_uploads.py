"""A learner's uploads: what a file becomes, which files are refused, and what the upload endpoints answer.

The database is a fake that keeps uploads per learner, as the real tables do; that an upload really reaches only
its owner's searches is checked against a real PostgreSQL in the integration tests.
"""

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from httpx2 import Response
from opentelemetry.trace import NoOpTracerProvider

from study_assistant.composition import build_app
from study_assistant.embed.remote import EmbeddingServiceUnavailableError
from study_assistant.ingest.chunker import ChunkSize
from study_assistant.settings import AskSettings, CoursesSettings, SearchSettings, Settings, UploadSettings
from study_assistant.uploads.service import (
    NotAPdfError,
    NoTextFoundError,
    UploadTooManyPagesError,
    prepare_upload,
    source_file,
)

from ..pdf_files import encrypted_pdf_bytes, pdf_bytes
from .conftest import (
    FakeDecisionModel,
    FakeLearnerStore,
    FakePageReader,
    FakeSearchStore,
    FakeUploadStore,
    scored_passages,
)

if TYPE_CHECKING:
    from .conftest import FakeChatModel, FakeDatabase, FakeEmbedder

# The repository's own course folder: app/tests/unit/<this file> -> repository root.
REPO_COURSES = Path(__file__).resolve().parents[3] / "courses"
SIZE = ChunkSize(size=1000, overlap=100)
UPLOADS = "/v1/courses/demo/uploads"
NOTES = pdf_bytes(["My notes: the oldest player starts.", "A second page of notes."])
PDF = "application/pdf"
# Spans of the preparation tests go nowhere; the tracing tests read them.
TRACER = NoOpTracerProvider().get_tracer("tests")


class Stack:
    """The app serving the demo course on fakes, with helpers for a learner's header and for sending a file."""

    def __init__(
        self,
        settings: Settings,
        db: FakeDatabase,
        embedder: FakeEmbedder,
        uploads: FakeUploadStore,
        search: FakeSearchStore,
        model: FakeChatModel,
        limits: UploadSettings | None = None,
        reader: FakePageReader | None = None,
    ) -> None:
        """Build the app; ``limits`` replaces the default limits of one file and ``reader`` the OCR tool, which
        otherwise reads nothing."""
        self.reader = reader if reader is not None else FakePageReader()
        courses = CoursesSettings(manifest_dir=REPO_COURSES, source_dir=REPO_COURSES, enabled=("demo",))
        update: dict[str, object] = {
            "courses": courses,
            "search": SearchSettings(default_k=5, max_k=10, min_score=0.85),
            "ask": AskSettings(mode="grounded"),
        }
        if limits is not None:
            update["uploads"] = limits
        app = build_app(
            settings.model_copy(update=update),
            db,
            embedder=embedder,
            search_store=search,
            chat_model=model,
            decision_model=FakeDecisionModel(),
            learner_store=FakeLearnerStore(),
            upload_store=uploads,
            page_reader=self.reader,
        )
        self.client = TestClient(app)
        self.admin = {"X-Admin-Key": settings.admin.api_key.get_secret_value()}
        self.uploads = uploads
        self.embedder = embedder
        self.search = search
        self.model = model

    def learner(self) -> dict[str, str]:
        """Register a learner as an operator does and return the header its requests carry."""
        response = self.client.post("/v1/admin/learners", headers=self.admin)
        assert response.status_code == 201, f"registering a learner failed: {response.text}"
        return {"Authorization": f"Bearer {response.json()['api_key']}"}

    def send(self, headers: dict[str, str], data: bytes = NOTES, name: str = "notes.pdf") -> Response:
        """Upload ``data`` under ``name`` into the demo course with the given headers; return the response."""
        return self.client.post(UPLOADS, headers=headers, files={"file": (name, data, PDF)})


@pytest.fixture
def stack(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_upload_store: FakeUploadStore,
    fake_chat_model: FakeChatModel,
) -> Stack:
    """The app on fakes with the default limits and a search store that finds nothing."""
    return Stack(settings, fake_db, fake_embedder, fake_upload_store, FakeSearchStore([]), fake_chat_model)


@pytest.mark.covers("US-023", "AC-11")
def test_a_page_without_text_is_named_and_the_other_pages_keep_their_numbers() -> None:
    """Prepares a file of three pages whose second page has no text layer.

    Expects page 2 to be listed as without text, three pages counted, and every chunk to sit on page 1 or 3.
    Catches a page without text being dropped silently, and pages renumbered after the gap, which would send a
    learner to the wrong page.
    """
    data = pdf_bytes(["First page text.", "", "Third page text."])

    prepared = prepare_upload(data, "demo", "en", uuid4(), SIZE, 10, FakePageReader(), TRACER)

    assert prepared.pages_without_text == (2,), f"pages without text: {prepared.pages_without_text}, expected (2,)"
    assert prepared.page_count == 3, f"{prepared.page_count} pages counted, the file has 3"
    pages = {page for chunk in prepared.chunks for page in (chunk.page_start, chunk.page_end)}
    assert pages == {1, 3}, f"the chunks sit on pages {sorted(pages)}, the text is on pages 1 and 3"


@pytest.mark.covers("US-023", "AC-7")
def test_bytes_that_are_not_a_pdf_are_refused_whatever_the_file_is_called() -> None:
    """Prepares plain text bytes, as a text file renamed to ".pdf" would hold.

    Expects the "not a PDF" refusal. Catches a file accepted by its name or declared type.
    """
    with pytest.raises(NotAPdfError):
        prepare_upload(b"just some notes, not a PDF", "demo", "en", uuid4(), SIZE, 10, FakePageReader(), TRACER)


@pytest.mark.covers("US-023", "AC-7")
def test_a_file_with_more_pages_than_the_limit_is_refused() -> None:
    """Prepares a file of three pages with a limit of two.

    Expects the "too many pages" refusal naming both numbers. Catches a limit that is read but not applied.
    """
    with pytest.raises(UploadTooManyPagesError) as refused:
        prepare_upload(pdf_bytes(["One.", "Two.", "Three."]), "demo", "en", uuid4(), SIZE, 2, FakePageReader(), TRACER)

    assert (refused.value.pages, refused.value.limit) == (3, 2), f"refused with {refused.value}"


@pytest.mark.covers("US-023", "AC-11")
def test_a_file_where_no_page_gives_text_is_refused() -> None:
    """Prepares a file of two pages without any text layer, as a scan is.

    Expects the "no text found" refusal. Catches such a file stored as an upload with zero passages, which would
    look like a success and never be found by any search.
    """
    with pytest.raises(NoTextFoundError):
        prepare_upload(pdf_bytes(["", ""]), "demo", "en", uuid4(), SIZE, 10, FakePageReader(), TRACER)


@pytest.mark.covers("US-023", "AC-10")
def test_only_the_pages_without_a_text_layer_are_read_with_ocr() -> None:
    """Prepares a file of three pages whose second page has no text layer, with an OCR tool that would read a
    different text on every page.

    Expects OCR to be asked for page 2 only, page 2 listed as read by OCR with its OCR text in the passages, and
    pages 1 and 3 kept with their own text layer. Catches every page sent to OCR (slow, and a good text layer
    replaced by OCR guesses), and OCR text taken for a page that had its own text.
    """
    data = pdf_bytes(["Layer text of page one.", "", "Layer text of page three."])
    reader = FakePageReader(["OCR guess one.", "Scanned text of page two.", "OCR guess three."])

    prepared = prepare_upload(data, "demo", "en", uuid4(), SIZE, 10, reader, TRACER)

    text = " ".join(chunk.text for chunk in prepared.chunks)
    assert reader.calls == [(2,)], f"OCR was asked for pages {reader.calls}, only page 2 has no text layer"
    assert prepared.ocr_pages == (2,), f"pages read by OCR: {prepared.ocr_pages}, expected (2,)"
    assert "Scanned text of page two." in text, f"the OCR text of page 2 is not in the passages: {text!r}"
    assert "OCR guess" not in text, f"OCR text replaced a page that had a text layer: {text!r}"


@pytest.mark.covers("US-023", "AC-11")
def test_a_page_ocr_cannot_read_is_named_as_a_page_without_text() -> None:
    """Prepares a scan of two pages without a text layer, where OCR reads page 1 and gives nothing for page 2, as
    for a blank page or one that ran past the page time limit.

    Expects page 1 listed as read by OCR, page 2 listed as without text, and the OCR tool named. Catches a page sent
    to OCR and counted as read although nothing came back, which would hide an unreadable page from the learner.
    """
    reader = FakePageReader(["Scanned text of page one.", ""])

    prepared = prepare_upload(pdf_bytes(["", ""]), "demo", "en", uuid4(), SIZE, 10, reader, TRACER)

    found = (prepared.ocr_pages, prepared.pages_without_text, prepared.ocr_engine)
    assert found == ((1,), (2,), "fake-ocr 1.0"), f"(read by OCR, without text, OCR tool) were {found}"


@pytest.mark.covers("US-023", "AC-10")
def test_a_file_with_a_text_layer_on_every_page_never_goes_through_ocr() -> None:
    """Prepares a file whose two pages both have a text layer.

    Expects no call to the OCR tool, no page listed as read by OCR and no OCR tool named. Catches OCR run on every
    file, which makes each upload many times slower, and an OCR tool named for a document it never read.
    """
    reader = FakePageReader(["OCR guess one.", "OCR guess two."])

    prepared = prepare_upload(NOTES, "demo", "en", uuid4(), SIZE, 10, reader, TRACER)

    found = (reader.calls, prepared.ocr_pages, prepared.ocr_engine)
    assert found == ([], (), None), f"(OCR calls, pages read by OCR, OCR tool) were {found} for a text file"


@pytest.mark.covers("US-023", "AC-1")
def test_an_upload_needs_a_learners_key(stack: Stack) -> None:
    """Sends a file without any key.

    Expects 401 and nothing stored. Catches an upload endpoint open to callers who are not learners.
    """
    response = stack.send(headers={})

    assert response.status_code == 401, f"an upload without a key got {response.status_code}: {response.text}"
    assert stack.uploads.stored == [], "an upload without a key was stored"


@pytest.mark.covers("US-023", "AC-1")
def test_a_new_upload_is_answered_201_with_its_pages_and_status(stack: Stack) -> None:
    """A learner sends a file of two pages, both with text.

    Expects 201 and a reply that names the course, the file name, two pages, none without text, the status
    "ready" and the same number of passages the store got. Catches a reply that does not say what was stored.
    """
    response = stack.send(stack.learner())

    assert response.status_code == 201, f"a new upload got {response.status_code}: {response.text}"
    body = response.json()
    stored = stack.uploads.stored[0][3]
    reported = (body["course_id"], body["file_name"], body["page_count"], body["pages_without_text"], body["status"])
    assert reported == ("demo", "notes.pdf", 2, [], "ready"), f"the reply says {reported}"
    assert body["chunks"] == len(stored.chunks) > 0, f"the reply counts {body['chunks']} passages"


@pytest.mark.covers("US-023", "AC-8")
def test_the_same_file_sent_again_is_answered_200_with_the_first_upload(stack: Stack) -> None:
    """A learner sends the same file twice.

    Expects 200 the second time with the id of the first upload, and one stored upload. Catches a second send
    answered as a new upload, which a client would count as a second document.
    """
    learner = stack.learner()
    first = stack.send(learner)

    second = stack.send(learner)

    assert second.status_code == 200, f"the same file again got {second.status_code}: {second.text}"
    assert second.json()["upload_id"] == first.json()["upload_id"], "the second send got another upload id"
    assert len(stack.uploads.stored) == 1, f"{len(stack.uploads.stored)} uploads are stored for one file"


@pytest.mark.covers("US-023", "AC-7")
def test_a_file_over_the_size_limit_is_answered_413_and_is_never_embedded(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_upload_store: FakeUploadStore,
    fake_chat_model: FakeChatModel,
) -> None:
    """Runs the app with a size limit one byte below the file's size, then a learner sends the file.

    Expects 413 with the code "upload_too_large", no call to the embedder and nothing stored. Catches a limit
    compared the wrong way round or checked after the work is done.
    """
    limits = UploadSettings(max_bytes=len(NOTES) - 1, max_pages=10)
    stack = Stack(settings, fake_db, fake_embedder, fake_upload_store, FakeSearchStore([]), fake_chat_model, limits)

    response = stack.send(stack.learner())

    assert response.status_code == 413, f"a file over the limit got {response.status_code}: {response.text}"
    assert response.json()["error"]["code"] == "upload_too_large", f"the error is {response.json()['error']}"
    assert stack.embedder.calls == [], "a file over the size limit was sent to the embedder"
    assert stack.uploads.stored == [], "a file over the size limit was stored"


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (b"just some notes, not a PDF", "not_a_pdf"),
        (pdf_bytes(["", ""]), "no_text_found"),
        (pdf_bytes(["One."] * 51), "too_many_pages"),
        (encrypted_pdf_bytes(["My locked notes."]), "encrypted_pdf"),
    ],
    ids=["not_a_pdf", "no_text_found", "too_many_pages", "encrypted_pdf"],
)
@pytest.mark.covers("US-023", "AC-7", "AC-11")
def test_a_refused_file_is_answered_422_with_its_own_code_and_stores_nothing(
    stack: Stack, data: bytes, code: str
) -> None:
    """A learner sends a file the app refuses: not a PDF, without any text even after OCR, longer than the default 50
    pages, or locked with a password.

    Expects 422 with the code of that reason and nothing stored. Catches two reasons sharing one code, so a client
    could not tell the learner what to fix, and a refused file that still left rows.
    """
    response = stack.send(stack.learner(), data)

    assert response.status_code == 422, f"a refused file got {response.status_code}: {response.text}"
    assert response.json()["error"]["code"] == code, f"the error is {response.json()['error']}, expected {code}"
    assert stack.uploads.stored == [], "a refused file was stored"


@pytest.mark.covers("US-023", "AC-9")
def test_the_file_name_is_kept_as_a_label_and_names_nothing_that_is_stored(stack: Stack) -> None:
    """A learner sends a file whose name is a path out of any upload folder.

    Expects the name back unchanged as the label, and the stored document named from the upload's id alone.
    Catches a stored name built from the client's file name, which lets a client choose where rows or files go.
    """
    hostile = "../../secrets/admin.pdf"

    response = stack.send(stack.learner(), name=hostile)

    assert response.status_code == 201, f"the upload got {response.status_code}: {response.text}"
    body = response.json()
    assert body["file_name"] == hostile, f"the label came back as {body['file_name']!r}"
    stored = stack.uploads.stored[0][3]
    assert source_file(stored.upload_id) == f"uploads/{body['upload_id']}", (
        f"the stored document is named {source_file(stored.upload_id)!r}, not after its id"
    )
    assert all("secrets" not in str(chunk.id) for chunk in stored.chunks), "the file name reached the chunk ids"


def test_an_embedding_server_that_cannot_be_reached_is_answered_503_and_stores_nothing(stack: Stack) -> None:
    """The embedding server is down when a learner sends a file.

    Expects 503 with the code "embedding_unavailable" and nothing stored. Catches an upload stored without
    vectors, which no search by meaning could ever find, and a failure answered as a server error without a code.
    """
    stack.embedder.error = EmbeddingServiceUnavailableError("ConnectError")

    response = stack.send(stack.learner())

    assert response.status_code == 503, f"the upload got {response.status_code}: {response.text}"
    assert response.json()["error"]["code"] == "embedding_unavailable", f"the error is {response.json()['error']}"
    assert stack.uploads.stored == [], "an upload without vectors was stored"


@pytest.mark.parametrize("method", ["GET", "DELETE"])
@pytest.mark.covers("US-023", "AC-5")
def test_another_learners_upload_id_is_answered_like_an_unknown_id(stack: Stack, method: str) -> None:
    """One learner uploads a file; another learner reads it and deletes it by its id, and also by an id nobody has.

    Expects the same 404 answer for both ids, and the upload still stored. Catches an answer that tells a
    stranger the id exists (a 403, or another message), and a delete that removes it.
    """
    upload_id = stack.send(stack.learner()).json()["upload_id"]
    stranger = stack.learner()

    foreign = stack.client.request(method, f"/v1/uploads/{upload_id}", headers=stranger)
    unknown = stack.client.request(method, f"/v1/uploads/{uuid4()}", headers=stranger)

    assert (foreign.status_code, unknown.status_code) == (404, 404), (
        f"{method} of another learner's upload got {foreign.status_code}, of an unknown id {unknown.status_code}"
    )
    assert foreign.json()["error"]["code"] == unknown.json()["error"]["code"], "the two answers have different codes"
    assert len(stack.uploads.stored) == 1, "another learner's request removed the upload"


@pytest.mark.covers("US-023", "AC-6")
def test_the_owner_lists_and_deletes_their_upload(stack: Stack) -> None:
    """A learner uploads a file, lists their uploads, deletes the upload and lists again.

    Expects the upload in the first list, 204 for the delete and an empty second list. Catches a delete that
    answers success without removing anything.
    """
    learner = stack.learner()
    upload_id = stack.send(learner).json()["upload_id"]
    before = [upload["upload_id"] for upload in stack.client.get("/v1/uploads", headers=learner).json()["uploads"]]

    deleted = stack.client.delete(f"/v1/uploads/{upload_id}", headers=learner)

    after = stack.client.get("/v1/uploads", headers=learner).json()["uploads"]
    assert before == [upload_id], f"the learner's list held {before} before the delete"
    assert deleted.status_code == 204, f"the delete got {deleted.status_code}: {deleted.text}"
    assert after == [], f"the learner's list still holds {after} after the delete"


@pytest.mark.parametrize("path", ["/v1/search", "/v1/ask"])
@pytest.mark.covers("US-023", "AC-2", "AC-3")
def test_a_search_or_a_question_is_run_for_the_learner_of_its_key_and_for_nobody_without_one(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_upload_store: FakeUploadStore,
    fake_chat_model: FakeChatModel,
    path: str,
) -> None:
    """Sends the same request twice, first with a learner's key and then without any key. No passage reaches the
    lowest score, so a question is declined before the model is called.

    Expects the search store to be asked first for that learner and then for nobody. Catches a learner that is
    read from the key and not passed on (the owner would never find their uploads), and a request without a key
    run for some learner.
    """
    search = FakeSearchStore(scored_passages(0.1))
    stack = Stack(settings, fake_db, fake_embedder, fake_upload_store, search, fake_chat_model)
    learner = stack.learner()
    body = (
        {"course_id": "demo", "query": "who starts?"}
        if path == "/v1/search"
        else {
            "course_id": "demo",
            "question": "who starts?",
        }
    )

    with_key = stack.client.post(path, json=body, headers=learner)
    without_key = stack.client.post(path, json=body)

    assert (with_key.status_code, without_key.status_code) == (200, 200), (
        f"the requests got {with_key.status_code} and {without_key.status_code}: {with_key.text}"
    )
    first, second = search.asked_learners
    assert first is not None, "a request with a learner's key was searched for nobody"
    assert second is None, f"a request without a key was searched for learner {second}"


@pytest.mark.parametrize("path", ["/v1/search", "/v1/ask"])
@pytest.mark.covers("US-023", "AC-4")
def test_a_key_that_belongs_to_no_learner_is_refused_and_nothing_is_searched(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_upload_store: FakeUploadStore,
    fake_chat_model: FakeChatModel,
    path: str,
) -> None:
    """Sends a search and a question with a bearer key no learner has.

    Expects 401 and no search at all. Catches a wrong key treated as no key: the learner would get an answer
    without their own material and nothing would tell them why.
    """
    search = FakeSearchStore(scored_passages(0.9))
    stack = Stack(settings, fake_db, fake_embedder, fake_upload_store, search, fake_chat_model)
    body = (
        {"course_id": "demo", "query": "who starts?"}
        if path == "/v1/search"
        else {
            "course_id": "demo",
            "question": "who starts?",
        }
    )

    response = stack.client.post(path, json=body, headers={"Authorization": "Bearer not-a-learners-key"})

    assert response.status_code == 401, f"a key of no learner got {response.status_code}: {response.text}"
    assert search.asked_learners == [], "a request with a key of no learner was searched"
    assert stack.model.calls == [], "a request with a key of no learner reached the model"


def test_a_wrong_method_on_an_upload_names_every_method_the_path_supports(stack: Stack) -> None:
    """Sends a POST to the path of one upload, which is served for GET and for DELETE by two routes.

    Expects 405 with both methods in the Allow header. Catches an answer that names only the methods of the
    path's first route, which tells a client that an upload cannot be deleted.
    """
    response = stack.client.post(f"/v1/uploads/{uuid4()}", headers=stack.learner())

    assert response.status_code == 405, f"a POST to an upload got {response.status_code}: {response.text}"
    allowed = {method.strip() for method in response.headers["allow"].split(",")}
    assert allowed == {"DELETE", "GET"}, f"the Allow header names {sorted(allowed)}"


@pytest.mark.parametrize("path", ["/v1/search", "/v1/ask"])
@pytest.mark.covers("US-023", "AC-2")
def test_the_api_description_says_the_learners_key_is_optional_for_search_and_ask(stack: Stack, path: str) -> None:
    """Reads the API description the app publishes.

    Expects the operation to list two accepted ways to call it: with the bearer key and with no key. Catches a
    description that makes the key required, so generated clients and contract tools refuse or flag every request
    without a key although the app answers it.
    """
    operation = stack.client.get("/openapi.json").json()["paths"][path]["post"]

    assert {} in operation["security"], f"{path} does not list 'no key' as accepted: {operation['security']}"
    assert any("HTTPBearer" in way for way in operation["security"]), (
        f"{path} does not list the bearer key as accepted: {operation['security']}"
    )


@pytest.mark.covers("US-023", "AC-10")
def test_the_reply_says_which_pages_were_read_by_ocr_and_by_which_tool(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_upload_store: FakeUploadStore,
    fake_chat_model: FakeChatModel,
) -> None:
    """A learner sends a file whose first page has a text layer and whose second is a scan that OCR reads.

    Expects 201 "ready" with page 2 listed as read by OCR, no page without text, and the OCR tool named. Catches the
    OCR result lost between the preparation and the reply, so a learner could not tell a passage read from an image.
    """
    reader = FakePageReader(["", "Scanned notes on the second page."])
    stack = Stack(
        settings, fake_db, fake_embedder, fake_upload_store, FakeSearchStore([]), fake_chat_model, None, reader
    )

    response = stack.send(stack.learner(), pdf_bytes(["Typed notes on the first page.", ""]))

    body = response.json()
    found = (response.status_code, body.get("status"), body.get("ocr_pages"), body.get("pages_without_text"))
    assert found == (201, "ready", [2], []), f"(status code, status, OCR pages, pages without text) were {found}"
    assert body["ocr_engine"] == "fake-ocr 1.0", f"the reply names the OCR tool as {body['ocr_engine']!r}"


@pytest.mark.covers("US-023", "AC-12")
def test_an_ocr_tool_that_cannot_run_is_a_503_and_stores_nothing(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_upload_store: FakeUploadStore,
    fake_chat_model: FakeChatModel,
) -> None:
    """A learner sends a scan while the OCR tool fails as a whole, as when Tesseract is missing from the image.

    Expects 503 with the code "ocr_unavailable", no call to the embedder and nothing stored. Catches an OCR failure
    taken for "no text found" (the learner is told the file is empty, which is false) or stored as an upload with
    every page listed as without text.
    """
    reader = FakePageReader(failing=True)
    stack = Stack(
        settings, fake_db, fake_embedder, fake_upload_store, FakeSearchStore([]), fake_chat_model, None, reader
    )

    response = stack.send(stack.learner(), pdf_bytes(["", ""]))

    assert response.status_code == 503, f"a failed OCR got {response.status_code}: {response.text}"
    assert response.json()["error"]["code"] == "ocr_unavailable", f"the error is {response.json()['error']}"
    assert (stack.embedder.calls, stack.uploads.stored) == ([], []), "a file whose OCR failed was embedded or stored"


@pytest.mark.covers("US-023", "AC-8")
def test_the_same_scan_sent_twice_is_read_with_ocr_once(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_upload_store: FakeUploadStore,
    fake_chat_model: FakeChatModel,
) -> None:
    """A learner sends the same scan twice.

    Expects 201 then 200 for the same upload, and the OCR tool asked only once. Catches the stored copy recognised
    only after the whole file was read again, which makes every repeated upload of a scan as slow as the first.
    """
    reader = FakePageReader(["Scanned notes."])
    stack = Stack(
        settings, fake_db, fake_embedder, fake_upload_store, FakeSearchStore([]), fake_chat_model, None, reader
    )
    learner, scan = stack.learner(), pdf_bytes([""])

    first, second = stack.send(learner, scan), stack.send(learner, scan)

    codes = (first.status_code, second.status_code)
    assert codes == (201, 200), f"the two uploads answered {codes}: {second.text}"
    assert len(reader.calls) == 1, f"OCR was run {len(reader.calls)} times for the same bytes"
