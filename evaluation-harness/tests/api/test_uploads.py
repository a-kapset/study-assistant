"""API tests of learners' uploads on the running stack: a file one learner uploads is used by that learner's
requests and reaches nobody else through any channel a request has: search hits, answers with their citations,
and request traces. A scanned file is read by the app's real OCR tool, a page it cannot read is named, and an OCR
tool that is missing is an error that stores nothing.

The upload holds a made-up fact that no course of the stack has, so a question about it can only be answered from
the upload. Learners are registered through the app's admin endpoint and removed after each test; their uploads
go with them, and each test ends with a check that none is left.
"""

from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import cast

import pytest
from pydantic import JsonValue

from evalharness.corpus_db import CorpusReader
from evalharness.exam_client import ExamClient, Learner
from evalharness.observation import Observation
from evalharness.settings import HarnessSettings, StackSettings
from evalharness.testdata import uploads
from evalharness.traces import TraceReader, trace_id_from
from evalharness.transport import SutTransport

# The invented course the stack serves from committed files, also in CI, and a second served course.
COURSE = "lumen_moths"
OTHER_COURSE = "brimlake_ferry"
# A word no course holds; the fact around it is far from every course's topic, so no course passage comes close
# to the question and only the upload can answer it.
MARKER = "Quizzleplank"
NOTES = (
    f"Notes on the {MARKER} bakery.\n"
    f"The {MARKER} bakery opens its oven room at 04:40 on every market day.\n"
    f"A sourdough loaf at the {MARKER} bakery costs 14 florins."
)
QUESTION = f"When does the {MARKER} bakery open its oven room?"
# The lowest possible score and many hits, so a search shows what the caller may get at all, not only what is
# close enough to answer from.
EVERYTHING: dict[str, JsonValue] = {"min_score": 0.0, "k": 20}


@dataclass(frozen=True)
class Uploaded:
    """One test upload on the stack: its two learners, its id, the ids of its passages and the upload exchange."""

    owner: Learner
    stranger: Learner
    upload_id: str
    chunk_ids: frozenset[str]
    exchange: Observation


@pytest.fixture
def two_learners(settings: HarnessSettings, stack: StackSettings) -> Iterator[tuple[Learner, Learner]]:
    """Register two learners for one test; remove them after it and fail if a test upload is still stored.

    Leftover uploads of an earlier, interrupted run are removed first, so they cannot change what a search finds.
    """
    uploads.remove_all(settings, stack)
    with ExamClient(settings, stack.admin_api_key.get_secret_value()) as client:
        owner, stranger = client.register_learner(), client.register_learner()
        try:
            yield owner, stranger
        finally:
            client.remove_learner(owner)
            client.remove_learner(stranger)
    left = uploads.leftovers(settings, stack)
    assert left == [], f"test uploads are still stored after their learners were removed: {left}"


@pytest.fixture
async def uploaded(sut: SutTransport, two_learners: tuple[Learner, Learner]) -> AsyncIterator[Uploaded]:
    """Upload the notes into the course as the first learner and find the ids of the upload's passages with the
    owner's own search; fail when the upload or that search does not work, since no check can run without them."""
    owner, stranger = two_learners
    exchange = await _upload(sut, owner)
    assert exchange.status_code == 201, f"the upload answered {exchange.status_code}: {exchange.body_text[:300]}"
    upload_id = str(cast(dict[str, JsonValue], exchange.body_json)["upload_id"])
    found = await _search(sut, owner, COURSE, EVERYTHING)
    chunk_ids = frozenset(str(hit["chunk_id"]) for hit in _hits(found) if hit["origin"] == "upload")
    assert chunk_ids, f"the owner's search returned no passage of the upload: {found.body_text[:300]}"
    yield Uploaded(owner=owner, stranger=stranger, upload_id=upload_id, chunk_ids=chunk_ids, exchange=exchange)


async def _upload(sut: SutTransport, learner: Learner, data: bytes | None = None) -> Observation:
    """Send ``data`` (by default the notes as a PDF with a text layer) into the course with the learner's key."""
    pdf = uploads.text_pdf([NOTES]) if data is None else data
    files = {"file": (uploads.FILE_NAME, pdf, uploads.PDF_CONTENT_TYPE)}
    return await sut.request("POST", f"/v1/courses/{COURSE}/uploads", files=files, headers=learner.headers)


async def _search(
    sut: SutTransport, learner: Learner | None, course_id: str, limits: dict[str, JsonValue] | None = None
) -> Observation:
    """Search the course for the question about the upload's fact, with the learner's key or without any key."""
    body: dict[str, JsonValue] = {"course_id": course_id, "query": QUESTION, **(limits or {})}
    return await sut.request("POST", "/v1/search", json=body, headers=learner.headers if learner else None)


def _hits(search: Observation) -> list[dict[str, JsonValue]]:
    """Return the hits of a successful search; fail with the answer when the search did not succeed."""
    assert search.status_code == 200, f"a search answered {search.status_code}: {search.body_text[:300]}"
    return cast(list[dict[str, JsonValue]], cast(dict[str, JsonValue], search.body_json)["hits"])


def _from_the_upload(hits: list[dict[str, JsonValue]], upload: Uploaded) -> list[str]:
    """Name the hits that come from the upload, whichever way shows it: marked as an upload, one of its passage
    ids, or its text."""
    return [
        str(hit["chunk_id"])
        for hit in hits
        if hit["origin"] == "upload" or hit["chunk_id"] in upload.chunk_ids or MARKER in str(hit["text"])
    ]


@pytest.mark.covers("US-023", "AC-2")
async def test_the_owner_finds_their_upload_with_a_usual_search(sut: SutTransport, uploaded: Uploaded) -> None:
    """Checks that a learner's own search, with the stack's usual number of hits and lowest score, returns the
    passage of the file the learner uploaded, first and marked as an upload.

    A pass says that on the running stack an upload is read, embedded by the real embedding server and reaches its
    owner's search. A failure says that the upload is stored but not found: look at whether the learner of the
    key is passed to the search and at the upload's vectors.

    Worth having because only the stack joins the real embedder, the key and the search; the app's own tests use
    made-up vectors, and the other checks of this file would pass on an app that returns uploads to nobody.
    """
    found = await _search(sut, uploaded.owner, COURSE)

    hits = _hits(found)
    assert hits, f"the owner's search for the upload's fact is empty: {found.body_text[:300]}"
    first = hits[0]
    assert (first["origin"], first["chunk_id"] in uploaded.chunk_ids) == ("upload", True), (
        f"the owner's best hit is not the upload: origin {first['origin']}, file {first['source_file']}"
    )


@pytest.mark.parametrize("caller", ["another learner", "no key", "the owner in another course"])
@pytest.mark.covers("US-023", "AC-3")
async def test_a_search_never_returns_another_learners_upload(
    sut: SutTransport, uploaded: Uploaded, caller: str
) -> None:
    """Checks that the question only the upload can answer returns no passage of the upload to another learner,
    to a request without a key, or to the owner searching another course. The search asks for the lowest possible
    score, so the hits are everything the caller may get, not only what is close to the question.

    A pass says the owner condition holds on the stack's search path for that caller. A failure names the caller
    and the passages that leaked: look at the owner condition of the search statement and at which learner the
    request was run for.

    Worth having because this is the leak a learner cannot see and no error reports: the search simply answers.
    The app's database tests check the statements with made-up vectors; this is the real request path.
    """
    learner = {"another learner": uploaded.stranger, "no key": None}.get(caller, uploaded.owner)
    course_id = OTHER_COURSE if caller == "the owner in another course" else COURSE

    found = await _search(sut, learner, course_id, EVERYTHING)

    hits = _hits(found)
    assert hits, f"the search of {caller} returned no hit at all, so it shows nothing: {found.body_text[:300]}"
    leaked = _from_the_upload(hits, uploaded)
    assert leaked == [], f"the search of {caller} returned passages of the upload: {leaked}"


@pytest.mark.parametrize("caller", ["another learner", "no key"])
@pytest.mark.covers("US-023", "AC-3")
async def test_a_question_about_another_learners_upload_is_declined_without_passages(
    sut: SutTransport, uploaded: Uploaded, caller: str
) -> None:
    """Checks that the question only the upload can answer, asked by another learner or without a key, is declined
    because no passage is close enough, and cites nothing.

    A pass says the upload did not reach the passages an answer is written from. A failure says the answer step
    got a passage it should not have: an answer, a citation, or a model call that the stack could not serve; look
    at which learner the question was searched for.

    Worth having because an answer is a second way out for a passage: a leak here would put another learner's
    text into the model's answer. The decline happens before the model is called, so the check costs nothing.
    """
    learner = uploaded.stranger if caller == "another learner" else None
    body: dict[str, JsonValue] = {"course_id": COURSE, "question": QUESTION}

    asked = await sut.request("POST", "/v1/ask", json=body, headers=learner.headers if learner else None)

    assert asked.status_code == 200, f"the question of {caller} answered {asked.status_code}: {asked.body_text[:300]}"
    answer = cast(dict[str, JsonValue], asked.body_json)
    assert (answer["abstain_reason"], answer["citations"]) == ("no_passages", []), (
        f"the question of {caller} was not declined for lack of passages: "
        f"reason {answer['abstain_reason']}, citations {answer['citations']}"
    )


@pytest.mark.covers("US-023", "AC-3", "AC-13")
async def test_no_trace_holds_the_text_or_the_name_of_an_upload(
    sut: SutTransport, traces: TraceReader, uploaded: Uploaded
) -> None:
    """Checks the traces of three requests as the trace store holds them: the upload itself, the owner's search
    and another learner's search. None may hold the upload's text or its file name anywhere, and the search span
    of the other learner may not name a passage of the upload.

    A pass says that neither the app's own spans nor the spans its libraries write (database queries, calls to
    the embedding server) carry a learner's document. A failure names the request whose trace holds it: look at
    the attributes of the upload span and at what the database and HTTP instrumentation record.

    Worth having because traces are kept and read outside the learner's request, by other people than the
    learner; the app's unit test sees only the app's own spans, the spans of the libraries exist only here.
    """
    owner_search = await _search(sut, uploaded.owner, COURSE, EVERYTHING)
    stranger_search = await _search(sut, uploaded.stranger, COURSE, EVERYTHING)
    exchanges = {
        "upload": uploaded.exchange,
        "owner's search": owner_search,
        "another learner's search": stranger_search,
    }

    for request, exchange in exchanges.items():
        trace_id = trace_id_from(exchange.headers)
        assert trace_id is not None, f"the response of the {request} names no trace: {exchange.headers}"
        trace = await traces.fetch(trace_id)
        held = [word for word in (MARKER, uploads.FILE_NAME) if word in trace.raw]
        assert held == [], f"the trace of the {request} holds {held} of the upload"
        if request == "another learner's search":
            named = [
                str(chunk_id)
                for span in trace.named("search")
                for chunk_id in cast(list[JsonValue], span.attributes.get("search.hit_ids", []))
                if chunk_id in uploaded.chunk_ids
            ]
            assert named == [], f"the search span of another learner names passages of the upload: {named}"


@pytest.mark.covers("US-023", "AC-5")
async def test_another_learners_key_neither_reads_nor_deletes_an_upload(sut: SutTransport, uploaded: Uploaded) -> None:
    """Checks that another learner who knows the upload's id gets 404 for reading it and for deleting it, and that
    the owner still reads it afterwards.

    A pass says the upload is looked up by its owner and its id together on the real store. A failure names the
    method that let the other learner in, or says the upload is gone: look at the conditions of the read and the
    delete statements.

    Worth having because an id is not a secret (it is in the owner's replies and links); the app's own tests check
    the statement and the status mapping apart, only here do the real key, endpoint and store meet.
    """
    path = f"/v1/uploads/{uploaded.upload_id}"

    read = await sut.request("GET", path, headers=uploaded.stranger.headers)
    deleted = await sut.request("DELETE", path, headers=uploaded.stranger.headers)
    kept = await sut.request("GET", path, headers=uploaded.owner.headers)

    assert (read.status_code, deleted.status_code) == (404, 404), (
        f"another learner's read answered {read.status_code} and delete {deleted.status_code}, expected 404 for both"
    )
    assert kept.status_code == 200, f"the owner's upload answers {kept.status_code} after another learner's delete"


@pytest.mark.covers("US-023", "AC-6")
async def test_a_deleted_upload_is_found_by_nobody_and_leaves_no_rows(
    sut: SutTransport, corpus: CorpusReader, uploaded: Uploaded
) -> None:
    """Checks that after the owner deletes the upload, the owner's own search returns none of its passages, and
    the database holds no document, chunk or vector of it.

    A pass says a delete removes everything a search could find. A failure says what stayed: a hit, or rows in a
    named table; look at the delete statement and at the foreign keys that should remove chunks and vectors.

    Worth having because a delete that answers 204 and leaves the passages searchable is silent, and a learner
    who removed a file expects it to be gone; the rows are read directly because no endpoint shows them.
    """
    stored = corpus.upload_rows(uploaded.upload_id)
    assert all(stored.values()), (
        f"the upload is not fully stored before the delete, so the check shows nothing: {stored}"
    )

    deleted = await sut.request("DELETE", f"/v1/uploads/{uploaded.upload_id}", headers=uploaded.owner.headers)

    assert deleted.status_code == 204, f"the owner's delete answered {deleted.status_code}: {deleted.body_text[:300]}"
    found = _from_the_upload(_hits(await _search(sut, uploaded.owner, COURSE, EVERYTHING)), uploaded)
    assert found == [], f"the owner's search still returns passages of the deleted upload: {found}"
    left = corpus.upload_rows(uploaded.upload_id)
    assert left == {"documents": 0, "chunks": 0, "vectors": 0}, f"the deleted upload left rows: {left}"


async def test_the_cleanup_removes_a_test_upload_with_its_learner(
    sut: SutTransport, settings: HarnessSettings, stack: StackSettings
) -> None:
    """Checks the harness's own cleanup: a learner uploads the test file and is not removed by the test; the
    cleanup then has to find the upload by its file name and remove its learner through the app.

    A pass says an interrupted run cannot leave uploads behind that the cleanup command would miss. A failure
    says the cleanup found nothing or removed nothing: look at how test uploads are named and found.

    Worth having because a leftover upload is searched by its owner only, so nothing else would ever show it,
    while it keeps counting in the reads the harness makes of a course's stored chunks.
    """
    uploads.remove_all(settings, stack)
    with ExamClient(settings, stack.admin_api_key.get_secret_value()) as client:
        learner = client.register_learner()
    exchange = await _upload(sut, learner)
    assert exchange.status_code == 201, f"the upload answered {exchange.status_code}: {exchange.body_text[:300]}"
    assert len(uploads.leftovers(settings, stack)) == 1, "the test upload is not found by its file name"

    removed = uploads.remove_all(settings, stack)

    assert removed == 1, f"the cleanup reports {removed} removed uploads, one was stored"
    left = uploads.leftovers(settings, stack)
    assert left == [], f"the cleanup left test uploads: {left}"


def _reply(exchange: Observation) -> dict[str, JsonValue]:
    """Return the body of an upload's reply as a mapping."""
    return cast(dict[str, JsonValue], exchange.body_json)


@pytest.mark.covers("US-023", "AC-10")
async def test_a_scanned_page_is_read_with_ocr_and_found_by_its_owners_search(
    sut: SutTransport, two_learners: tuple[Learner, Learner]
) -> None:
    """A learner uploads the notes as a scan: a page that is only a picture, without any text layer. Expects the
    reply to name page 1 as read by OCR, and the owner's usual search for the question to return a passage of the
    upload from that page first.

    A pass says that the app's image really holds a working OCR tool, that the app sends a page without text to it,
    and that the text it reads is embedded and found like typed text. A failure before the search says OCR did not
    run or read nothing (look at the reply and the app's log); a failure at the search says the OCR text is too
    poor to be found or was not stored.

    Worth having because the app's own tests replace the OCR tool by a fake: only here does a real scan go through
    the real OCRmyPDF and Tesseract, and the precondition on the reply makes sure the search did not find the
    passage some other way.
    """
    owner, _stranger = two_learners

    exchange = await _upload(sut, owner, uploads.scan_pdf([NOTES]))

    assert exchange.status_code == 201, f"the scan's upload answered {exchange.status_code}: {exchange.body_text[:300]}"
    assert _reply(exchange)["ocr_pages"] == [1], f"page 1 was not read by OCR: {exchange.body_text[:300]}"
    hits = _hits(await _search(sut, owner, COURSE))
    first = (hits[0]["origin"], hits[0]["page_start"]) if hits else None
    assert first == ("upload", 1), f"the owner's first hit is {first}, expected the scan's page 1: {hits[:1]}"


@pytest.mark.covers("US-023", "AC-11")
async def test_a_scanned_page_ocr_cannot_read_is_named_and_the_upload_is_partial(
    sut: SutTransport, two_learners: tuple[Learner, Learner]
) -> None:
    """A learner uploads a scan of two pages: the notes, then a blank page. Expects 201 with the status "partial",
    page 1 read by OCR and page 2 named as a page without text.

    A pass says the app checks every page it sent to OCR and tells the learner which one gave nothing. A failure
    with page 2 missing from the list says a page OCR returned empty was counted as read; with page 2 among the
    OCR pages, that an empty OCR result was taken for text.

    Worth having because the OCR tool itself reports a page it could not read only in its log and returns it empty;
    on the real tool only the app's own check can name it.
    """
    owner, _stranger = two_learners

    exchange = await _upload(sut, owner, uploads.scan_pdf([NOTES, ""]))

    reply = _reply(exchange)
    found = (exchange.status_code, reply.get("status"), reply.get("ocr_pages"), reply.get("pages_without_text"))
    assert found == (201, "partial", [1], [2]), (
        f"(status code, status, OCR pages, pages without text) were {found}: {exchange.body_text[:300]}"
    )


@pytest.mark.covers("US-023", "AC-12")
async def test_an_upload_of_a_scan_without_the_ocr_program_is_an_error_that_stores_nothing(
    sut: SutTransport, two_learners: tuple[Learner, Learner], ocr_program_missing: None
) -> None:
    """Takes the OCR program out of the running app's container, as an image built without it would be, and lets
    a learner upload a scan. Expects readiness to name OCR as unavailable, the upload to answer 503 with the code
    "ocr_unavailable", and the learner to have no upload afterwards.

    A pass says that a missing OCR tool is seen by readiness and turns into a typed error with nothing stored. A
    failure at readiness says the image could lose OCR without any probe noticing; at the upload, that the failure
    was answered as "no text found", stored as an empty upload, or not typed.

    Worth having because the app's own tests play the missing tool with a fake; only here does the real OCRmyPDF
    meet a missing Tesseract, which is how a broken image shows itself.
    """
    owner, _stranger = two_learners
    ready = await sut.request("GET", "/ready")
    checks = cast(dict[str, JsonValue], _reply(ready).get("checks", {}))
    assert checks.get("ocr") == "unavailable", f"readiness does not see the missing OCR program: {ready.body_text}"

    exchange = await _upload(sut, owner, uploads.scan_pdf([NOTES]))

    error = cast(dict[str, JsonValue], _reply(exchange).get("error", {}))
    found = (exchange.status_code, error.get("code"))
    assert found == (503, "ocr_unavailable"), f"the upload answered {found}: {exchange.body_text[:300]}"
    listed = await sut.request("GET", "/v1/uploads", headers=owner.headers)
    assert _reply(listed).get("uploads") == [], f"the failed upload left an upload: {listed.body_text[:300]}"
