"""Tests of the relation "a text PDF and its scan": reading an upload's text back from its passages, the error rate
of OCR, naming and counting the passages of three searches, and what the run asks and refuses."""

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from pydantic import JsonValue, ValidationError

from evalharness.corpus_db import CorpusReader
from evalharness.datasets.scan_set import ScanSet
from evalharness.evaluation import scan_run
from evalharness.evaluation.scan_run import ANSWERED, Uploaded, answer_all, not_through_ocr, questions_of
from evalharness.exam_client import Learner
from evalharness.judge.answer import AnswerCase
from evalharness.judge.explanation import Verdict
from evalharness.judge.rubric import Dimension, Rubric
from evalharness.observation import Observation
from evalharness.relations.scan import (
    QuestionSearch,
    cer_summary,
    found_gold,
    hit_key,
    joined_text,
    page_reading,
    search_summary,
)
from evalharness.transport import SutTransport

LINE = "A short line of the notes."
PAGE = "Notes\nThe oven opens at 04:40."
QUESTION = {"id": "N01", "question": "When does the oven open?", "page": 1}
RUBRIC = Rubric(
    version="test_v1",
    instructions="Check the answer.",
    dimensions=(Dimension(id="supported", question="Is it supported?", yes="It is.", no="It is not."),),
)


def test_text_two_passages_share_is_read_back_once() -> None:
    """Two passages where the second starts with the last words of the first, as the app cuts with an overlap.
    Expects the shared words once. Catches a read-back that keeps the overlap twice, which would count the repeated
    words as text OCR added and make the run refuse a correct text version."""
    original = "first words of the page then the shared words and the rest"
    first, second = "first words of the page then the shared words", "then the shared words and the rest"

    assert joined_text([first, second], max_overlap=30) == original, "the shared words were not kept once"


def test_passages_that_share_nothing_are_joined_by_a_line_break() -> None:
    """Two passages without common text. Expects both whole, with a line break between them. Catches a read-back
    that drops characters where it finds no overlap."""
    joined = joined_text(["alpha beta", "gamma delta"], max_overlap=30)

    assert joined == "alpha beta\ngamma delta", f"passages without overlap were joined as {joined!r}"


def test_a_shared_part_must_start_where_a_word_starts() -> None:
    """The second passage starts with letters that end a word of the first ("at" in "cat") but share no whole
    word. Expects nothing removed. Catches a read-back that cuts letters off a word inside a passage."""
    joined = joined_text(["the cat", "at home"], max_overlap=30)

    assert joined == "the cat\nat home", f"part of a word was taken for an overlap: {joined!r}"


def test_the_error_rate_of_a_page_counts_characters_not_layout() -> None:
    """OCR read one digit wrong, added a dot for a speck, and broke the lines differently. Expects two errors out of
    the characters of the text with whitespace made uniform. Catches whitespace counted as errors and a kind of
    error (a wrong or an added character) left out of the count."""
    reading = page_reading(1, "The oven opens\nat 04:40.", "The  oven. opens at 04:4O.\n", unreadable=False)

    assert (reading.errors, reading.reference_chars) == (2, 24), f"counted {reading}"
    assert reading.differences == (("oven", "oven."), ("04:40.", "04:4O.")), f"shown: {reading.differences}"


def test_a_page_ocr_read_nothing_on_counts_every_character_as_an_error() -> None:
    """OCR read nothing on a page. Expects every character of the page as an error, so the page stays in the
    rate. Catches an unreadable page left out, which would make the document's rate look better."""
    reading = page_reading(2, "Twelve characters", "", unreadable=True)

    assert reading.errors == reading.reference_chars == 17, f"an unreadable page counted {reading}"


def test_the_rate_of_a_document_weighs_pages_by_their_length() -> None:
    """A long page with few errors and a short page with many. Expects all errors over all characters, and the
    short page as the worst. Catches the mean of the page rates, which lets a short page outweigh a long one."""
    long_page = page_reading(1, "a" * 90, "a" * 89 + "b", unreadable=False)
    short_page = page_reading(2, "c" * 10, "d" * 5 + "c" * 5, unreadable=False)

    summary = cer_summary([long_page, short_page])

    assert summary.overall == pytest.approx(6 / 100), f"the document's rate is {summary.overall}"
    assert summary.worst_page == 2, f"the worst page is {summary.worst_page}"
    assert summary.worst == pytest.approx(0.5), f"the worst page's rate is {summary.worst}"


def test_passages_of_two_uploads_at_the_same_place_get_the_same_name() -> None:
    """The text version's and the scan's passages have different ids. Expects the passage at the same place of
    each upload to be named alike, and a course passage by its id. Catches naming by id, which would make no
    passage of the scan ever count as kept."""
    positions = {"text-3": 3, "scan-3": 3}
    text_hit = {"chunk_id": "text-3", "origin": "upload"}
    scan_hit = {"chunk_id": "scan-3", "origin": "upload"}
    course_hit = {"chunk_id": "course-7", "origin": "course"}

    names = (hit_key(text_hit, positions), hit_key(scan_hit, positions), hit_key(course_hit, positions))

    assert names == ("upload:3", "upload:3", "course-7"), f"passages were named {names}"


def test_a_passage_of_an_upload_the_run_did_not_make_is_refused() -> None:
    """A search returned an upload passage whose id is not among the run's uploads. Expects an error. Catches a
    leftover upload of another run silently counted as one of the compared documents."""
    with pytest.raises(ValueError, match="upload the run did not make"):
        hit_key({"chunk_id": "stray", "origin": "upload"}, {})


def test_the_answer_is_found_only_on_its_page_and_in_an_upload_passage() -> None:
    """Hits: a course passage on the answer page, then an upload passage on another page, then one spanning pages
    2 to 3. Expects found for answer page 3 and not for page 1. Catches a course passage counted as the upload's,
    and a passage that spans the answer page not counted."""
    hits: list[Mapping[str, object]] = [
        {"origin": "course", "page_start": 1, "page_end": 1},
        {"origin": "upload", "page_start": 4, "page_end": 4},
        {"origin": "upload", "page_start": 2, "page_end": 3},
    ]

    assert found_gold(hits, frozenset({3})), "the passage spanning the answer page was not counted"
    assert not found_gold(hits, frozenset({1})), "a course passage was counted as the upload's"


def test_the_answer_is_looked_for_in_the_first_five_passages_only() -> None:
    """The upload's passage on the answer page is the sixth hit. Expects not found. Catches a count over every hit
    returned, which would hide a scan that pushes the answer down."""
    hits: list[Mapping[str, object]] = [{"origin": "course", "page_start": 9, "page_end": 9}] * 5
    hits.append({"origin": "upload", "page_start": 1, "page_end": 1})

    assert not found_gold(hits, frozenset({1})), "a passage after the first five was counted"


def _question(case: str, found_scan: bool, shared_scan: int) -> QuestionSearch:
    """Return a question whose text version and control found the answer and share all five passages."""
    return QuestionSearch(
        case=case, found_text=True, found_control=True, found_scan=found_scan, shared_control=5, shared_scan=shared_scan
    )


def test_a_scan_that_loses_most_answers_violates_the_relation() -> None:
    """In 8 of 10 questions the scan loses the answer and keeps only 3 of 5 passages. Expects both relations
    violated. Catches a summary that compares the scan with itself or reads a drop as a gain."""
    questions = [_question(f"Q{n}", found_scan=n < 2, shared_scan=5 if n < 2 else 3) for n in range(10)]

    summary = search_summary(questions, min_meaningful_change=0.10)

    assert (summary.recall_scan, summary.kept_scan) == (2, 2), f"counted {summary}"
    assert (summary.recall_verdict, summary.kept_verdict) == ("violated", "violated"), f"judged {summary}"


def test_four_of_five_shared_passages_keep_the_first_passages() -> None:
    """Every question shares exactly 4 of 5 passages with the text version. Expects the relation to hold. Catches
    a rule stricter than written, which would fail a scan for the passage that moves for most questions anyway."""
    summary = search_summary([_question(f"Q{n}", True, 4) for n in range(10)], min_meaningful_change=0.10)

    assert (summary.kept_scan, summary.kept_verdict) == (10, "holds"), f"judged {summary}"


def test_a_question_with_a_failed_search_is_left_out() -> None:
    """One question's scan search failed. Expects it counted apart and the others judged. Catches a failed search
    counted as a lost answer, which would blame OCR for a broken request."""
    failed = QuestionSearch(
        case="Q9", found_text=True, found_control=True, found_scan=None, shared_control=5, shared_scan=None
    )

    summary = search_summary([_question("Q1", True, 5), failed], min_meaningful_change=0.10)

    assert (summary.questions, summary.complete, summary.recall_scan) == (2, 1, 1), f"counted {summary}"


def test_a_scan_page_read_from_a_text_layer_is_named() -> None:
    """The app read page 2 of a three-page scan by OCR, named page 3 as without text, and read page 1 from a text
    layer. Expects page 1 named. Catches a scan with a hidden text layer passing as one read by OCR."""
    reply = Uploaded(upload_id="u", page_count=3, ocr_pages=(2,), pages_without_text=(3,), ocr_engine="ocr 1")

    assert not_through_ocr(reply) == [1], f"named {not_through_ocr(reply)}"


def test_a_written_line_too_wide_for_a_scanned_page_is_refused() -> None:
    """A written page with one very long line. Expects the definition refused. Catches a line the scan would cut
    off, counted as text OCR failed to read."""
    with pytest.raises(ValidationError, match="wider than a scanned page"):
        ScanSet(version="v1", course_id="c", pages=(LINE * 10,), questions=(QUESTION,))  # type: ignore[arg-type]


def test_a_definition_with_both_kinds_of_document_is_refused() -> None:
    """Written pages and a course source in one definition. Expects it refused. Catches a run that silently
    measures one of the two documents."""
    source = {"file": "f.pdf", "pages": [1], "qa_set": "qa.toml"}
    with pytest.raises(ValidationError, match="either written pages or a course source"):
        ScanSet(version="v1", course_id="c", pages=(PAGE,), questions=(QUESTION,), source=source)  # type: ignore[arg-type]


def test_a_question_about_a_page_the_document_lacks_is_refused() -> None:
    """A question names page 2 of a one-page document. Expects it refused. Catches a question whose answer can
    never be found, which would lower recall of every version alike and hide nothing but cost a question."""
    with pytest.raises(ValidationError, match="names page 2"):
        ScanSet(version="v1", course_id="c", pages=(PAGE,), questions=({**QUESTION, "page": 2},))  # type: ignore[arg-type]


class _Sections:
    """Stands in for the database: the pages of the course file each section's stored passages come from."""

    def section_pages(self, course_id: str, source_file: str) -> dict[str, set[int]]:
        """Return a section on pages 40-41 and one on page 12."""
        return {"4.2.1": {40, 41}, "1.1": {12}}


def test_course_pages_are_renumbered_as_they_stand_in_the_upload(tmp_path: Path) -> None:
    """Pages 39-41 of a course file are uploaded; one question's section is on pages 40-41, another's on page 12.
    Expects the first question with pages 2 and 3 of the upload and the second left out. Catches the file's page
    numbers used for the upload, which would make every answer page wrong and recall zero."""
    qa = tmp_path / "qa.toml"
    qa.write_text(
        'course_id = "c"\n[targets]\nanswered_min = 0.5\ngold_cited_min = 0.5\n'
        "unsupported_answers_max = 1\n"
        '[[cases]]\nid = "A"\nquestion = "On 40?"\ngold_section = "4.2.1"\n'
        '[[cases]]\nid = "B"\nquestion = "On 12?"\ngold_section = "1.1"\n'
        '[[cases]]\nid = "C"\nquestion = "Not in the course?"\n',
        encoding="utf-8",
    )
    definition = ScanSet.model_validate(
        {"version": "v1", "course_id": "c", "source": {"file": "f.pdf", "pages": [39, 40, 41], "qa_set": str(qa)}}
    )

    chosen = questions_of(definition, cast(CorpusReader, _Sections()))

    assert [(q.id, sorted(q.pages)) for q in chosen] == [("A", [2, 3])], f"chose {chosen}"


class _Sut:
    """Stands in for the app: answers every ask, or declines the asks of the scan's learner."""

    def __init__(self, declined_for: str | None = None) -> None:
        """Keep whose asks are declined, and remember every request id suffix sent."""
        self.suffixes: list[str] = []
        self._declined_for = declined_for

    async def request(
        self, method: str, path: str, *, json: JsonValue, headers: Mapping[str, str], request_id_suffix: str,
        timeout_s: float,
    ) -> Observation:  # fmt: skip
        """Record the suffix and answer like the app's ask endpoint."""
        self.suffixes.append(request_id_suffix)
        declined = headers.get("who") == self._declined_for
        body: dict[str, JsonValue] = {"answer": "At 04:40.", "abstain_reason": "no_passages" if declined else None}
        return Observation(
            request_id="r" + request_id_suffix, method=method, url=path, elapsed_s=0.1, status_code=200, headers={},
            body_text="", body_json=body, transport_error=None,
        )  # fmt: skip


def _learners() -> dict[str, Learner]:
    """Return the three learners of the compared uploads, told apart by a header the fake app reads."""
    return {arm: Learner(learner_id=arm, headers={"who": arm}) for arm in ("text", "control", "scan")}


def _yes(rubric: Rubric, case: AnswerCase, *, model: str, proxy_url: str, request_id: str) -> dict[str, Verdict]:
    """Stand in for the judge: every check passes."""
    return {"supported": Verdict(reasoning="Fine.", verdict=True)}


async def test_every_upload_gets_its_own_model_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """One question asked as the three learners. Expects the text version unmarked, the control marked as the
    second repetition and the scan as the third. Catches a control served from the text version's recorded answer,
    which would make the control look perfectly stable and any change of the scan look like a violation."""
    monkeypatch.setattr(scan_run, "judge_case", _yes)
    sut = _Sut()
    definition = ScanSet(version="v1", course_id="c", pages=(PAGE,), questions=(QUESTION,))  # type: ignore[arg-type]
    question = scan_run.Question("N01", "When?", frozenset({1}))
    shown = {("N01", arm): ("P",) for arm in ("text", "control", "scan")}

    await answer_all(cast(SutTransport, sut), definition, _learners(), [question], shown, RUBRIC, "m", "u")

    assert sut.suffixes == ["-scan-v1-N01", "-scan-v1-N01.rep2", "-scan-v1-N01.rep3"], f"sent {sut.suffixes}"


async def test_an_answer_declined_after_the_scan_is_a_changed_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """The app answers the text version and the control but declines for the scan. Expects the scan's result
    "answered: no" with every judged check no. Catches a declined answer left out as missing, which would hide the
    worst change a scan can make."""
    monkeypatch.setattr(scan_run, "judge_case", _yes)
    definition = ScanSet(version="v1", course_id="c", pages=(PAGE,), questions=(QUESTION,))  # type: ignore[arg-type]
    question = scan_run.Question("N01", "When?", frozenset({1}))
    shown = {("N01", arm): ("P",) for arm in ("text", "control", "scan")}

    [outcome], _lines = await answer_all(
        cast(SutTransport, _Sut(declined_for="scan")), definition, _learners(), [question], shown, RUBRIC, "m", "u"
    )

    assert outcome.base == {ANSWERED: True, "supported": True}, f"the text version gave {outcome.base}"
    assert outcome.transformed == {ANSWERED: False, "supported": False}, f"the scan gave {outcome.transformed}"
