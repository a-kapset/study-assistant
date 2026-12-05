"""The relation "a text PDF and its scan": the same document uploaded with its text layer and as pictures of its
pages, read by OCR, should serve search and answers alike.

The scan is a change that keeps the content, so the expectation is invariance: a question finds the passage that
answers it in both versions, the first five passages stay mostly the same, and the answers get the same verdicts.
Search does not vary between two identical uploads, but the app's model and the judge do, so every number is
compared with a control: the text version uploaded a second time, by another learner.

Next to the relation, the text OCR read is measured against the text the text version gave: the character error
rate (CER), per page and over the document. A page OCR read nothing on stays in the count with all its characters
missing.
"""

from collections.abc import Mapping, Sequence

import jiwer
from pydantic import BaseModel, ConfigDict

from evalharness.relations.judged_form import drop_verdict
from evalharness.relations.paraphrase import RelationVerdict
from evalharness.stats.paired import Change, paired_change

# How many places where OCR's text differs are kept per page, for a reader to see what kind of errors they are.
MAX_DIFFERENCES = 12
# The number of first passages compared, and how many of them two searches must share for a question to keep its
# first passages; written before the first run.
TOP_K = 5
MIN_SHARED = 4


class _Strict(BaseModel):
    """Base for the results: an unknown key is an error, and a result never changes after it is made."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PageReading(_Strict):
    """How OCR read one page, against the text the text version of the page gave."""

    page: int
    # Characters of the text version, after whitespace is made uniform.
    reference_chars: int
    # Characters OCR substituted, dropped or added, by the shortest edit from the text version to OCR's text.
    errors: int
    # The app named the page as one without text after OCR.
    unreadable: bool
    # The first places where the two texts differ, as (text version, OCR's text): shows whether the errors are
    # misread characters or text read in another order, which the rate alone cannot tell.
    differences: tuple[tuple[str, str], ...]


class CerSummary(_Strict):
    """The character error rate over all pages of a document, and its worst page."""

    pages: tuple[PageReading, ...]
    overall: float
    worst_page: int
    worst: float


class QuestionSearch(_Strict):
    """What the searches of one question found in the three uploads: the text version, the text version uploaded
    again (the control), and the scan. None where a search failed."""

    case: str
    # Whether the first five passages hold a passage of the upload from a page that answers the question; searched
    # as a learner searches, with the app's own number of passages and lowest score.
    found_text: bool | None
    found_control: bool | None
    found_scan: bool | None
    # How many of the first five passages the control and the scan share with the text version; searched with
    # no lowest score, so both lists are five long.
    shared_control: int | None
    shared_scan: int | None


class SearchSummary(_Strict):
    """The numbers of the two search relations and their verdicts."""

    questions: int
    # Questions whose every search ran; only they are counted below.
    complete: int
    recall_text: int
    recall_control: int
    recall_scan: int
    kept_control: int
    kept_scan: int
    # The change from the control to the scan, question by question, and its 95 % interval; None when no question
    # has every result.
    recall_change: Change | None
    kept_change: Change | None
    recall_verdict: RelationVerdict | None
    kept_verdict: RelationVerdict | None


def joined_text(chunks: Sequence[str], max_overlap: int) -> str:
    """Return the text of a document from its chunks in order, with the text consecutive chunks share kept once.

    The app cuts a document into chunks that may repeat up to ``max_overlap`` characters of the chunk before; the
    repeated part ends the earlier chunk and starts the next one, and it starts where a word starts. The longest such
    part is taken; chunks that share nothing are joined by a line break.
    """
    if not chunks:
        return ""
    text = chunks[0]
    for chunk in chunks[1:]:
        shared = 0
        for length in range(min(max_overlap, len(text), len(chunk)), 0, -1):
            start = len(text) - length
            if text.endswith(chunk[:length]) and (start == 0 or text[start - 1].isspace()):
                shared = length
                break
        text = text + chunk[shared:] if shared else text + "\n" + chunk
    return text


def normalised(text: str) -> str:
    """Return ``text`` with every run of whitespace made one space and none at either end.

    Line breaks and spacing depend on how a page was laid out and cut, not on what it says; letters, digits,
    punctuation and letter case all count.
    """
    return " ".join(text.split())


def page_reading(page: int, reference: str, read: str, unreadable: bool) -> PageReading:
    """Compare the text OCR read on a page with the text of its text version, both made uniform in whitespace, and
    keep the first places where they differ."""
    expected, found = normalised(reference), normalised(read)
    if not expected:
        raise ValueError(f"page {page} has no text in its text version, so OCR on it cannot be measured")
    measured = jiwer.process_characters(expected, found)
    errors = measured.substitutions + measured.deletions + measured.insertions
    # Shown word by word: a line read in another place then shows as whole words gone and come, not as scraps.
    words = jiwer.process_words(expected, found)
    said, read_words = words.references[0], words.hypotheses[0]
    differences = tuple(
        (
            " ".join(said[chunk.ref_start_idx : chunk.ref_end_idx]),
            " ".join(read_words[chunk.hyp_start_idx : chunk.hyp_end_idx]),
        )
        for chunk in words.alignments[0]
        if chunk.type != "equal"
    )
    return PageReading(
        page=page,
        reference_chars=len(expected),
        errors=errors,
        unreadable=unreadable,
        differences=differences[:MAX_DIFFERENCES],
    )


def cer_summary(pages: Sequence[PageReading]) -> CerSummary:
    """Return the error rate over all pages (all errors over all characters, so a long page weighs more) and the
    page with the highest rate; an empty document is an error, never a result."""
    if not pages:
        raise ValueError("no page was read, so there is no error rate")
    rates = {reading.page: reading.errors / reading.reference_chars for reading in pages}
    worst_page = max(rates, key=lambda page: rates[page])
    overall = sum(reading.errors for reading in pages) / sum(reading.reference_chars for reading in pages)
    return CerSummary(pages=tuple(pages), overall=overall, worst_page=worst_page, worst=rates[worst_page])


def hit_key(hit: Mapping[str, object], positions: Mapping[str, int]) -> str:
    """Name a passage of a search so that the same passage of the text version and of the scan get the same name.

    A course passage is named by its id, which is the same for every learner. A passage of an upload gets an id of
    its own in every upload, so it is named by its place in its upload: the n-th passage of the text version and
    the n-th passage of the scan cover the same part of the document as long as OCR read the text alike.
    """
    chunk_id = str(hit["chunk_id"])
    if hit["origin"] != "upload":
        return chunk_id
    if chunk_id not in positions:
        raise ValueError(f"the passage {chunk_id} is from an upload the run did not make")
    return f"upload:{positions[chunk_id]}"


def found_gold(hits: Sequence[Mapping[str, object]], gold_pages: frozenset[int]) -> bool:
    """Return whether a passage of the learner's upload among the first five hits comes from a page that answers
    the question."""
    for hit in hits[:TOP_K]:
        if hit["origin"] != "upload":
            continue
        first, last = int(str(hit["page_start"])), int(str(hit["page_end"]))
        if gold_pages & set(range(first, last + 1)):
            return True
    return False


def shared(first: Sequence[str], second: Sequence[str]) -> int:
    """Count the passages two searches both have among their first five, in any order: the answer step reads all
    of them, so their order does not change what it is given."""
    return len(set(first[:TOP_K]) & set(second[:TOP_K]))


def search_summary(questions: Sequence[QuestionSearch], min_meaningful_change: float) -> SearchSummary:
    """Count what the searches found and judge both relations against the control.

    Recall kept: the share of questions whose first five passages hold their answer, from the control to the scan.
    First passages kept: the share of questions whose first five passages share at least ``MIN_SHARED`` with the
    text version, from the control to the scan. Both are judged by the rule of ``drop_verdict``. A question with a
    failed search is counted apart and left out.
    """
    if not questions:
        raise ValueError("cannot summarise an empty group of questions")
    complete = [
        q
        for q in questions
        if None not in (q.found_text, q.found_control, q.found_scan, q.shared_control, q.shared_scan)
    ]
    recall_change = _change([q.found_control is True for q in complete], [q.found_scan is True for q in complete])
    kept_before = [(q.shared_control or 0) >= MIN_SHARED for q in complete]
    kept_after = [(q.shared_scan or 0) >= MIN_SHARED for q in complete]
    kept_change = _change(kept_before, kept_after)
    return SearchSummary(
        questions=len(questions),
        complete=len(complete),
        recall_text=sum(q.found_text is True for q in complete),
        recall_control=sum(q.found_control is True for q in complete),
        recall_scan=sum(q.found_scan is True for q in complete),
        kept_control=sum(kept_before),
        kept_scan=sum(kept_after),
        recall_change=recall_change,
        kept_change=kept_change,
        recall_verdict=drop_verdict(recall_change, min_meaningful_change),
        kept_verdict=drop_verdict(kept_change, min_meaningful_change),
    )


def _change(before: Sequence[bool], after: Sequence[bool]) -> Change | None:
    """Return the change of a share from ``before`` to ``after``, question by question; None for no question."""
    if not before:
        return None
    return paired_change([float(x) for x in before], [float(x) for x in after])
