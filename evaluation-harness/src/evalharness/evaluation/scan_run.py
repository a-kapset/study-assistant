"""Runs the relation "a text PDF and its scan" on the stack: the same document is uploaded with its text layer and
as pictures of its pages, and search, answers and the text OCR read are compared.

Four learners are registered for the run and removed after it, with their uploads:

- "text" uploads the text version, "control" uploads the same file again, "scan" uploads the scan. Every question is
  searched by the three of them; with a rubric, each also asks it and the judge reads the answer;
- "pages" uploads every page alone, once as text and once as a scan, so the text OCR read on a page can be put next
  to the text the text version gave for it; the app cuts an upload into passages that cross pages, so a whole
  document does not show what came from which page.

The text an upload gave is read back from the app's database: its passages in order, with the text two passages
share kept once. For written pages this read-back is first proven exact on the text version, so an error of the
read-back can never be counted as an error of OCR.

The run refuses a text version that needed OCR and a scan with a page that did not go through OCR: either way it
would not compare a text layer with OCR.

Usage, from evaluation-harness/, on a stack with the LLM proxy (with a rubric, new model calls are paid):
    python -m evalharness.evaluation.scan_run datasets/<course>/<definition>.toml
"""

import argparse
import asyncio
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from pydantic import BaseModel, ConfigDict, JsonValue

from evalharness.corpus_db import CorpusReader
from evalharness.datasets.qa_set import load_qa_set
from evalharness.datasets.scan_set import ScanSet, load_scan_set
from evalharness.exam_client import ExamClient, Learner
from evalharness.judge.answer import AnswerCase
from evalharness.judge.explanation import JudgeFailed, Verdict
from evalharness.judge.form_relations import JudgeUsed
from evalharness.judge.record import JudgeNotLocked, JudgeRecord, locked_judge
from evalharness.judge.rubric import Rubric, load_rubric
from evalharness.judge.subject import judge_case
from evalharness.proxy.keys import repetition_suffix
from evalharness.proxy.ledger import read_ledger
from evalharness.relations.judged_form import FormOutcome, FormSummary, form_verdict, kept, kept_change, summarise
from evalharness.relations.paraphrase import RelationVerdict
from evalharness.relations.scan import (
    MIN_SHARED,
    TOP_K,
    CerSummary,
    PageReading,
    QuestionSearch,
    SearchSummary,
    cer_summary,
    found_gold,
    hit_key,
    joined_text,
    normalised,
    page_reading,
    search_summary,
    shared,
)
from evalharness.settings import HarnessSettings, StackSettings, load_stack_settings
from evalharness.stats.intervals import share_interval
from evalharness.stats.paired import Change
from evalharness.testdata import uploads
from evalharness.transport import SutTransport

# The smallest drop of a share worth acting on, as for the other relations judged against a control; written
# before the first run.
MIN_MEANINGFUL_CHANGE = 0.10
# Whether the app answered at all; checked next to the judge's checks, so an answer declined after the scan counts
# as a changed result. A declined answer passes none of the judge's checks.
ANSWERED = "answered"
_OUT_ROOT = Path("runs/scan")
_RECORDS = Path("judges")
# Longest wait for one answer; a new one calls the app's model.
_ASK_TIMEOUT_S = 120.0
# Longest part of a page quoted in the report.
_QUOTE_CHARS = 60
# Time an upload needs besides OCR: reading the file, cutting it into passages and embedding them.
_UPLOAD_MARGIN_S = 60.0
# The three uploads compared, in the order of their repetition mark: each gets its own model calls, so the control
# varies as much as a new call does and an answer to the same prompt is never served from another upload's call.
_ARMS = ("text", "control", "scan")


class RunRefused(Exception):
    """The run cannot start or cannot be trusted; the message says why."""


@dataclass(frozen=True)
class Question:
    """A question of the run and the pages of the uploaded document that answer it, counted from 1."""

    id: str
    text: str
    pages: frozenset[int]


@dataclass(frozen=True)
class Document:
    """The two versions of the document, whole and page by page, and the written text of its pages if it has one."""

    text: bytes
    scan: bytes
    text_pages: tuple[bytes, ...]
    scan_pages: tuple[bytes, ...]
    written: tuple[str, ...] | None


class Uploaded(BaseModel):
    """What the app said about one upload; the reply's other fields are not read."""

    model_config = ConfigDict(extra="ignore", frozen=True)
    upload_id: str
    page_count: int
    ocr_pages: tuple[int, ...]
    pages_without_text: tuple[int, ...]
    ocr_engine: str | None


class AnswerLine(BaseModel):
    """One answer of one upload and the judge's verdicts on it with their reasoning; kept so a changed result can be
    read and put down to OCR or to the judge."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    case: str
    arm: str
    # None when the ask failed; the app's sentence when it declined.
    answer: str | None
    # None when the answer was declined or not judged.
    verdicts: dict[str, Verdict] | None


class ScanRun(BaseModel):
    """The record of one run: what was compared, every question's results, and the verdicts."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: str
    course_id: str
    at: datetime
    # The app's commit and the OCR tools that read the scan, as the app reports them.
    app_commit: str
    ocr_engine: str | None
    pages: int
    # Pages of the scan OCR read nothing on; they stay in every count.
    unreadable_pages: tuple[int, ...]
    top_k: int
    min_shared: int
    min_meaningful_change: float
    cer: CerSummary
    search: SearchSummary
    questions: tuple[QuestionSearch, ...]
    # With a rubric: the judge, the outcome of every question and the verdict.
    judge: JudgeUsed | None
    checks: tuple[str, ...]
    answers: tuple[FormOutcome, ...]
    answer_lines: tuple[AnswerLine, ...]
    answer_summary: FormSummary | None
    # The change of the share of questions that kept every result, from the control to the scan, and its interval.
    answer_change: Change | None
    answer_verdict: RelationVerdict | None
    # What this run paid the providers; a call answered from a recording costs nothing.
    paid_usd: float


def document_of(definition: ScanSet, settings: HarnessSettings, stack: StackSettings) -> Document:
    """Make the text version and the scan of the definition's document, whole and page by page.

    Written pages are drawn by the harness; pages of a course source are cut from the stack's local course file,
    which must be the course the definition names.
    """
    if definition.source is None:
        pages = definition.pages
        return Document(
            text=uploads.text_pdf(pages),
            scan=uploads.scan_pdf(pages),
            text_pages=tuple(uploads.text_pdf([page]) for page in pages),
            scan_pages=tuple(uploads.scan_pdf([page]) for page in pages),
            written=pages,
        )
    if definition.course_id != stack.local_course_id:
        raise RunRefused(f"the stack's local course is {stack.local_course_id!r}, not {definition.course_id!r}")
    root = settings.stack_env_file.resolve().parent
    file = root / stack.local_course_sources / definition.source.file
    if not file.is_file():
        raise RunRefused(f"{file} is not on this machine")
    source, numbers = file.read_bytes(), definition.source.pages
    return Document(
        text=uploads.pdf_pages(source, numbers),
        scan=uploads.rendered_scan(source, numbers),
        text_pages=tuple(uploads.pdf_pages(source, [number]) for number in numbers),
        scan_pages=tuple(uploads.rendered_scan(source, [number]) for number in numbers),
        written=None,
    )


def questions_of(definition: ScanSet, reader: CorpusReader) -> list[Question]:
    """Return the questions of the run with the pages of the uploaded document that answer them.

    For a course source: the answerable questions of its Q&A set whose answer section has stored passages on the
    chosen pages, those pages renumbered as they stand in the uploaded document.
    """
    if definition.source is None:
        return [Question(q.id, q.question, frozenset({q.page})) for q in definition.questions]
    source = definition.source
    qa = load_qa_set(source.qa_set)
    if qa.course_id != definition.course_id:
        raise RunRefused(f"{source.qa_set} is a set of {qa.course_id!r}, not of {definition.course_id!r}")
    section_pages = reader.section_pages(definition.course_id, source.file)
    if not section_pages:
        raise RunRefused(f"{definition.course_id} has no stored passages of {source.file}: ingest the course first")
    renumbered = {original: number for number, original in enumerate(source.pages, start=1)}
    chosen = []
    for case in qa.cases:
        if case.gold_section is None:
            continue
        pages = frozenset(renumbered[p] for p in section_pages.get(case.gold_section, set()) if p in renumbered)
        if pages:
            chosen.append(Question(case.id, case.question, pages))
    if not chosen:
        raise RunRefused(f"no question of {source.qa_set} is answered on pages {source.pages}")
    return chosen


def not_through_ocr(reply: Uploaded) -> list[int]:
    """Return the pages of a scan that the app read from a text layer: neither read by OCR nor named as without
    text."""
    through = set(reply.ocr_pages) | set(reply.pages_without_text)
    return [page for page in range(1, reply.page_count + 1) if page not in through]


def upload_timeout_s(page_timeout_s: float, pages: int) -> float:
    """Return how long to wait for the upload of a scan of ``pages`` pages: the app gives OCR up to
    ``page_timeout_s`` per page, and a little more for reading, cutting and embedding the text."""
    return page_timeout_s * pages + _UPLOAD_MARGIN_S


async def _upload(
    sut: SutTransport, course_id: str, learner: Learner, data: bytes, scan: bool, timeout_s: float
) -> Uploaded:
    """Upload ``data`` as ``learner`` and return what the app said; refuse a failed upload, a text version that
    needed OCR, and a scan with a page read from a text layer."""
    files = {"file": (uploads.FILE_NAME, data, uploads.PDF_CONTENT_TYPE)}
    path = f"/v1/courses/{course_id}/uploads"
    exchange = await sut.request("POST", path, files=files, headers=learner.headers, timeout_s=timeout_s)
    if exchange.status_code != 201:
        raise RunRefused(f"an upload answered {exchange.status_code}: {exchange.body_text[:300]}")
    reply = Uploaded.model_validate(exchange.body_json)
    if not scan and reply.ocr_pages:
        raise RunRefused(f"the text version needed OCR on pages {list(reply.ocr_pages)}: it has no text layer there")
    if scan and not_through_ocr(reply):
        raise RunRefused(f"pages {not_through_ocr(reply)} of the scan were read from a text layer, not by OCR")
    return reply


def _read_back(reader: CorpusReader, upload: Uploaded, max_overlap: int) -> str:
    """Return the text the app stored for an upload, from its passages in order."""
    return joined_text([text for _, text in reader.upload_chunks(upload.upload_id)], max_overlap)


async def read_pages(
    sut: SutTransport,
    reader: CorpusReader,
    course_id: str,
    learner: Learner,
    document: Document,
    max_overlap: int,
    page_timeout_s: float,
) -> list[PageReading]:
    """Upload every page alone as text and as a scan, and compare the text OCR read with the text version's.

    For written pages the text version's text must read back exactly as written: otherwise the read-back of
    passages, not OCR, would make the errors, and the run is refused.
    """
    readings = []
    for number, (text_page, scan_page) in enumerate(zip(document.text_pages, document.scan_pages, strict=True), 1):
        wait = upload_timeout_s(page_timeout_s, 1)
        as_text = await _upload(sut, course_id, learner, text_page, scan=False, timeout_s=wait)
        as_scan = await _upload(sut, course_id, learner, scan_page, scan=True, timeout_s=wait)
        reference = _read_back(reader, as_text, max_overlap)
        if document.written is not None and normalised(reference) != normalised(document.written[number - 1]):
            raise RunRefused(f"page {number} reads back from the app otherwise than written; OCR cannot be measured")
        read = _read_back(reader, as_scan, max_overlap)
        readings.append(page_reading(number, reference, read, unreadable=1 in as_scan.pages_without_text))
        print(f"  page {number}: {readings[-1].errors} errors in {readings[-1].reference_chars} characters", flush=True)
    return readings


def _hits(body: JsonValue) -> list[dict[str, JsonValue]]:
    """Return the hits of a search reply."""
    return cast(list[dict[str, JsonValue]], cast(dict[str, JsonValue], body)["hits"])


async def search_all(
    sut: SutTransport,
    course_id: str,
    learners: Mapping[str, Learner],
    positions: Mapping[str, int],
    questions: Sequence[Question],
) -> tuple[list[QuestionSearch], dict[tuple[str, str], tuple[str, ...]]]:
    """Search every question as each of the three learners, twice: as a learner searches, for whether the answer
    is found, and with no lowest score, for which first passages are returned. Return the results and the texts
    of the passages each learner's usual search gave, which the app's model is shown when it answers."""
    results, shown = [], {}
    for question in questions:
        found: dict[str, bool | None] = {}
        keys: dict[str, tuple[str, ...] | None] = {}
        for arm in _ARMS:
            body: dict[str, JsonValue] = {"course_id": course_id, "query": question.text}
            usual = await sut.request("POST", "/v1/search", json=body, headers=learners[arm].headers)
            every = await sut.request(
                "POST", "/v1/search", json={**body, "k": TOP_K, "min_score": 0.0}, headers=learners[arm].headers
            )
            if usual.status_code != 200 or every.status_code != 200:
                found[arm], keys[arm] = None, None
                continue
            found[arm] = found_gold(_hits(usual.body_json), question.pages)
            keys[arm] = tuple(hit_key(hit, positions) for hit in _hits(every.body_json))
            shown[question.id, arm] = tuple(str(hit["text"]) for hit in _hits(usual.body_json))
        text, control, scan = keys["text"], keys["control"], keys["scan"]
        results.append(
            QuestionSearch(
                case=question.id,
                found_text=found["text"],
                found_control=found["control"],
                found_scan=found["scan"],
                shared_control=None if text is None or control is None else shared(text, control),
                shared_scan=None if text is None or scan is None else shared(text, scan),
            )
        )
    return results, shown


async def answer_all(
    sut: SutTransport,
    definition: ScanSet,
    learners: Mapping[str, Learner],
    questions: Sequence[Question],
    shown: Mapping[tuple[str, str], tuple[str, ...]],
    rubric: Rubric,
    judge_model: str,
    proxy_url: str,
) -> tuple[list[FormOutcome], list[AnswerLine]]:
    """Ask every question as each of the three learners and have the judge read every answer once; return one
    outcome per question (the text version first, the control, the scan) and every answer with its verdicts.

    A declined answer is a result (answered: no); a failed ask or judge call leaves the result missing.
    """
    checks = [dimension.id for dimension in rubric.dimensions]
    outcomes, lines = [], []
    for question in questions:
        results: dict[str, dict[str, bool] | None] = {}
        for repetition, arm in enumerate(_ARMS, start=1):
            mark = f"-scan-{definition.version}-{question.id}{repetition_suffix(repetition)}"
            body: dict[str, JsonValue] = {"course_id": definition.course_id, "question": question.text}
            asked = await sut.request(
                "POST",
                "/v1/ask",
                json=body,
                headers=learners[arm].headers,
                request_id_suffix=mark,
                timeout_s=_ASK_TIMEOUT_S,
            )
            if asked.status_code != 200:
                results[arm] = None
                lines.append(AnswerLine(case=question.id, arm=arm, answer=None, verdicts=None))
                print(f"  {question.id} {arm}: ask answered {asked.status_code}", flush=True)
                continue
            reply = cast(dict[str, JsonValue], asked.body_json)
            if reply["abstain_reason"] is not None:
                results[arm] = {ANSWERED: False, **dict.fromkeys(checks, False)}
                lines.append(AnswerLine(case=question.id, arm=arm, answer=str(reply["answer"]), verdicts=None))
                continue
            case = AnswerCase(question=question.text, passages=shown[question.id, arm], answer=str(reply["answer"]))
            request_id = f"evalharness{mark}"
            try:
                verdicts = judge_case(rubric, case, model=judge_model, proxy_url=proxy_url, request_id=request_id)
            except JudgeFailed as failed:
                results[arm] = None
                lines.append(AnswerLine(case=question.id, arm=arm, answer=case.answer, verdicts=None))
                print(f"  {question.id} {arm}: not judged: {failed.cause}", flush=True)
                continue
            results[arm] = {ANSWERED: True, **{check: verdicts[check].verdict for check in checks}}
            lines.append(AnswerLine(case=question.id, arm=arm, answer=case.answer, verdicts=verdicts))
        outcomes.append(
            FormOutcome(case=question.id, base=results["text"], control=results["control"], transformed=results["scan"])
        )
    return outcomes, lines


def _judge_used(record: JudgeRecord, returned: Sequence[str]) -> JudgeUsed:
    """Copy the judge's record into the run's record, with the model names the provider returned."""
    return JudgeUsed(
        judge_model=record.judge_model,
        models_returned=tuple(sorted(set(returned))),
        rubric_version=record.rubric_version,
        fingerprint=record.fingerprint,
        labels_sha256=record.labels_sha256,
        kappa={check.check: check.kappa for check in record.checks},
    )


async def measure(
    definition: ScanSet, settings: HarnessSettings, stack: StackSettings, learners: Mapping[str, Learner]
) -> ScanRun:
    """Make the uploads, read the pages, search and, with a rubric, ask and judge; return the run's record."""
    started = datetime.now(UTC)
    judge = None
    if definition.rubric is not None:
        rubric = load_rubric(definition.rubric)
        judge = locked_judge(_RECORDS, rubric, settings.judge_model, AnswerCase)
    document = document_of(definition, settings, stack)
    course = definition.course_id
    proxy_url = f"http://{settings.db_host}:{stack.eval_proxy_published_port}"
    async with SutTransport(settings) as sut:
        config = await sut.request("GET", "/v1/config")
        app = cast(dict[str, dict[str, JsonValue]], config.body_json)["settings"]
        max_overlap = int(str(cast(dict[str, JsonValue], app["ingest"])["chunk_overlap"]))
        page_timeout = float(str(cast(dict[str, JsonValue], app["uploads"])["ocr_page_timeout_s"]))
        wait = upload_timeout_s(page_timeout, len(document.scan_pages))
        with CorpusReader(settings, stack) as reader:
            questions = questions_of(definition, reader)
            made = {
                arm: await _upload(sut, course, learners[arm], data, scan=arm == "scan", timeout_s=wait)
                for arm, data in (("text", document.text), ("control", document.text), ("scan", document.scan))
            }
            print(f"uploaded; the scan's pages read by OCR: {list(made['scan'].ocr_pages)}", flush=True)
            positions = {
                chunk_id: place
                for upload in made.values()
                for place, (chunk_id, _) in enumerate(reader.upload_chunks(upload.upload_id))
            }
            readings = await read_pages(sut, reader, course, learners["pages"], document, max_overlap, page_timeout)
        found, shown = await search_all(sut, course, learners, positions, questions)
        outcomes: list[FormOutcome] = []
        lines: list[AnswerLine] = []
        if definition.rubric is not None:
            outcomes, lines = await answer_all(
                sut, definition, learners, questions, shown, rubric, settings.judge_model, proxy_url
            )
    mark = f"-scan-{definition.version}-"
    ledger = [line for line in read_ledger(settings.proxy_ledger_file) if line.at >= started]
    ours = [line for line in ledger if mark in (line.request_id or "")]
    returned = [line.model_returned for line in ours if line.model_requested == settings.judge_model]
    checks = (ANSWERED, *(d.id for d in rubric.dimensions)) if definition.rubric is not None else ()
    return ScanRun(
        version=definition.version,
        course_id=course,
        at=started,
        app_commit=str(app["git_commit"]),
        ocr_engine=made["scan"].ocr_engine,
        pages=made["scan"].page_count,
        unreadable_pages=made["scan"].pages_without_text,
        top_k=TOP_K,
        min_shared=MIN_SHARED,
        min_meaningful_change=MIN_MEANINGFUL_CHANGE,
        cer=cer_summary(readings),
        search=search_summary(found, MIN_MEANINGFUL_CHANGE),
        questions=tuple(found),
        judge=None if judge is None else _judge_used(judge, [name for name in returned if name is not None]),
        checks=checks,
        answers=tuple(outcomes),
        answer_lines=tuple(lines),
        answer_summary=summarise(outcomes, checks) if outcomes else None,
        answer_change=kept_change(outcomes) if outcomes else None,
        answer_verdict=form_verdict(outcomes, MIN_MEANINGFUL_CHANGE) if outcomes else None,
        paid_usd=sum(line.cost_usd or 0.0 for line in ours if line.source == "upstream"),
    )


def _share(count: int, total: int) -> str:
    """Print a count of a total with its share and 95 % interval."""
    if total == 0:
        return "-"
    interval = share_interval(count, total)
    return f"{count} of {total} ({count / total:.2f}, {interval.low:.2f} to {interval.high:.2f})"


def _change(change: Change | None) -> str:
    """Print a change of a share with its 95 % interval."""
    if change is None:
        return "-"
    interval = (
        "no interval: every question changed alike"
        if change.interval is None
        else (f"{change.interval.low:+.2f} to {change.interval.high:+.2f}")
    )
    return f"{change.change:+.2f} ({interval})"


def _quoted(text: str) -> str:
    """Quote a part of a page for the report, shortened when long, so missing text shows as an empty quote."""
    return repr(text if len(text) <= _QUOTE_CHARS else text[:_QUOTE_CHARS] + "...")


def run_report(run: ScanRun) -> str:
    """Return the report of a run as Markdown: the error rate of OCR, the two search relations, the judged answers,
    and every question whose result changed with the scan."""
    s, cer = run.search, run.cer
    text = [
        f"# Relation text PDF = its scan, {run.version}",
        "",
        f"Course {run.course_id}; app {run.app_commit}; OCR {run.ocr_engine or '-'}. Pages: {run.pages}; read nothing "
        f"on: {', '.join(map(str, run.unreadable_pages)) or 'none'}. Paid: USD {run.paid_usd:.3f}.",
        "",
        "## Character error rate of OCR",
        "",
        f"Over the document: {cer.overall:.4f}; worst page {cer.worst_page}: {cer.worst:.4f}.",
        "",
        "| Page | Characters | Errors | Rate | Read nothing |",
        "|---|---|---|---|---|",
    ]
    text += [
        f"| {p.page} | {p.reference_chars} | {p.errors} | {p.errors / p.reference_chars:.4f} | "
        f"{'yes' if p.unreadable else 'no'} |"
        for p in cer.pages
    ]
    text += ["", "Where OCR's text differs, page by page (text version -> OCR; the first places only):", ""]
    for p in cer.pages:
        shown = "; ".join(f"{_quoted(before)} -> {_quoted(after)}" for before, after in p.differences)
        text.append(f"- page {p.page}: {shown or 'no difference'}")
    text += [
        "",
        "## Search",
        "",
        f"Questions: {s.questions}; with every search: {s.complete}. Smallest meaningful drop: "
        f"{run.min_meaningful_change:.2f}.",
        "",
        "| | text version | control | scan | change, control to scan (95 % interval) | verdict |",
        "|---|---|---|---|---|---|",
        f"| answer among the first {run.top_k} | {_share(s.recall_text, s.complete)} | "
        f"{_share(s.recall_control, s.complete)} | {_share(s.recall_scan, s.complete)} | {_change(s.recall_change)} | "
        f"**{s.recall_verdict or 'none'}** |",
        f"| at least {run.min_shared} of the first {run.top_k} shared with the text version | - | "
        f"{_share(s.kept_control, s.complete)} | {_share(s.kept_scan, s.complete)} | {_change(s.kept_change)} | "
        f"**{s.kept_verdict or 'none'}** |",
        "",
        "| Question | found: text, control, scan | shared with the text version: control, scan |",
        "|---|---|---|",
    ]
    for q in run.questions:
        if q.found_scan != q.found_text or q.shared_scan != TOP_K or q.shared_control != TOP_K:
            found = f"{q.found_text}, {q.found_control}, {q.found_scan}"
            text.append(f"| {q.case} | {found} | {q.shared_control}, {q.shared_scan} |")
    text += ["", "Only questions with a difference are listed."]
    if run.answer_summary is not None and run.judge is not None:
        a = run.answer_summary
        complete = a.cases - a.incomplete
        text += [
            "",
            "## Judged answers",
            "",
            f"Judge {run.judge.judge_model} (returned: {', '.join(run.judge.models_returned) or '-'}), rubric "
            f"{run.judge.rubric_version}. Questions: {a.cases}; with all three results: {complete}.",
            "",
            "| | every result kept |",
            "|---|---|",
            f"| control | {_share(a.kept_control, complete)} |",
            f"| scan | {_share(a.kept_transformed, complete)} |",
            "",
            f"Change, control to scan: {_change(run.answer_change)}; verdict: **{run.answer_verdict or 'none'}**.",
            "",
            "| Check | changed in the control | changed with the scan |",
            "|---|---|---|",
        ]
        text += [f"| {c} | {a.changed_control[c]} | {a.changed_transformed[c]} |" for c in run.checks]
        text += [
            "",
            "Questions whose results changed with the scan, with each upload's answer and the judge's reasoning:",
        ]
        by_place = {(line.case, line.arm): line for line in run.answer_lines}
        changed = [o for o in run.answers if kept(o, "transformed") is False]
        for outcome in changed:
            text += ["", f"### {outcome.case}", ""]
            for arm in _ARMS:
                line = by_place.get((outcome.case, arm))
                if line is None:
                    continue
                text.append(f"- {arm}: {line.answer or '(no answer)'}")
                for check, verdict in (line.verdicts or {}).items():
                    text.append(f"  - {check}: {'yes' if verdict.verdict else 'no'}. {verdict.reasoning}")
        if not changed:
            text += ["", "None."]
    return "\n".join(text) + "\n"


def main() -> int:
    """Run the relation on the definition named on the command line; print where its report is, or why it was
    refused."""
    parser = argparse.ArgumentParser(description="Compare a text PDF and its scan on the running stack.")
    parser.add_argument("definition", type=Path, help="the definition file of the run")
    arguments = parser.parse_args()
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    try:
        definition = load_scan_set(arguments.definition)
        folder = _OUT_ROOT / definition.version
        if folder.exists():
            raise RunRefused(f"{folder} exists; a run is never made again over its results, write a new version")
        uploads.remove_all(settings, stack)
        with ExamClient(settings, stack.admin_api_key.get_secret_value()) as client:
            learners = {name: client.register_learner() for name in (*_ARMS, "pages")}
            try:
                run = asyncio.run(measure(definition, settings, stack, learners))
            finally:
                for learner in learners.values():
                    client.remove_learner(learner)
        left = uploads.leftovers(settings, stack)
        if left:
            raise RunRefused(f"test uploads are still stored after the run: {left}")
    except (RunRefused, JudgeNotLocked) as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    report = folder / "report.md"
    report.write_text(run_report(run), encoding="utf-8", newline="\n")
    print(
        f"CER {run.cer.overall:.4f}; recall {run.search.recall_verdict}, first passages {run.search.kept_verdict}, "
        f"answers {run.answer_verdict}; report {report}"
    )
    if definition.rubric is not None and run.judge is not None:
        record = locked_judge(_RECORDS, load_rubric(definition.rubric), settings.judge_model, AnswerCase)
        other = sorted(set(run.judge.models_returned) - set(record.models_returned))
        if other:
            print(
                f"the judge was answered as {other}; its agreement was measured with {record.models_returned}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
