"""Tests of the agreement report of a judged set: which labels and which judged cases it counts."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from evalharness.judge import agreement
from evalharness.judge.agreement import JudgedLine, LabelsRefused, agreement_report, load_labels
from evalharness.judge.explanation import JudgeCase, JudgeFailed, Verdict
from evalharness.judge.explanation_set import SetCase, write_set
from evalharness.judge.record import JudgeRecord
from evalharness.judge.rubric import Dimension, Rubric
from evalharness.proxy.ledger import LedgerLine

RUBRIC = Rubric(
    version="test_v1",
    instructions="Check the explanation.",
    dimensions=(Dimension(id="first", question="Is the first thing right?", yes="It is.", no="It is not."),),
)
CASE = JudgeCase(
    stem="Which lamp?", options={"a": "Red", "b": "Mercury"}, keys=("b",), selected=("a",), passages=("P",),
    explanation="Option b.",
)  # fmt: skip
CASES = [SetCase(number=f"E{n:02d}", family="real", item_id=f"Q-{n}", part="reported", case=CASE) for n in (1, 2, 3)]


def _line(number: str, verdict: bool | None, run: int = 1) -> JudgedLine:
    """Build the judged line of one case: a verdict on the one check, or a failed call when ``verdict`` is None."""
    verdicts = None if verdict is None else {"first": Verdict(reasoning="because", verdict=verdict)}
    failed = "RateLimitError" if verdict is None else None
    return JudgedLine(number=number, run=run, request_id=f"id-{number}", verdicts=verdicts, failed=failed)


def _write(path: Path, rows: list[str]) -> Path:
    """Write a labels table with the header and ``rows``."""
    path.write_text("\n".join(["number,first,note", *rows]) + "\n", encoding="utf-8")
    return path


@pytest.mark.covers("US-022", "AC-5")
@pytest.mark.parametrize(
    ("rows", "why"),
    [
        (["E01,yes,", "E02,no,"], "a case of the set has no row"),
        (["E01,yes,", "E02,no,", "E03,maybe,"], "a label is neither yes nor no"),
        (["E01,yes,", "E02,no,", "E03,,"], "a label is empty"),
        (["E01,yes,", "E02,no,", "E03,Yes,"], "a label is written in another letter case"),
    ],
)
def test_a_labels_table_with_a_hole_or_a_typo_is_refused(rows: list[str], why: str, tmp_path: Path) -> None:
    """Reads a labels table for three cases in which one row is missing or one label is not exactly yes or no.

    What it checks: the table is refused with its own error.
    What it tells: a pass means every agreement number rests on a complete, readable set of labels. A failure
    points to the reading of the table.
    Why it is worth having: the table is filled in by hand or pasted from another program; a label read as "no"
    because it was not "yes" would count as a defect the judge missed.
    """
    table = _write(tmp_path / "labels.csv", rows)

    with pytest.raises(LabelsRefused):
        load_labels(table, RUBRIC, ["E01", "E02", "E03"])
    assert why, "every refused table says what is wrong with it"


@pytest.mark.covers("US-022", "AC-2", "AC-5")
def test_a_case_the_judge_failed_on_is_left_out_of_the_agreement_and_named() -> None:
    """Reports three cases labelled yes, no, no, of which the judge answered the first two as labelled and failed
    on the third.

    What it checks: the report counts two judged cases, names E03 as not judged, and its agreement row has n = 2
    with one shared "no", no missed defect and no false alarm.
    What it tells: a pass means a provider failure during a judged run shows as a smaller sample, not as a wrong
    verdict. A failure points to how the report picks its cases.
    Why it is worth having: counted as "yes", the failed case would be a missed defect; counted as "no", a lucky
    hit. Either way a rate limit would move kappa.
    """
    labels = {"E01": {"first": True}, "E02": {"first": False}, "E03": {"first": False}}
    judged = [_line("E01", True), _line("E02", False), _line("E03", None)]

    report = agreement_report(RUBRIC, CASES, labels, {}, judged, "title")

    assert "judged in the first run: 2; not judged: E03." in report, f"the failed case is not named:\n{report}"
    assert "| first | 2 | 1 | 1 | 1 | 0 | 0 |" in report, f"the failed case entered the agreement row:\n{report}"


@pytest.mark.covers("US-022", "AC-5")
def test_a_disagreement_is_listed_with_the_judges_reasoning_and_the_labellers_note() -> None:
    """Reports three cases where the judge says yes to a case labelled no.

    What it checks: the report lists that case under the disagreements with both labels, the judge's reasoning and
    the labeller's note, and lists no case on which the two agree.
    What it tells: a pass means every disagreement can be read and decided: a judge error, a label error, or an
    unclear check. A failure points to the list.
    Why it is worth having: kappa says how often the two differ, not who is right; without the list a low number
    cannot be acted on.
    """
    labels = {"E01": {"first": True}, "E02": {"first": False}, "E03": {"first": True}}
    judged = [_line("E01", True), _line("E02", True), _line("E03", True)]

    report = agreement_report(RUBRIC, CASES, labels, {"E02": "names option a as right"}, judged, "title")

    listed = report.split("## Disagreements, one by one")[1]
    assert "**E02** (real), first: label no, judge yes." in listed, f"the disagreement is not listed:\n{listed}"
    assert "judge: because" in listed and "names option a as right" in listed, f"reasoning or note missing:\n{listed}"
    assert "E01" not in listed and "E03" not in listed, f"agreeing cases are listed as disagreements:\n{listed}"


@pytest.mark.covers("US-022", "AC-5")
def test_a_single_run_reports_no_stability() -> None:
    """Reports three cases judged in one run only.

    What it checks: the report says that stability was not measured and prints no row of stable verdicts.
    What it tells: a pass means a comparison run made once cannot be read as a perfectly stable judge. A failure
    points to the stability section.
    Why it is worth having: the first real comparison run, made once, was reported as "27 of 27 the same in every
    run", which is true of any single run and says nothing.
    """
    labels = {"E01": {"first": True}, "E02": {"first": False}, "E03": {"first": True}}
    judged = [_line("E01", True), _line("E02", False), _line("E03", True)]

    report = agreement_report(RUBRIC, CASES, labels, {}, judged, "title")

    stability = report.split("## Verdicts that stayed the same in every run")[1].split("##")[0]
    assert "was not measured" in stability, f"a single run is not said to measure no stability:\n{stability}"
    assert "| first |" not in stability, f"a single run got a stability row:\n{stability}"


_STACK_ENV = """
DB_NAME=db
DB_PUBLISHED_PORT=5433
DB_READER_USER=reader
DB_READER_PASSWORD=reader-password
DB_PROGRESS_USER=progress
DB_PROGRESS_PASSWORD=progress-password
DB_APP_USER=app
DB_APP_PASSWORD=app-password
ADMIN_API_KEY=an-admin-key-of-enough-length
LOCAL_COURSE_ID=course
LOCAL_COURSE_SOURCES=./courses/course
SOURCES_DIR=/sources
EMBEDDER_PUBLISHED_PORT=8081
APP_EMBEDDING__QUERY_PREFIX="query: "
JAEGER_PUBLISHED_PORT=16686
EVAL_PROXY_PUBLISHED_PORT=8100
"""
_RUBRIC_FILE = """
version = "test_v1"
instructions = "Check the explanation."

[[dimensions]]
id = "first"
question = "Is the first thing right?"
yes = "It is."
no = "It is not."
"""


def _command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger_lines: list[LedgerLine]) -> Path:
    """Prepare everything the agreement command reads, under ``tmp_path``, and point the command at it: a built set
    of the three cases with labels yes, no, no, the rubric file, the stack's values, a ledger with ``ledger_lines``
    and the command line for the reported part with one run. Return the folder of the set."""
    folder = tmp_path / "set_v1"
    write_set(folder, RUBRIC, CASES)
    _write(folder / "labels_test_v1.csv", ["E01,yes,", "E02,no,", "E03,no,"])
    (tmp_path / "rubric.toml").write_text(_RUBRIC_FILE, encoding="utf-8")
    (tmp_path / "stack.env").write_text(_STACK_ENV, encoding="utf-8")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("".join(line.model_dump_json() + "\n" for line in ledger_lines), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVAL_STACK_ENV_FILE", str(tmp_path / "stack.env"))
    monkeypatch.setenv("EVAL_PROXY_LEDGER_FILE", str(ledger))
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "anthropic/judge")
    argv = ["agreement", str(folder), "--part", "reported", "--rubric", str(tmp_path / "rubric.toml"), "--runs", "1"]
    monkeypatch.setattr("sys.argv", argv)
    return folder


def _paid(request_id: str, asked: str, returned: str) -> LedgerLine:
    """Build the ledger line of one paid model call."""
    return LedgerLine(
        at=datetime(2026, 11, 29, tzinfo=UTC), request_id=request_id, key="k", source="upstream", status=200,
        model_requested=asked, model_returned=returned, input_tokens=1, cached_tokens=0, output_tokens=1,
        reasoning_tokens=0, latency_ms=1.0, cost_usd=0.01, error=None,
    )  # fmt: skip


@pytest.mark.covers("US-022", "AC-2")
def test_the_agreement_command_writes_nothing_when_no_case_was_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs the agreement command on a set of three cases while every judge call fails, in a folder that holds
    the report of an earlier run.

    What it checks: the command ends with 2, the earlier report is unchanged, and no judge record is written.
    What it tells: a pass means a proxy that replays from the wrong folder cannot replace reported numbers by
    empty ones. A failure points to the order of the check and the writing in the command.
    Why it is worth having: it happened: every call missed and both reported outputs were overwritten; they came
    back only because the calls had been recorded.
    """
    folder = _command(tmp_path, monkeypatch, [])
    earlier = folder / "agreement_test_v1_anthropic_judge_reported.md"
    earlier.write_text("earlier", encoding="utf-8")

    def failing(*args: object, request_id: str, **kwargs: object) -> dict[str, Verdict]:
        """Fail like a judge call that the proxy could not answer."""
        raise JudgeFailed(request_id, "NotFoundError")

    monkeypatch.setattr(agreement, "judge_case", failing)

    assert agreement.main() == 2, "a run without any verdict did not end with 2"
    assert earlier.read_text(encoding="utf-8") == "earlier", "the earlier report was replaced"
    assert not (tmp_path / "judges").exists(), "a judge record was written for a run without verdicts"


@pytest.mark.covers("US-022", "AC-6")
def test_the_judge_record_names_only_the_model_that_answered_its_own_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs the agreement command on three cases the judge answers as labelled, with a ledger in which every
    request id of the run appears twice: asked of this run's judge model, and asked of another judge model.

    What it checks: the command ends with 0 and the judge record lists the one model returned to this judge.
    What it tells: a pass means the record names the model that really gave these verdicts. A failure points to
    how the command picks its ledger lines.
    Why it is worth having: two judge models run on the same set share their request ids; the record of the first
    listed the second model too until the lines were matched by the asked model.
    """
    ids = [f"evalharness-judge-set_v1-test_v1-E0{n}" for n in (1, 2, 3)]
    lines = [_paid(i, "anthropic/judge", "judge-1") for i in ids] + [
        _paid(i, "anthropic/other", "other-1") for i in ids
    ]
    _command(tmp_path, monkeypatch, lines)
    answers = dict(zip(ids, (True, False, False), strict=True))

    def labelled(*args: object, request_id: str, **kwargs: object) -> dict[str, Verdict]:
        """Answer every case as its label says."""
        return {"first": Verdict(reasoning="because", verdict=answers[request_id])}

    monkeypatch.setattr(agreement, "judge_case", labelled)

    assert agreement.main() == 0, "a fully judged run did not end with 0"
    record = JudgeRecord.model_validate_json(
        (tmp_path / "judges" / "test_v1__anthropic_judge.json").read_text(encoding="utf-8")
    )
    assert record.models_returned == ("judge-1",), f"the record names {record.models_returned}"
