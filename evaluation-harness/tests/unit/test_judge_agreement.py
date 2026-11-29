"""Tests of the agreement report of a judged set: which labels and which judged cases it counts."""

from pathlib import Path

import pytest

from evalharness.judge.agreement import JudgedLine, LabelsRefused, agreement_report, load_labels
from evalharness.judge.explanation import JudgeCase, Verdict
from evalharness.judge.explanation_set import SetCase
from evalharness.judge.rubric import Dimension, Rubric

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
