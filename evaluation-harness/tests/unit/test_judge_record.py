"""Tests of the judge record: what names a judge, and the agreement numbers kept with it."""

from pathlib import Path

import pytest

from evalharness.judge.agreement import JudgedLine
from evalharness.judge.explanation import JudgeCase, Verdict
from evalharness.judge.explanation_set import SetCase
from evalharness.judge.record import JudgeNotLocked, build_record, judge_fingerprint, locked_judge
from evalharness.judge.rubric import Dimension, Rubric

CASE = JudgeCase(
    stem="Which lamp?", options={"a": "Red", "b": "Mercury"}, keys=("b",), selected=("a",), passages=("P",),
    explanation="Option b.",
)  # fmt: skip
CASES = [SetCase(number=f"E{n:02d}", family="real", item_id=f"Q-{n}", part="reported", case=CASE) for n in range(1, 6)]


def _rubric(no_text: str = "It is not.") -> Rubric:
    """Build a rubric of one check whose "no" means ``no_text``."""
    check = Dimension(id="first", question="Is the first thing right?", yes="It is.", no=no_text)
    return Rubric(version="test_v1", instructions="Check the explanation.", dimensions=(check,))


def _line(number: str, verdict: bool | None, run: int) -> JudgedLine:
    """Build the judged line of one case in one run; a failed call when ``verdict`` is None."""
    verdicts = None if verdict is None else {"first": Verdict(reasoning="because", verdict=verdict)}
    failed = "RateLimitError" if verdict is None else None
    return JudgedLine(number=number, run=run, request_id=f"id-{number}-{run}", verdicts=verdicts, failed=failed)


@pytest.mark.covers("US-022", "AC-6")
def test_the_fingerprint_changes_with_the_wording_of_a_check() -> None:
    """Takes the fingerprint of a rubric twice, and of the same rubric with one word of a check changed.

    What it checks: the same rubric gives the same fingerprint, the changed one another.
    What it tells: a pass means two judged runs with the same fingerprint were judged by the same text. A failure
    points to what the fingerprint is computed from.
    Why it is worth having: a check reworded under an unchanged version name is exactly how an agreement number
    comes to describe another judge, and only the fingerprint would show it.
    """
    same = (judge_fingerprint(_rubric()), judge_fingerprint(_rubric()))
    changed = judge_fingerprint(_rubric("It is not at all."))

    assert same[0] == same[1], "the same rubric gave two fingerprints"
    assert changed != same[0], "a reworded check kept the fingerprint"


@pytest.mark.covers("US-022", "AC-6")
def test_the_record_keeps_the_agreement_of_the_first_run_and_names_what_was_not_judged(tmp_path: Path) -> None:
    """Builds the record of five cases labelled yes, yes, no, no, no, judged twice: the judge agrees on the first
    three, says yes to the fourth, fails on the fifth in the first run, and flips the first case in the second run.

    What it checks: the record counts four judged cases with two "no" of the labels, one found and one missed,
    names E05 as not judged, counts the cases judged in both runs and how many kept their verdict, and carries the
    judge's model, the rubric version, the returned model once and the hash of the labels file.
    What it tells: a pass means a later run that reads the record gets the numbers the agreement report shows. A
    failure points to how the record picks its cases or runs.
    Why it is worth having: the record is what other runs read in place of the report; a number that differs
    between the two would never be noticed, because nobody reads both.
    """
    labels = {f"E{n:02d}": {"first": n <= 2} for n in range(1, 6)}
    first_run = [_line("E01", True, 1), _line("E02", True, 1), _line("E03", False, 1), _line("E04", True, 1)]
    second_run = [_line("E01", False, 2), _line("E02", True, 2), _line("E03", False, 2), _line("E04", True, 2)]
    judged = [*first_run, _line("E05", None, 1), *second_run, _line("E05", False, 2)]
    labels_file = tmp_path / "labels.csv"
    labels_file.write_text("number,first\n", encoding="utf-8")

    record = build_record(
        _rubric(), CASES, labels, judged, judge_model="anthropic/judge", models_returned=["judge-1", "judge-1"],
        set_version="set_v1", part="reported", labels_file=labels_file,
    )  # fmt: skip

    [check] = record.checks
    counts = (check.n, check.label_no, check.both_no, check.missed, check.false_alarm)
    assert counts == (4, 2, 1, 1, 0), f"agreement numbers of the first run are wrong: {counts}"
    assert record.not_judged == ("E05",), f"the case that was not judged is not named: {record.not_judged}"
    stable = (check.judged_in_every_run, check.same_in_every_run)
    assert stable == (4, 3), f"stability counted over the wrong cases: {stable}"
    named = (record.judge_model, record.rubric_version, record.models_returned, len(record.labels_sha256))
    assert named == ("anthropic/judge", "test_v1", ("judge-1",), 64), f"the judge is not named in full: {named}"


@pytest.mark.covers("US-022", "AC-6")
def test_a_judged_run_starts_only_with_the_judge_whose_agreement_was_measured(tmp_path: Path) -> None:
    """Asks for the locked judge three times: with no record in the folder, with the record of the rubric as it
    is, and with the same record after one word of a check changed under the same version name.

    What it checks: the first and the third are refused; the second returns the record.
    What it tells: a pass means every judged number comes with an agreement measured for exactly the text the
    judge was sent. A failure points to how the record file is found or compared.
    Why it is worth having: a reworded check keeps its file name and version, so nothing else stops a run from
    quoting the old kappa for a judge that now reads another question.
    """
    labels_file = tmp_path / "labels.csv"
    labels_file.write_text("number,first\n", encoding="utf-8")
    labels = {f"E{n:02d}": {"first": True} for n in range(1, 6)}
    judged = [_line(f"E{n:02d}", True, 1) for n in range(1, 6)]
    record = build_record(
        _rubric(), CASES, labels, judged, judge_model="anthropic/judge", models_returned=["judge-1"],
        set_version="set_v1", part="reported", labels_file=labels_file,
    )  # fmt: skip
    records = tmp_path / "judges"
    records.mkdir()

    with pytest.raises(JudgeNotLocked):
        locked_judge(records, _rubric(), "anthropic/judge")
    (records / "test_v1__anthropic_judge.json").write_text(record.model_dump_json(), encoding="utf-8")

    assert locked_judge(records, _rubric(), "anthropic/judge") == record, (
        "the record of the same judge was not returned"
    )
    with pytest.raises(JudgeNotLocked):
        locked_judge(records, _rubric("It is not at all."), "anthropic/judge")
