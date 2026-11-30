"""Tests of the second labelling of a set: which cases are drawn and how the two labellings are compared."""

import json
from pathlib import Path

import pytest

from evalharness.judge.explanation import JudgeCase
from evalharness.judge.explanation_set import SetCase, SetRefused
from evalharness.judge.relabel import draw, self_agreement_report, write_second_sheet
from evalharness.judge.rubric import Dimension, Rubric

RUBRIC = Rubric(
    version="test_v1",
    instructions="Check the explanation.",
    dimensions=(
        Dimension(id="first", question="Is the first thing right?", yes="It is.", no="It is not."),
        Dimension(id="second", question="Is the second thing right?", yes="It is.", no="It is not."),
    ),
)


def _case(number: str, family: str) -> SetCase:
    """Build a case of a set whose explanation names its number, so the sheet shows which case it is."""
    case = JudgeCase(
        stem="Which lamp?", options={"a": "Red", "b": "Mercury"}, keys=("b",), selected=("a",), passages=("P",),
        explanation=f"Explanation of case {number[1:]}.",
    )  # fmt: skip
    return SetCase(number=number, family=family, item_id=f"Q-{number}", part="tuning", case=case)


# Six cases of the app as it is and four with a planted defect, numbered as at the first labelling.
CASES = [_case(f"E{n:02d}", "real" if n <= 6 else "planted") for n in range(1, 11)]


@pytest.mark.covers("US-022", "AC-5")
def test_a_second_labelling_takes_the_asked_number_of_each_family_under_new_numbers(tmp_path: Path) -> None:
    """Draws three real and two planted cases from a set of ten and writes the files of the second labelling.

    What it checks: the key file holds five cases, three real and two planted, under the numbers R01 to R05; the
    sheet shows each case under its new number, not family by family, and names no family and no number of the
    first labelling; the same
    seed draws the same cases; a family asked for more cases than it has is refused.
    What it tells: a pass means the person who labels again cannot look up the first label of a case or guess its
    group, and the draw can be repeated. A failure points to the draw or to what the sheet prints.
    Why it is worth having: a second labelling that shows the first number measures how well the person copies,
    and one drawn from the real cases alone would hold almost no "no" to disagree on.
    """
    drawn = draw(CASES, {"real": 3, "planted": 2}, seed=7)

    out = write_second_sheet(tmp_path, RUBRIC, drawn)

    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    families = sorted(entry["family"] for entry in key.values())
    assert (sorted(key), families) == ([f"R{n:02d}" for n in range(1, 6)], ["planted"] * 2 + ["real"] * 3), (
        f"the second labelling is not three real and two planted cases under R01 to R05: {key}"
    )
    sheet = (out / "sheet_test_v1.md").read_text(encoding="utf-8")
    for number, entry in key.items():
        shown = sheet.split(f"## {number}\n")[1].split("\n## ")[0]
        assert f"Explanation of case {entry['first_number'][1:]}." in shown, f"{number} does not show its own case"
    order = [item.family for item, _ in drawn]
    assert order != ["real"] * 3 + ["planted"] * 2, f"the sheet lists the cases family by family: {order}"
    leaked = [word for word in ("real", "planted", "E0", "E1", "Q-E") if word in sheet]
    assert leaked == [], f"the sheet names a family or a first number: {leaked}"
    assert [item.first_number for item, _ in draw(CASES, {"real": 3, "planted": 2}, seed=7)] == [
        item.first_number for item, _ in drawn
    ], "the same seed drew other cases"
    with pytest.raises(SetRefused):
        draw(CASES, {"planted": 5}, seed=7)


@pytest.mark.covers("US-022", "AC-5")
def test_each_case_is_compared_with_its_own_first_label() -> None:
    """Compares a second labelling of three cases with the first one. The second sheet numbers the cases in another
    order than the first; one case changed its label on the first check, and by position in the tables another
    case would seem to differ, on both checks.

    What it checks: the first check agrees in 2 of 3 cases and the second in 3 of 3; the one case labelled
    differently is listed under its new number with its first number, both labels and the note of the second
    labelling.
    What it tells: a pass means the self-agreement number compares a case with itself. A failure points to how the
    key file joins the two tables.
    Why it is worth having: joined by row or by the new number, the two labellings would be compared across
    different cases and look far less stable than they are, which would excuse a weak judge.
    """
    first = {
        "E01": {"first": True, "second": True},
        "E02": {"first": False, "second": True},
        "E03": {"first": True, "second": False},
    }
    second = {
        "R01": {"first": True, "second": False},
        "R02": {"first": False, "second": True},
        "R03": {"first": False, "second": True},
    }
    first_number = {"R01": "E03", "R02": "E01", "R03": "E02"}

    report = self_agreement_report(RUBRIC, first, second, first_number, {"R02": "On a second look it is wrong."})

    rows = {
        line.split("|")[1].strip(): line for line in report.splitlines() if line.startswith(("| first", "| second"))
    }
    same = {check: [cell.strip() for cell in row.split("|")][2:4] for check, row in rows.items()}
    assert same == {"first": ["3", "2"], "second": ["3", "3"]}, f"(n, same label) per check: {same}"
    listed = [line for line in report.splitlines() if line.startswith("- **")]
    assert listed == ["- **R02** (first labelled as E01), first: first yes, second no."], f"cases listed: {listed}"
    assert "On a second look it is wrong." in report, "the note of the second labelling is not in the report"
