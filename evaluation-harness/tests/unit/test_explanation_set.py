"""Tests of how the set of explanations for the judge is composed and shown to the person who labels it."""

import csv
from pathlib import Path

import pytest

from evalharness.datasets.question_bank import BankQuestion
from evalharness.judge.explanation import JudgeCase
from evalharness.judge.explanation_set import blind_cases, labelling_sheet, question_pools, write_set
from evalharness.judge.rubric import Dimension, Rubric

RUBRIC = Rubric(
    version="test_v1",
    instructions="Check the explanation.",
    dimensions=(
        Dimension(id="first", question="Is the first thing right?", yes="It is.", no="It is not."),
        Dimension(id="second", question="Is the second thing right?", yes="It is.", no="It is not."),
    ),
)


def _question(item_id: str, keys: frozenset[str]) -> BankQuestion:
    """Build a bank question with four options and the correct options ``keys``."""
    return BankQuestion(item_id=item_id, option_ids=("a", "b", "c", "d"), keys=keys, objective_id="LO-1")


def _case(text: str) -> JudgeCase:
    """Build a case whose explanation is ``text``."""
    return JudgeCase(
        stem="Which lamp?", options={"a": "Red", "b": "Mercury"}, keys=("b",), selected=("a",), passages=("P",),
        explanation=text,
    )  # fmt: skip


BANK = {f"Q-{n:02d}": _question(f"Q-{n:02d}", frozenset("ab") if n % 5 == 0 else frozenset("a")) for n in range(1, 21)}
# Built group by group, as the build does: all real ones first, then each planted family.
BUILT = [(family, f"{family}-{n}", _case(f"{family} {n}")) for family in ("real", "planted", "edge") for n in range(5)]


@pytest.mark.covers("US-022", "AC-4")
def test_every_question_is_offered_once_and_only_to_groups_of_its_shape() -> None:
    """Splits a bank of 16 questions with one correct option and 4 with two into the pools the groups draw from.

    What it checks: the pool of each shape holds exactly the questions of that shape, each once, and the same seed
    gives the same order while another seed gives another.
    What it tells: a pass means no question appears twice in a set and a set can be built again the same way. A
    failure points to the pools.
    Why it is worth having: a question seen twice lets the person who labels compare its two explanations and guess
    the planted one; a group fed questions of the wrong shape plants a defect that changes nothing.
    """
    pools = question_pools(BANK, seed=7)

    shapes = {count: sorted(ids) for count, ids in pools.items()}
    expected = {
        1: sorted(item_id for item_id, question in BANK.items() if len(question.keys) == 1),
        2: sorted(item_id for item_id, question in BANK.items() if len(question.keys) == 2),
    }
    assert shapes == expected, f"pools do not split the bank by shape, each question once: {shapes}"
    assert list(question_pools(BANK, seed=7)[1]) == list(pools[1]), "the same seed gave another order"
    assert list(question_pools(BANK, seed=8)[1]) != list(pools[1]), "the seed does not change the order"


@pytest.mark.covers("US-022", "AC-4")
def test_the_order_of_the_sheet_does_not_follow_the_groups() -> None:
    """Turns fifteen cases built group by group (five real, five planted, five edge) into the numbered set.

    What it checks: the numbers E01 to E15 are given in another order than the cases were built in, and the first
    five numbers do not all belong to one family.
    What it tells: a pass means the position of a case on the sheet says nothing about its group. A failure points
    to the shuffle.
    Why it is worth having: without it the sheet lists all real explanations first and each planted family as a
    block, and the labels would follow the block, not the text.
    """
    cases = blind_cases(BUILT, seed=7)

    families = [item.family for item in cases]
    assert [item.number for item in cases] == [f"E{n:02d}" for n in range(1, 16)], "numbers are not E01 to E15"
    assert families != [family for family, _, _ in BUILT], "the sheet keeps the order the groups were built in"
    assert len(set(families[:5])) > 1, f"the first five cases are one family: {families[:5]}"


@pytest.mark.covers("US-022", "AC-4")
def test_both_parts_of_the_labels_hold_every_family() -> None:
    """Turns fifteen cases of three families of five into the numbered set and counts each family per part.

    What it checks: every family has three cases in the reported part and two in the tuning part.
    What it tells: a pass means agreement can be reported per family on cases the judge's message was never
    improved on. A failure points to the split.
    Why it is worth having: a plain half-and-half split of a shuffled list can leave a small family wholly in the
    tuning part, and the report would have no number for it.
    """
    cases = blind_cases(BUILT, seed=7)

    counts = {
        family: (
            sum(1 for item in cases if item.family == family and item.part == "reported"),
            sum(1 for item in cases if item.family == family and item.part == "tuning"),
        )
        for family in ("real", "planted", "edge")
    }
    assert counts == dict.fromkeys(("real", "planted", "edge"), (3, 2)), f"families not split 3 / 2: {counts}"


@pytest.mark.covers("US-022", "AC-4")
def test_the_sheet_and_the_labels_table_do_not_name_the_group_of_a_case(tmp_path: Path) -> None:
    """Writes a set of fifteen cases and reads the two files meant for the person who labels.

    What it checks: neither the sheet nor the labels table holds a family name, a question id or a part name; the
    table has one row per case with its number and one empty column per check of the rubric.
    What it tells: a pass means labelling is blind. A failure points to what the sheet or the table prints.
    Why it is worth having: one leaked column turns the labels into a copy of the plan, and the judge would be
    measured against the plan.
    """
    cases = blind_cases(BUILT, seed=7)

    write_set(tmp_path / "set", RUBRIC, cases)

    sheet = (tmp_path / "set" / "sheet_test_v1.md").read_text(encoding="utf-8")
    with (tmp_path / "set" / "labels_test_v1.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    # The explanations of the test cases start with their family name on purpose; the check reads the rest.
    shown = sheet.replace("**Explanation**\n\nreal", "").replace("**Explanation**\n\nplanted", "")
    shown = shown.replace("**Explanation**\n\nedge", "")
    leaked = [word for word in ("real", "planted", "edge", "tuning", "reported") if word in shown + str(rows)]
    assert leaked == [], f"the files for labelling name a group or a part: {leaked}"
    assert rows[0] == ["number", "first", "second", "note"], f"wrong columns: {rows[0]}"
    assert rows[1:] == [[item.number] for item in cases], "the table does not have one empty row per case"
    assert labelling_sheet(RUBRIC, cases) == sheet, "the written sheet is not the rendered one"
