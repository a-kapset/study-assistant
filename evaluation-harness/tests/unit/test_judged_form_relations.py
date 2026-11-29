"""Tests of the two relations on a judged verdict: the transformations, and the rule that judges a relation."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evalharness.relations.judged_form import (
    FormOutcome,
    form_verdict,
    moved_one_place,
    option_texts_moved,
    respaced,
    summarise,
)

IDS = ["a", "b", "c", "d", "e", "f"]


def _outcome(case: str, base: bool | None, control: bool | None, transformed: bool | None) -> FormOutcome:
    """Build the outcome of one case with a single check "first"; None stands for a result that could not be made."""

    def result(value: bool | None) -> dict[str, bool] | None:
        """Wrap a yes / no as the result of the one check."""
        return None if value is None else {"first": value}

    return FormOutcome(case=case, base=result(base), control=result(control), transformed=result(transformed))


@st.composite
def bank_lines(draw: st.DrawFn) -> dict[str, object]:
    """Draw a question of a bank file: two to six options with different texts and a key of one or more of them."""
    size = draw(st.integers(min_value=2, max_value=6))
    ids = IDS[:size]
    keys = draw(st.lists(st.sampled_from(ids), min_size=1, max_size=size, unique=True))
    options = [{"id": option_id, "text": f"text of {option_id}"} for option_id in ids]
    return {"id": "Q-1", "stem": "Which?", "options": options, "keys": keys, "objective_id": "LO-1"}


@pytest.mark.covers("US-022", "AC-7")
@given(line=bank_lines(), chosen=st.data())
def test_after_the_move_the_key_and_a_choice_point_at_the_same_texts(
    line: dict[str, object], chosen: st.DataObject
) -> None:
    """Moves the option texts of drawn questions (two to six options, any key) and maps a drawn choice of the
    learner the way the run does.

    What it checks: every id holds another text than before, the ids and the set of texts are unchanged, the
    texts under the new key are the texts under the old key, and the texts under the mapped choice are the texts
    the learner chose.
    What it tells: a pass means the moved question is the same question with the same right answer and the same
    wrong answer of the learner, only printed in another order. A failure points to the move of the texts or of
    the ids.
    Why it is worth having: a key or a choice left behind would make the app explain another answer, and the
    relation would report a violation of the app that is a defect of the run.
    """
    options = line["options"]
    assert isinstance(options, list)
    ids = [option["id"] for option in options]
    before = {option["id"]: option["text"] for option in options}
    choice = chosen.draw(st.lists(st.sampled_from(ids), min_size=1, unique=True))

    moved = option_texts_moved(line)
    after = {option["id"]: option["text"] for option in moved["options"]}
    moved_choice = moved_one_place(ids, choice)

    assert list(after) == ids, f"the ids changed: {list(after)}"
    assert sorted(after.values()) == sorted(before.values()), "a text was lost or repeated"
    assert all(after[i] != before[i] for i in ids), f"a text stayed in its place: {after}"
    old_key, new_key = {before[k] for k in line["keys"]}, {after[k] for k in moved["keys"]}  # type: ignore[attr-defined]
    assert new_key == old_key, f"the key points at {new_key}, it pointed at {old_key}"
    assert {after[i] for i in moved_choice} == {before[i] for i in choice}, "the choice points at other texts"


@pytest.mark.covers("US-022", "AC-7")
@given(text=st.text(alphabet=st.sampled_from("ab .,\n*-"), min_size=1).filter(lambda t: t.strip() != ""))
def test_grown_whitespace_keeps_every_word_in_its_order(text: str) -> None:
    """Grows the whitespace of drawn texts made of letters, punctuation, spaces and line breaks.

    What it checks: the words of the result, split at whitespace, are the words of the text in the same order,
    and the result is another string.
    What it tells: a pass means the judge is shown the same explanation with only its whitespace changed. A
    failure points to the transformation.
    Why it is worth having: a transformation that drops or joins a word changes what the explanation says, and a
    changed verdict would then be right, not a violation.
    """
    grown = respaced(text)

    assert grown.split() == text.split(), f"the words changed: {grown!r}"
    assert grown != text, "nothing changed"


@pytest.mark.covers("US-022", "AC-7")
@pytest.mark.parametrize(
    ("repeat_changed", "transformed_changed", "expected"),
    [
        (0, 0, "holds"),
        (6, 6, "not_confirmed"),
        (0, 12, "violated"),
        (12, 0, "holds"),
        (8, 4, "holds"),
        (0, 2, "not_confirmed"),
    ],
)
def test_a_relation_is_violated_only_when_results_change_more_than_in_a_plain_repeat(
    repeat_changed: int, transformed_changed: int, expected: str
) -> None:
    """Judges forty cases in which the first cases change their result in the plain repeat and the last cases
    change it after the transformation, in five mixes.

    What it checks: no change on either side holds; six changes on each side, in different cases, are not a
    violation (not confirmed: forty cases cannot tell them apart); twelve changes after the transformation against
    none in the repeat is a violation; twelve in the repeat against none holds, and so do eight against four,
    where the interval reaches far above zero but not below minus the smallest change; two against none is not
    confirmed.
    What it tells: a pass means a verdict "violated" says the transformation itself moves results, beyond what the
    two models vary by on their own. A failure points to the rule or to which side it takes as the control.
    Why it is worth having: the judge changed a verdict in 4 of 27 cases on plain reruns; without the control every
    such change would be reported as a broken relation.
    """
    outcomes = [_outcome(f"C{n}", True, n >= repeat_changed, n < 40 - transformed_changed) for n in range(40)]

    assert form_verdict(outcomes, 0.10) == expected, f"{repeat_changed} against {transformed_changed} changes"


@pytest.mark.covers("US-022", "AC-2", "AC-7")
def test_a_case_with_a_missing_result_is_counted_apart_and_left_out() -> None:
    """Summarises four cases: two complete (one changed after the transformation), one whose control and one whose
    transformed result could not be made; then judges a group in which no case is complete.

    What it checks: four cases, two incomplete; of the two complete ones both kept in the repeat, one after the
    transformation, with one change of the check counted on that side only; the group without a complete case has
    no verdict.
    What it tells: a pass means a failed model call or an explanation the app declined shrinks the sample and is
    visible in the counts. A failure points to how incomplete cases are filtered.
    Why it is worth having: a missing result compared with a present one would count as "changed", and a provider
    hiccup during the paid run would look like a violated relation.
    """
    outcomes = [
        _outcome("C1", True, True, True),
        _outcome("C2", False, False, True),
        _outcome("C3", True, None, True),
        _outcome("C4", True, True, None),
    ]

    summary = summarise(outcomes, ["first"])

    counts = (summary.cases, summary.incomplete, summary.kept_control, summary.kept_transformed)
    assert counts == (4, 2, 2, 1), f"wrong counts: {counts}"
    changed = (summary.changed_control, summary.changed_transformed)
    assert changed == ({"first": 0}, {"first": 1}), f"wrong changes per check: {changed}"
    assert form_verdict(outcomes[2:], 0.10) is None, "a group without a complete case got a verdict"
