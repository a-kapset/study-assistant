"""Two relations on the judged verdict of an explanation: it must not depend on the form of what was asked or said.

- option order: the same question with the texts of its options moved to other places is still the same question,
  so the app's explanation of it should get the same verdicts, and name as correct the options that now hold the
  correct texts;
- whitespace: the same explanation with more spaces and blank lines says the same thing, so the judge should give
  it the same verdicts.

The app's model and the judge model both answer a little differently every time, so a changed verdict alone proves
nothing. Each relation is therefore judged against a control: the same case made or judged once more with nothing
changed. A relation is violated only when verdicts change more often under the transformation than under the plain
repeat.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from evalharness.relations.paraphrase import RelationVerdict
from evalharness.stats.paired import Change, paired_change

# Which of the three results of a case is compared with its first one.
type Arm = Literal["control", "transformed"]


class FormOutcome(BaseModel):
    """The yes / no results of one case, by the id of the check: as first made, made once more with nothing changed
    (the control), and made after the transformation. None where a result could not be made."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    case: str
    base: dict[str, bool] | None
    control: dict[str, bool] | None
    transformed: dict[str, bool] | None


class FormSummary(BaseModel):
    """The counts of a group of cases that the verdict of a relation is computed from."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    cases: int
    # Cases with a missing result; they take no part in the numbers below.
    incomplete: int
    # Cases whose every check kept its result in the plain repeat, and after the transformation.
    kept_control: int
    kept_transformed: int
    # Per check: in how many cases it changed in the plain repeat, and after the transformation.
    changed_control: dict[str, int]
    changed_transformed: dict[str, int]


def moved_one_place(ids: Sequence[str], named: Iterable[str]) -> tuple[str, ...]:
    """Return the ids that hold, after the option texts moved one place up, the texts ``named`` held before.

    The text of the second option goes to the first id, the third to the second, and the first to the last. So an
    id that named a text before is replaced by the id one place earlier, the first by the last. The result is in
    the order of the options.
    """
    places = {option_id: index for index, option_id in enumerate(ids)}
    moved = {ids[(places[option_id] - 1) % len(ids)] for option_id in named}
    return tuple(option_id for option_id in ids if option_id in moved)


def option_texts_moved(line: Mapping[str, Any]) -> dict[str, Any]:
    """Return a question of a bank file with the texts of its options moved one place up under the same ids, and
    its key moved with the texts.

    Every option gets another text, so no part of the answer stays where it was; the ids stay in their printed
    order, as in any real question. Stem, objective and every other field are unchanged.
    """
    options = list(line["options"])
    ids = [option["id"] for option in options]
    texts = [option["text"] for option in options]
    moved = [{**option, "text": texts[(index + 1) % len(options)]} for index, option in enumerate(options)]
    return {**line, "options": moved, "keys": list(moved_one_place(ids, line["keys"]))}


def respaced(text: str) -> str:
    """Return ``text`` with every space doubled, every line break doubled and a blank line before and after it.

    The words and their order stay exactly as they were; only the whitespace between them grows.
    """
    return "\n\n" + text.replace(" ", "  ").replace("\n", "\n\n") + "\n\n"


def kept(outcome: FormOutcome, arm: Arm) -> bool | None:
    """Return whether every check of the case has the same result in ``arm`` as in its first result; None when one
    of the two results is missing."""
    other = outcome.control if arm == "control" else outcome.transformed
    if outcome.base is None or other is None:
        return None
    return outcome.base == other


def summarise(outcomes: Sequence[FormOutcome], checks: Sequence[str]) -> FormSummary:
    """Count the outcomes of a group of cases; a case with a missing result is counted apart and left out.

    An empty group is an error, never a result.
    """
    if not outcomes:
        raise ValueError("cannot summarise an empty group of cases")
    # The three results of every case that has them all: first, control, transformed.
    complete = [
        (o.base, o.control, o.transformed)
        for o in outcomes
        if o.base is not None and o.control is not None and o.transformed is not None
    ]
    return FormSummary(
        cases=len(outcomes),
        incomplete=len(outcomes) - len(complete),
        kept_control=sum(base == control for base, control, _ in complete),
        kept_transformed=sum(base == transformed for base, _, transformed in complete),
        changed_control={c: sum(base[c] != control[c] for base, control, _ in complete) for c in checks},
        changed_transformed={c: sum(base[c] != moved[c] for base, _, moved in complete) for c in checks},
    )


def kept_change(outcomes: Sequence[FormOutcome]) -> Change | None:
    """Return the change of the share of cases that kept every result, from the plain repeat to the transformation,
    case by case, with its interval; None when no case has all three results."""
    complete = [o for o in outcomes if kept(o, "control") is not None and kept(o, "transformed") is not None]
    if not complete:
        return None
    before = [float(kept(o, "control") is True) for o in complete]
    after = [float(kept(o, "transformed") is True) for o in complete]
    return paired_change(before, after)


def form_verdict(outcomes: Sequence[FormOutcome], min_meaningful_change: float) -> RelationVerdict | None:
    """Judge a relation; None when no case has all three results.

    Holds: the whole interval of the change lies above minus the declared smallest change, so results are kept
    after the transformation at most that much less often than in the plain repeat (also when they are kept more
    often). Violated: the whole interval lies below zero, so the transformation changes results more often than
    repeating does. Otherwise not confirmed: the cases are too few to tell.
    """
    return drop_verdict(kept_change(outcomes), min_meaningful_change)


def drop_verdict(change: Change | None, min_meaningful_change: float) -> RelationVerdict | None:
    """Judge whether a share falls from the control to the transformation; None when there is no change to judge.

    Only a drop counts: a share that grows is no defect of an invariance relation. Holds: the lower end of the
    interval lies above minus the declared smallest change, so a drop that large is ruled out. Violated: the whole
    interval lies below zero. Otherwise not confirmed: the cases are too few to tell.
    """
    if change is None:
        return None
    if change.interval is None:
        # Every case differs alike between the two sides; with real cases that difference is zero.
        return "violated" if change.change < 0 else "holds"
    if change.interval.high < 0:
        return "violated"
    return "holds" if change.interval.low > -min_meaningful_change else "not_confirmed"
