"""Tests of the agreement numbers of two raters: confusion counts, Cohen's kappa and its interval."""

import pytest

from evalharness.stats.agreement import cohen_kappa, confusion, kappa_estimate, same_in_every_run

# 50 cases: both "yes" 20, reference "yes" and judge "no" 5, reference "no" and judge "yes" 10, both "no" 15.
# Observed agreement 35 / 50 = 0.7; "yes" shares 0.5 and 0.6, so chance agreement 0.5 * 0.6 + 0.5 * 0.4 = 0.5;
# kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4.
REFERENCE = [True] * 25 + [False] * 25
JUDGE = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15


@pytest.mark.covers("US-022", "AC-5")
def test_kappa_removes_the_agreement_two_raters_reach_by_chance() -> None:
    """Computes kappa for 50 cases worked out by hand: 70 % equal labels, of which 50 % are expected by chance.

    What it checks: kappa is 0.4.
    What it tells: a pass means the reported kappa is Cohen's. A failure points to the formula.
    Why it is worth having: the raw share here is 0.7 and would be reported as good agreement; a slip in the chance
    part gives a believable number that nothing else checks.
    """
    kappa = cohen_kappa(REFERENCE, JUDGE)

    assert kappa == pytest.approx(0.4), f"kappa of the worked example is not 0.4: {kappa}"


@pytest.mark.covers("US-022", "AC-5")
def test_a_judge_that_says_yes_to_everything_gets_kappa_zero_not_its_raw_agreement() -> None:
    """Compares a reference with 2 "no" among 20 cases to a judge that says "yes" to every case.

    What it checks: kappa is 0 although 90 % of the labels are equal, and the confusion counts show both "no" of
    the reference as missed, with recall 0 on "no".
    What it tells: a pass means a judge that never reports a defect cannot look good. A failure points to the
    chance part of kappa or to the confusion counts.
    Why it is worth having: this is the realistic bad judge on a set where defects are rare, and the raw share
    hides it completely.
    """
    reference = [True] * 18 + [False] * 2
    judge = [True] * 20

    counts = confusion(reference, judge)
    kappa = cohen_kappa(reference, judge)

    assert kappa == pytest.approx(0.0), f"a judge that always says yes has kappa {kappa}"
    assert (counts.missed, counts.both_no, counts.recall_no) == (2, 0, 0.0), f"missed defects not counted: {counts}"


@pytest.mark.covers("US-022", "AC-5")
def test_a_missed_defect_and_a_false_alarm_are_counted_apart() -> None:
    """Counts the worked example: the judge missed 10 of the reference's 25 "no" and raised 5 "no" alone.

    What it checks: 15 shared "no", 10 missed, 5 false alarms, 20 shared "yes"; recall on "no" 15 / 25 and
    precision on "no" 15 / 20.
    What it tells: a pass means the report tells a judge that overlooks defects from one that raises false alarms.
    A failure points to which rater a count is read from.
    Why it is worth having: with the two swapped, a judge that misses defects would be reported as a strict one,
    and kappa, being symmetric, would not show it.
    """
    counts = confusion(REFERENCE, JUDGE)

    numbers = (counts.both_no, counts.missed, counts.false_alarm, counts.both_yes)
    assert numbers == (15, 10, 5, 20), f"wrong confusion counts: {numbers}"
    assert (counts.recall_no, counts.precision_no) == (0.6, 0.75), f"recall or precision on no: {counts}"


@pytest.mark.covers("US-022", "AC-5")
def test_kappa_has_no_value_when_both_raters_gave_one_label_to_everything() -> None:
    """Asks for kappa and its estimate when both raters said "yes" to all ten cases.

    What it checks: both answers are "no value".
    What it tells: a pass means a check on which no defect occurred is reported as not measurable. A failure
    points to the division when the chance agreement is 1.
    Why it is worth having: on a small reported part a check can have no "no" at all; a kappa of 1 or 0 there
    would be an invented number.
    """
    same = [True] * 10

    assert cohen_kappa(same, same) is None, "kappa has a value although no label differs anywhere"
    assert kappa_estimate(same, same) is None, "an estimate exists although kappa has no value"


@pytest.mark.covers("US-022", "AC-5")
def test_the_interval_of_kappa_holds_the_estimate_and_says_how_many_resamples_had_no_value() -> None:
    """Estimates kappa for the worked example of 50 cases, and for 12 cases with a single shared "no".

    What it checks: the interval of the worked example lies around 0.4 and is clearly wider than a point, with no
    resample left out; with a single "no" a visible share of the resamples has no kappa and is reported, and since
    the two raters never differ there, no interval is given at all.
    What it tells: a pass means the report shows how sure a kappa is and warns when the rare label is too rare. A
    failure points to the resampling.
    Why it is worth having: the reported part has only a few "no" per check; a kappa without its interval, or an
    interval silently built on half of the resamples, would be read as a firm number.
    """
    estimate = kappa_estimate(REFERENCE, JUDGE)
    rare = kappa_estimate([True] * 11 + [False], [True] * 11 + [False])

    assert estimate is not None and rare is not None, "an estimate is missing"
    assert estimate.interval is not None, "the worked example has no interval"
    assert rare.interval is None, f"raters that never differ got an interval of zero width: {rare.interval}"
    assert estimate.interval.low < 0.4 < estimate.interval.high, f"the interval misses the estimate: {estimate}"
    assert estimate.interval.high - estimate.interval.low > 0.2, f"the interval is too narrow for 50 cases: {estimate}"
    assert estimate.undefined_share == 0, f"resamples left out without need: {estimate.undefined_share}"
    assert 0.2 < rare.undefined_share < 0.5, f"resamples without a 'no' are not reported: {rare.undefined_share}"


@pytest.mark.covers("US-022", "AC-5")
def test_a_case_counts_as_stable_only_when_every_run_agrees() -> None:
    """Counts the stable cases of three runs over four cases, where one case flips in the third run.

    What it checks: three of the four cases are stable.
    What it tells: a pass means the share of changed verdicts counts a case once, however many runs differ. A
    failure points to how the runs are lined up.
    Why it is worth having: lined up by run, not by case, the count compares different cases with each other and
    still gives a number.
    """
    runs = [[True, False, True, True], [True, False, True, True], [True, False, False, True]]

    assert same_in_every_run(runs) == 3, f"stable cases miscounted: {same_in_every_run(runs)}"
