"""Agreement of two raters on yes / no labels: the judge model against the reference labels.

A share of equal labels overstates agreement when one label is rare: two raters who say "yes" to almost everything
agree often by chance alone. Cohen's kappa removes that chance part, and the confusion counts show where the two
differ: which "no" of the reference the judge missed, and which "no" it raised alone.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass

from evalharness.stats.intervals import CONFIDENCE, Interval

# A fixed seed: the same labels printed twice show the same interval.
_BOOTSTRAP_SEED = 0
_BOOTSTRAP_RESAMPLES = 9999


@dataclass(frozen=True)
class Confusion:
    """How the judge's labels fall against the reference labels; "no" is the label that reports a defect."""

    both_no: int
    # The reference says "no", the judge "yes": a defect the judge missed.
    missed: int
    # The judge says "no", the reference "yes": a false alarm.
    false_alarm: int
    both_yes: int

    @property
    def n(self) -> int:
        """The number of cases."""
        return self.both_no + self.missed + self.false_alarm + self.both_yes

    @property
    def recall_no(self) -> float | None:
        """The share of the reference's "no" the judge also gave; None when the reference has no "no"."""
        total = self.both_no + self.missed
        return self.both_no / total if total else None

    @property
    def precision_no(self) -> float | None:
        """The share of the judge's "no" the reference also gave; None when the judge gave no "no"."""
        total = self.both_no + self.false_alarm
        return self.both_no / total if total else None


@dataclass(frozen=True)
class KappaEstimate:
    """Cohen's kappa with its bootstrap interval."""

    kappa: float
    # None when the two raters never differ: resampling cannot vary kappa then, and an interval of zero width would
    # claim a certainty the sample does not give.
    interval: Interval | None
    # The share of resamples in which kappa could not be computed and which the interval leaves out; a large share
    # means the rare label is too rare for the interval to be trusted.
    undefined_share: float


def confusion(reference: Sequence[bool], judge: Sequence[bool]) -> Confusion:
    """Count the four combinations of the two raters' labels; True is "yes"."""
    if len(reference) != len(judge):
        raise ValueError(f"the raters labelled {len(reference)} and {len(judge)} cases")
    pairs = list(zip(reference, judge, strict=True))
    return Confusion(
        both_no=sum(1 for ref, jud in pairs if not ref and not jud),
        missed=sum(1 for ref, jud in pairs if not ref and jud),
        false_alarm=sum(1 for ref, jud in pairs if ref and not jud),
        both_yes=sum(1 for ref, jud in pairs if ref and jud),
    )


def cohen_kappa(reference: Sequence[bool], judge: Sequence[bool]) -> float | None:
    """Return Cohen's kappa of the two raters: (observed agreement - chance agreement) / (1 - chance agreement).

    The chance agreement is what two raters with these shares of "yes" would reach by labelling independently. None
    when it is 1, i.e. both raters gave one and the same label to every case: there is then no chance part to remove.
    """
    counts = confusion(reference, judge)
    n = counts.n
    if n == 0:
        return None
    observed = (counts.both_no + counts.both_yes) / n
    reference_yes = (counts.both_yes + counts.false_alarm) / n
    judge_yes = (counts.both_yes + counts.missed) / n
    chance = reference_yes * judge_yes + (1 - reference_yes) * (1 - judge_yes)
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)


def kappa_estimate(reference: Sequence[bool], judge: Sequence[bool]) -> KappaEstimate | None:
    """Return kappa with a percentile bootstrap interval over cases, or None when kappa itself is not defined.

    Cases are resampled with replacement, each with both its labels. A resample in which every label is the same
    has no kappa; it is left out and counted, because with a rare "no" such resamples are common and the count says
    how little the interval rests on.
    """
    kappa = cohen_kappa(reference, judge)
    if kappa is None:
        return None
    pairs = list(zip(reference, judge, strict=True))
    rng = random.Random(_BOOTSTRAP_SEED)
    values = []
    for _ in range(_BOOTSTRAP_RESAMPLES):
        sample = rng.choices(pairs, k=len(pairs))
        value = cohen_kappa([ref for ref, _ in sample], [jud for _, jud in sample])
        if value is not None:
            values.append(value)
    values.sort()
    tail = (1 - CONFIDENCE) / 2
    low = values[int(tail * (len(values) - 1))]
    high = values[int((1 - tail) * (len(values) - 1))]
    interval = Interval(low, high) if list(reference) != list(judge) else None
    return KappaEstimate(kappa, interval, 1 - len(values) / _BOOTSTRAP_RESAMPLES)


def same_in_every_run(runs: Sequence[Sequence[bool]]) -> int:
    """Return in how many cases every run gave the same label; ``runs`` holds one list of labels per run."""
    return sum(1 for labels in zip(*runs, strict=True) if len(set(labels)) == 1)
