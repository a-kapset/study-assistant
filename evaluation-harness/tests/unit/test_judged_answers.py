"""Tests of the judged numbers of an answer run: which answers count in a share and which are only named."""

import pytest

from evalharness.judge.explanation import Verdict
from evalharness.judge.judged_answers import JudgedAnswer, summarise
from evalharness.oracles.answer import AnswerVerdict

CHECKS = ("supported", "answers_question")


def _judged(case_id: str, repetition: int, supported: bool | None, answers: bool = True) -> JudgedAnswer:
    """Build the judged line of one answer: its two verdicts, or a failed judge call when ``supported`` is None."""
    verdicts = None
    if supported is not None:
        verdicts = {
            "supported": Verdict(reasoning="r", verdict=supported),
            "answers_question": Verdict(reasoning="r", verdict=answers),
        }
    return JudgedAnswer(
        case_id=case_id,
        repetition=repetition,
        request_id=f"evalharness-{case_id}-{repetition}",
        verdicts=verdicts,
        failed=None if verdicts is not None else "RateLimitError",
    )


@pytest.mark.covers("US-022", "AC-8")
def test_only_judged_answers_count_in_a_share_and_each_in_the_group_of_its_exact_verdict() -> None:
    """Sums up one repetition of six asks: three answers citing the gold section (two supported, one not), one
    answer to a question the course does not answer (not supported), one answer the judge failed on, and one ask
    the app declined, which has no judged line.

    What it checks: "supported" is 2 of 4 over all judged answers, 2 of 3 among the answers citing the gold section
    and 0 of 1 among the answers to a question outside the course; the answer the judge failed on is named as not
    judged; the declined ask is in the count of asks only.
    What it tells: a pass means a judged share speaks about answers the judge really read, split by what the exact
    rules already know about them. A failure points to which lines the summary counts.
    Why it is worth having: a third of the asks of the real set are declined and judge calls do fail on a small
    account; counted as "no" they would lower the share of supported answers with no defect in the app, and
    counted as "yes" they would hide one.
    """
    exact: dict[tuple[str, int], AnswerVerdict] = {
        ("QA-1", 1): "cited_gold",
        ("QA-2", 1): "cited_gold",
        ("QA-3", 1): "cited_gold",
        ("QA-4", 1): "answered_unsupported",
        ("QA-5", 1): "cited_gold",
        ("QA-6", 1): "declined_by_model",
    }
    lines = [
        _judged("QA-1", 1, True),
        _judged("QA-2", 1, True),
        _judged("QA-3", 1, False),
        _judged("QA-4", 1, False),
        _judged("QA-5", 1, None),
    ]

    summary = summarise(exact, lines, CHECKS)

    supported = {share.group: (share.yes, share.judged) for share in summary.shares if share.check == "supported"}
    expected = {"all": (2, 4), "cited_gold": (2, 3), "cited_other": (0, 0), "answered_unsupported": (0, 1)}
    assert supported == expected, f"(passed, judged) of the check supported by group: {supported}"
    counted = (summary.asks, summary.answered, summary.not_judged)
    assert counted == (6, 5, ("QA-5",)), f"(asks, answered, not judged) of the repetition: {counted}"


@pytest.mark.covers("US-022", "AC-8")
def test_a_question_counts_for_stability_only_when_judged_in_every_repetition() -> None:
    """Sums up two repetitions of three questions: the first keeps its verdict, the second changes it, and the
    third was declined by the app in the second repetition.

    What it checks: stability of "supported" is 1 same of 2 questions, and the shares are those of the first
    repetition alone (3 judged).
    What it tells: a pass means the stability number compares like with like, and a share never counts a question
    more than once. A failure points to how the repetitions are grouped.
    Why it is worth having: the three answers to one question are not three independent answers; pooled into one
    share they would give an interval narrower than the data allows, and a question missing in one repetition
    would look like a changed verdict.
    """
    exact: dict[tuple[str, int], AnswerVerdict] = {
        ("QA-1", 1): "cited_gold",
        ("QA-2", 1): "cited_gold",
        ("QA-3", 1): "cited_gold",
        ("QA-1", 2): "cited_gold",
        ("QA-2", 2): "cited_gold",
        ("QA-3", 2): "declined_by_model",
    }
    lines = [
        _judged("QA-1", 1, True),
        _judged("QA-2", 1, True),
        _judged("QA-3", 1, True),
        _judged("QA-1", 2, True),
        _judged("QA-2", 2, False),
    ]

    summary = summarise(exact, lines, CHECKS)

    stable = {item.check: (item.same, item.questions) for item in summary.stability}
    assert stable["supported"] == (1, 2), f"(same, questions) of the check supported: {stable}"
    everything = next(share for share in summary.shares if (share.check, share.group) == ("supported", "all"))
    assert (everything.yes, everything.judged) == (3, 3), f"the share is not of the first repetition: {everything}"
