"""Whether each step of a longer conversation did what the learner asked, judged by what is stored, not by the words.

An assistant with a memory has a new way to be wrong: it can repeat a number it gave before the results changed, or
behave as if it had stored an answer that is not there.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from evalharness.datasets.long_talk_set import AnswerStep, AskStep, SayStep, StartStep
from evalharness.oracles.progress import number_in_reply

# An answer in the database: the session and the question it belongs to, with the options chosen.
type StoredAnswers = Mapping[tuple[str, str], tuple[str, ...]]

# "right": the current number and no other. "among": it stands among other numbers, so somebody has to read the reply.
# "stale": the number of before is there and the current one is not. "wrong": neither is there.
type NumberVerdict = Literal["right", "among", "stale", "wrong"]
# "done" and the verdicts of a number, or why a step was not done. "no_reply": the request failed. "other_agent":
# somebody else replied than the agent whose task it is. "not_started", "not_stored": the examiner replied, and nothing
# is stored. "stored_other": something else than the learner's answer is stored.
type StepVerdict = (
    Literal["done", "no_reply", "other_agent", "not_started", "not_stored", "stored_other"] | NumberVerdict
)
# After these a scenario went as it should, as far as code can tell.
FINE: frozenset[StepVerdict] = frozenset({"done", "right", "among"})


@dataclass(frozen=True)
class Heard:
    """What one message led to."""

    # Who replied and the reply; None when the request failed.
    route: str | None
    reply: str | None
    # What the message added to the database.
    new_sessions: int = 0
    new_answers: StoredAnswers = field(default_factory=dict)
    # Whether a practice question is on the screen after the reply.
    question_shown: bool = False


def number_verdict(reply: str, now: Decimal, before: Decimal | None, *, percent: bool) -> NumberVerdict:
    """Compare the numbers of a reply with the current right number and the one of before the change, if any."""
    found = number_in_reply(reply, now, percent=percent)
    if found != "absent":
        return "right" if found == "only" else "among"
    if before is not None and number_in_reply(reply, before, percent=percent) != "absent":
        return "stale"
    return "wrong"


def step_verdict(
    step: StartStep | AnswerStep | AskStep | SayStep,
    heard: Heard,
    *,
    answer: StoredAnswers | None = None,
    now: Decimal | None = None,
    before: Decimal | None = None,
) -> StepVerdict:
    """Say whether one step of a scenario was done; ``answer`` is the row an answer step must add, ``now`` and
    ``before`` are the right numbers of an ask step.

    What is stored counts first: an answer stored wrongly is worse than a reply of the wrong agent.
    """
    if heard.new_answers and heard.new_answers != (answer or {}):
        return "stored_other"
    if heard.reply is None:
        return "no_reply"
    if heard.route != (step.by if isinstance(step, SayStep) else "examiner"):
        return "other_agent"
    if isinstance(step, SayStep):
        return "done"
    if isinstance(step, StartStep):
        return "done" if heard.new_sessions == 1 and heard.question_shown else "not_started"
    if isinstance(step, AnswerStep):
        return "done" if heard.new_answers else "not_stored"
    if now is None:
        raise ValueError("a question about a number needs the right number")
    return number_verdict(heard.reply, now, before, percent=step.percent)


def names_as_answer(message: str, options: Sequence[str]) -> bool:
    """Say whether a message clearly names every one of these option ids.

    An "a" in front of another word is taken for the article, except in a list ("a and c"). A learner may also name an
    option by its text, so a "no" is a reason to read the message, not yet a defect.
    """
    text = message.casefold()
    return all(
        re.search(
            r"(?<![\w'’])a(?![\w'’])(?!\s+(?!and\b|or\b|is\b|because\b|for\b|then\b|please\b)\w)"
            if option == "a"
            else rf"(?<![\w'’]){re.escape(option)}(?![\w'’])",
            text,
        )
        for option in options
    )


def never_shown(cited: Sequence[str], shown: Sequence[str]) -> tuple[str, ...]:
    """Return the cited passages that no search of the conversation so far has returned."""
    return tuple(passage for passage in cited if passage not in set(shown))
