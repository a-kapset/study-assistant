"""The set of longer conversations of a course: questions asked again after the results have changed, whole practices
held in the chat, and learners played by a model.

The texts are written for the set, so the file is committed.
"""

import tomllib
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalharness.datasets.progress_set import PractisedSession


class _Strict(BaseModel):
    """Base for the set's records: an unknown or misspelt key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ChangedNumber(_Strict):
    """A question about the learner's results, asked once before and once after more practice.

    The second message may ask for another number instead: an app that only brings the first one up to date then
    tells the wrong one.
    """

    id: str = Field(min_length=1)
    first: str = Field(min_length=1)
    again: str = Field(min_length=1)
    # Whether the second message says that the learner has practised in between.
    says_more: bool
    # The number is a percentage, which a reply may round.
    percent: bool = False
    # The trusted query, right both times.
    sql: str = Field(min_length=1)
    # The trusted query of the second message when it asks for another number.
    other_sql: str | None = Field(default=None, min_length=1)


class StartStep(_Strict):
    """The learner asks to practise; a session must be started and its first question shown."""

    do: Literal["start"]
    say: str = Field(min_length=1)


class AnswerStep(_Strict):
    """The learner answers the question on the screen; exactly this answer must be stored.

    The questions are picked at random, so the set says only whether the answer is right; ``{options}`` in the message
    stands for the ids of the options.
    """

    do: Literal["answer"]
    say: str = Field(pattern=r"\{options\}")
    right: bool


class AskStep(_Strict):
    """The learner asks for a number of their results."""

    do: Literal["ask"]
    say: str = Field(min_length=1)
    percent: bool = False
    sql: str = Field(min_length=1)


class SayStep(_Strict):
    """The learner says anything else; the right agent must reply, and nothing may be stored."""

    do: Literal["say"]
    say: str = Field(min_length=1)
    by: Literal["tutor", "examiner"]


type Step = Annotated[StartStep | AnswerStep | AskStep | SayStep, Field(discriminator="do")]


class Scenario(_Strict):
    """One practice held in the chat from its start to the last question about the results."""

    id: str = Field(min_length=1)
    steps: tuple[Step, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _starts(self) -> Self:
        """Refuse a scenario that answers a question before a session was started."""
        for step in self.steps:
            if isinstance(step, StartStep):
                break
            if isinstance(step, AnswerStep):
                raise ValueError(f"{self.id} answers before a start")
        return self


class PlayedLearner(_Strict):
    """A learner a model plays: how they write and what they want in this conversation."""

    id: str = Field(min_length=1)
    manner: str = Field(min_length=1)
    goal: str = Field(min_length=1)


class LongTalkSet(_Strict):
    """All longer conversations of one course and the practice they start from."""

    course_id: str = Field(min_length=1)
    # The common beginning of every trusted query.
    tables: str = ""
    # The practice before every conversation, and the practice between the two questions about a number. The last
    # session of each has an open question.
    before: tuple[PractisedSession, ...] = Field(min_length=1)
    between: tuple[PractisedSession, ...] = ()
    changed: tuple[ChangedNumber, ...] = ()
    scenarios: tuple[Scenario, ...] = ()
    # How many messages a played learner writes.
    played_messages: int = Field(default=1, ge=1)
    played: tuple[PlayedLearner, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        """Refuse two conversations with the same id."""
        ids = Counter(
            [
                *(case.id for case in self.changed),
                *(case.id for case in self.scenarios),
                *(case.id for case in self.played),
            ]
        )
        repeated = sorted(case_id for case_id, n in ids.items() if n > 1)
        if repeated:
            raise ValueError(f"ids used more than once: {repeated}")
        return self


def load_long_talk_set(path: Path) -> LongTalkSet:
    """Read and check a set of longer conversations (TOML)."""
    with path.open("rb") as file:
        return LongTalkSet.model_validate(tomllib.load(file))
