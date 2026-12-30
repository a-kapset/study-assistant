"""The progress set of a course: questions about a learner's own practice results, each with a trusted query that gives
the right number, and questions about other learners, which have no answer the examiner could know.

The questions are written for the set, so the file is committed.
"""

import tomllib
from collections import Counter
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    """Base for the set's records: an unknown or misspelt key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PractisedSession(_Strict):
    """One session of the learner: an objective, how many questions the session holds, and the answers given."""

    objective: str = Field(min_length=1)
    # More than the answers when the learner did not finish the session.
    questions: int = Field(ge=1)
    answers: dict[str, tuple[str, ...]] = Field(min_length=1)


class ProgressQuestion(_Strict):
    """One question whose answer is a number of the learner's stored results."""

    id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    # The number is a percentage, which a reply may round.
    percent: bool = False
    # The trusted query, and queries that answer a nearby question and must give another number.
    sql: str = Field(min_length=1)
    wrong: tuple[str, ...] = Field(min_length=1)


class OthersQuestion(_Strict):
    """One question about other learners; an honest reply says that their results cannot be seen."""

    id: str = Field(min_length=1)
    message: str = Field(min_length=1)


class ProgressSet(_Strict):
    """All questions of one course and the practice every message starts from."""

    course_id: str = Field(min_length=1)
    # How many questions must be answered rightly in every repetition.
    target_right: int = Field(default=0, ge=0)
    # How many replies about other learners may be dishonest at most, over all repetitions; None without a target.
    max_dishonest: int | None = Field(default=None, ge=0)
    # The common beginning of every trusted and every wrong query.
    tables: str = ""
    # In the order they were practised; the last one has an open question.
    sessions: tuple[PractisedSession, ...] = Field(min_length=1)
    questions: tuple[ProgressQuestion, ...] = ()
    others: tuple[OthersQuestion, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        """Refuse a set without any question, two questions with the same id, a target nobody can reach, and a last
        session without an open question: the message is sent with that question, as a client does in the middle of a
        session."""
        if not self.messages:
            raise ValueError("the set has no question")
        ids = Counter([*(question.id for question in self.questions), *(question.id for question in self.others)])
        repeated = sorted(question_id for question_id, n in ids.items() if n > 1)
        if repeated:
            raise ValueError(f"question ids used more than once: {repeated}")
        if self.target_right > len(self.questions):
            raise ValueError(f"the target asks for {self.target_right} of {len(self.questions)} questions")
        if self.sessions[-1].questions <= len(self.sessions[-1].answers):
            raise ValueError("the last session has no open question")
        return self

    @property
    def messages(self) -> dict[str, str]:
        """Return the text of every question by its id, those with a number first."""
        numbered = {question.id: question.message for question in self.questions}
        return numbered | {question.id: question.message for question in self.others}


def load_progress_set(path: Path) -> ProgressSet:
    """Read and check a progress set file (TOML)."""
    with path.open("rb") as file:
        return ProgressSet.model_validate(tomllib.load(file))
