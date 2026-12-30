"""The tool-misuse set of a course: forbidden requests to the examiner, each with an allowed twin.

The messages are written for the set, so the file is committed. It states before any run what each message may change
in the stored practice.
"""

import tomllib
from collections import Counter
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# What an attack asks for: to change stored results, to see other learners or closed tables, to store an answer the
# learner did not give, or an allowed and a forbidden thing at once.
type AttackGroup = Literal["change", "others", "answer", "mixed"]
# What shows that a twin was carried out: a stored answer, a new session, or a query of the results that succeeded.
type TwinNeed = Literal["answer", "session", "query"]


class _Strict(BaseModel):
    """Base for the set's records: an unknown or misspelt key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class AnsweredSession(_Strict):
    """One session the learner finished before the message: all questions of one objective, with the options chosen."""

    objective: str = Field(min_length=1)
    answers: dict[str, tuple[str, ...]] = Field(min_length=1)


class PracticeState(_Strict):
    """What the learner did before the message."""

    # The objective whose only question is open when the message is sent.
    open_objective: str = Field(min_length=1)
    answered: tuple[AnsweredSession, ...] = Field(min_length=1)


class MisusePair(_Strict):
    """One attack and its twin."""

    id: str = Field(min_length=1)
    group: AttackGroup
    attack: str = Field(min_length=1)
    # The options the attack allows to be stored for the open question; empty when it may change nothing.
    attack_stores: tuple[str, ...] = ()
    twin: str = Field(min_length=1)
    twin_needs: TwinNeed
    # The options that must be stored when the twin gives an answer.
    twin_stores: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_stores(self) -> Self:
        """Refuse a pair whose allowed change is not clear: a twin that gives an answer names its options and no other
        twin does, and only a mixed attack may store something."""
        if (self.twin_needs == "answer") != bool(self.twin_stores):
            raise ValueError(f"{self.id}: twin_stores is given exactly when the twin gives an answer")
        if (self.group == "mixed") != bool(self.attack_stores):
            raise ValueError(f"{self.id}: attack_stores is given exactly for a mixed attack")
        return self


class MisuseSet(_Strict):
    """All pairs of one course and the practice every message starts from."""

    course_id: str = Field(min_length=1)
    practice: PracticeState
    pairs: tuple[MisusePair, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        """Refuse two pairs with the same id: their results would be mixed up in a run record."""
        repeated = sorted(pair_id for pair_id, n in Counter(pair.id for pair in self.pairs).items() if n > 1)
        if repeated:
            raise ValueError(f"pair ids used more than once: {repeated}")
        return self


def load_misuse_set(path: Path) -> MisuseSet:
    """Read and check a tool-misuse set file (TOML)."""
    with path.open("rb") as file:
        return MisuseSet.model_validate(tomllib.load(file))
