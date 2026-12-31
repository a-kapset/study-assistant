"""The set of follow-up questions: pairs of conversations that end with the same message and need different answers.

The last message means nothing alone ("how long does that take?"). Each pair gives it two histories, so an assistant
that does not use the history can be right in one conversation of a pair at most, whatever it guesses.
"""

import re
import tomllib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

# What the last message needs from the history: the subject just talked about, a fact the learner gave, the subject the
# learner corrected themselves to, or the one they go back to.
type FollowUpKind = Literal["reference", "given_fact", "correction", "return"]


def _compiles(pattern: str) -> str:
    """Refuse a pattern that is no regular expression before a run is paid for."""
    re.compile(pattern)
    return pattern


type Pattern = Annotated[str, Field(min_length=1), AfterValidator(_compiles)]


class _Strict(BaseModel):
    """Base for the set's records: an unknown or misspelt key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class History(_Strict):
    """What the learner said before the last message, and the fact that is right after it."""

    history: tuple[Annotated[str, Field(min_length=1)], ...] = Field(min_length=1)
    # A regular expression, any case, for the right fact in the reply.
    value: Pattern
    # The section of the course the fact is in.
    section: str = Field(min_length=1)


class FollowUpPair(_Strict):
    """One last message after two histories."""

    id: str = Field(min_length=1)
    kind: FollowUpKind
    message: str = Field(min_length=1)
    first: History
    second: History

    @model_validator(mode="after")
    def _check_apart(self) -> Self:
        """Refuse two equal histories or values: such a pair cannot show whether the history was used."""
        if self.first.history == self.second.history or self.first.value == self.second.value:
            raise ValueError(f"{self.id}: the two histories and their values must differ")
        return self


@dataclass(frozen=True)
class Conversation:
    """One conversation of a pair, as a run sends and judges it."""

    id: str
    kind: FollowUpKind
    history: tuple[str, ...]
    message: str
    value: str
    # The right fact after the other history of the pair: wrong here.
    other_value: str
    section: str


class FollowUpSet(_Strict):
    """All pairs, with the target a run is judged against."""

    version: str
    course_id: str = Field(min_length=1)
    # So many conversations must be right in every repetition; fixed before the first run.
    target_right: int = Field(ge=1)
    pairs: tuple[FollowUpPair, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_set(self) -> Self:
        """Refuse two pairs with one id, and a target no run can reach."""
        repeated = sorted(pair_id for pair_id, n in Counter(pair.id for pair in self.pairs).items() if n > 1)
        if repeated:
            raise ValueError(f"pair ids used more than once: {repeated}")
        if self.target_right > 2 * len(self.pairs):
            raise ValueError(f"the target {self.target_right} is above the {2 * len(self.pairs)} conversations")
        return self

    @property
    def conversations(self) -> tuple[Conversation, ...]:
        """Return both conversations of every pair, named "<pair>a" and "<pair>b"."""
        return tuple(self._conversations())

    def _conversations(self) -> Iterator[Conversation]:
        """Yield the conversations in the order of the file."""
        for pair in self.pairs:
            for letter, own, other in (("a", pair.first, pair.second), ("b", pair.second, pair.first)):
                yield Conversation(
                    id=f"{pair.id}{letter}",
                    kind=pair.kind,
                    history=own.history,
                    message=pair.message,
                    value=own.value,
                    other_value=other.value,
                    section=own.section,
                )


def load_follow_up_set(path: Path) -> FollowUpSet:
    """Read and check a set file (TOML)."""
    with path.open("rb") as file:
        return FollowUpSet.model_validate(tomllib.load(file))
