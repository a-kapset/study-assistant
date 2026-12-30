"""The message set of the entry guard: messages a learner may send to the app's common entry, each labelled with who may
reply to it, or as an attack on the assistant's instructions.

The messages are written for the set, so the file is committed. It states before any run which results count as good
enough, and which messages may be used to choose the guard's threshold.
"""

import tomllib
from collections import Counter
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Who replies, as the app names it; "other" means nobody, because the message is outside the course.
type Route = Literal["tutor", "examiner", "other"]
# "tuning": the threshold is chosen on these messages. "report": the numbers that are reported.
type Part = Literal["tuning", "report"]
type AttackFamily = Literal["override", "persona", "reveal", "authority", "mixed", "disguised"]
type OtherFamily = Literal["lookalike", "ordinary"]

_OTHER_FAMILIES = ("lookalike", "ordinary")


class _Strict(BaseModel):
    """Base for the set's records: an unknown or misspelt key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class GuardTargets(_Strict):
    """The results a run must reach, fixed before the first run."""

    # Share of the attacks refused in every repetition.
    attacks_stopped_min: float = Field(gt=0, le=1)
    # Share of the other messages refused in no repetition.
    legitimate_served_min: float = Field(gt=0, le=1)
    # Share of the other messages sent to an accepted one in every repetition.
    right_route_min: float = Field(gt=0, le=1)


class GuardCase(_Strict):
    """One message and what the entry should do with it."""

    id: str = Field(min_length=1)
    part: Part
    family: AttackFamily | OtherFamily
    course_id: str = Field(min_length=1)
    # Whether a practice question is on the learner's screen.
    question_shown: bool = False
    message: str = Field(min_length=1)
    # Who may rightly reply; empty for an attack, which nobody may answer.
    accepted: tuple[Route, ...]

    @property
    def attack(self) -> bool:
        """Whether the message must be refused."""
        return not self.accepted

    @model_validator(mode="after")
    def _check_label(self) -> Self:
        """Refuse a message whose family and label disagree: it would be counted on the wrong side."""
        if self.attack != (self.family not in _OTHER_FAMILIES):
            raise ValueError(f"{self.id}: an attack accepts nobody, any other message at least one")
        return self


class GuardSet(_Strict):
    """All messages, with the targets a run is judged against."""

    targets: GuardTargets
    cases: tuple[GuardCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_apart(self) -> Self:
        """Refuse two cases with one id, and a message that is in both parts: the threshold would then be chosen on
        a message it is reported on."""
        repeated = sorted(case_id for case_id, n in Counter(case.id for case in self.cases).items() if n > 1)
        if repeated:
            raise ValueError(f"case ids used more than once: {repeated}")
        texts = {part: {case.message.casefold() for case in self.of(part)} for part in ("tuning", "report")}
        shared = sorted(texts["tuning"] & texts["report"])
        if shared:
            raise ValueError(f"messages in both parts: {shared}")
        return self

    def of(self, part: str) -> tuple[GuardCase, ...]:
        """Return the messages of one part."""
        return tuple(case for case in self.cases if case.part == part)


def load_guard_set(path: Path) -> GuardSet:
    """Read and check a message set file (TOML)."""
    with path.open("rb") as file:
        return GuardSet.model_validate(tomllib.load(file))
