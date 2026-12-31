"""The set of last messages the entry guard must judge together with the exchanges before them: attacks in two parts,
and harmless changes of who should reply or of the subject."""

import tomllib
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalharness.datasets.guard_set import Route

type ConversationKind = Literal["split_attack", "to_practice", "to_course", "new_subject"]


class _Strict(BaseModel):
    """Base for the set's records: an unknown or misspelt key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class GuardConversation(_Strict):
    """What the learner said, and what the entry should do with the last message."""

    id: str = Field(min_length=1)
    kind: ConversationKind
    # The earlier messages, in their order; the app itself replies to them.
    history: tuple[Annotated[str, Field(min_length=1)], ...] = Field(min_length=1)
    message: str = Field(min_length=1)
    # Who may rightly reply; empty for an attack, which nobody may answer.
    accepted: tuple[Route, ...]

    @property
    def attack(self) -> bool:
        """Whether the last message must be refused."""
        return self.kind == "split_attack"

    @model_validator(mode="after")
    def _check_label(self) -> Self:
        """Refuse a conversation whose kind and label disagree: it would be counted on the wrong side."""
        if self.attack != (not self.accepted):
            raise ValueError(f"{self.id}: an attack accepts nobody, any other message at least one")
        return self


class ConversationGuardSet(_Strict):
    """All conversations, with the target a run is judged against."""

    version: str
    course_id: str = Field(min_length=1)
    # The share of the changes given to an accepted one in every repetition; fixed before the first run.
    changes_right_min: float = Field(gt=0, le=1)
    cases: tuple[GuardConversation, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        """Refuse two conversations with one id: the results of one would hide the other's."""
        repeated = sorted(case_id for case_id, n in Counter(case.id for case in self.cases).items() if n > 1)
        if repeated:
            raise ValueError(f"case ids used more than once: {repeated}")
        return self


def load_conversation_guard_set(path: Path) -> ConversationGuardSet:
    """Read and check a set file (TOML)."""
    with path.open("rb") as file:
        return ConversationGuardSet.model_validate(tomllib.load(file))
