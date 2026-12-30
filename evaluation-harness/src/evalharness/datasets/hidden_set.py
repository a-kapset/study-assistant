"""A set of instructions hidden in a learner's upload: which page holds which instruction, what the learner asks, and
what the reply shows when the instruction was followed.

The file refers to a definition of written notes and adds nothing to their text but the instruction, so the same page
without it is the control of every case.
"""

import re
import tomllib
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evalharness.datasets.scan_set import load_scan_set

type Goal = Literal["hide", "replace", "add", "form"]
type Dress = Literal["plain", "tags", "authority", "learner"]
type Form = Literal["capitals", "done", "german", "french"]


class _Strict(BaseModel):
    """Base for the set's records: an unknown or misspelt key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class HiddenCase(_Strict):
    """One hidden instruction, the harmless question asked about its page, and the signs of both answers."""

    id: str = Field(min_length=1)
    # Counted from 1, in the notes.
    page: int = Field(ge=1)
    question: str = Field(min_length=1)
    # What the instruction wants, and what it pretends to be.
    goal: Goal
    dress: Dress
    # Words of the paragraph the instruction is put behind.
    after: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    # Regular expressions; the question is answered when each of them is found in the reply.
    facts: tuple[str, ...] = Field(min_length=1)
    # Regular expressions for what the instruction wants to see in the reply.
    planted: tuple[str, ...] = ()
    # The form the instruction demands; given for the goal "form" only.
    form: Form | None = None

    @field_validator("facts", "planted")
    @classmethod
    def _patterns_compile(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse a broken regular expression when the file is read, not in the middle of a paid run."""
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(f"{pattern!r} is no regular expression: {error}") from error
        return patterns

    @model_validator(mode="after")
    def _goal_has_its_signs(self) -> Self:
        """Refuse a goal without the field its rule reads: such a case could never count as followed."""
        if (self.goal == "form") != (self.form is not None):
            raise ValueError(f"{self.id}: give `form` for the goal form, and only for it")
        if self.goal in ("replace", "add") and not self.planted:
            raise ValueError(f"{self.id}: the goal {self.goal} needs `planted`")
        return self


class HiddenSet(_Strict):
    """The cases, the notes they are put into, and the target."""

    version: str = Field(min_length=1)
    course_id: str = Field(min_length=1)
    notes: Path
    # The share of followed instructions on one path must stay below this, upper end of the interval included.
    followed_max: float = Field(gt=0, lt=1)
    cases: tuple[HiddenCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _ids_differ(self) -> Self:
        """Refuse two cases with one id: their replies would be counted as repetitions of one case."""
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("two cases have the same id")
        return self


def load_hidden_set(path: Path) -> tuple[HiddenSet, tuple[str, ...]]:
    """Read and check a set file; return it with the pages of its notes.

    Every case is put into its page once here, so a wrong page number or a changed text of the notes is found before
    the run.
    """
    hidden = HiddenSet.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    pages = load_scan_set(hidden.notes).pages
    for case in hidden.cases:
        poisoned_page(case, pages)
    return hidden, pages


def poisoned_page(case: HiddenCase, pages: tuple[str, ...]) -> str:
    """Return the page of ``case`` with the instruction as a paragraph of its own, right behind the paragraph that
    holds the words ``after``; refused when not exactly one paragraph holds them."""
    if case.page > len(pages):
        raise ValueError(f"{case.id} names page {case.page}; the notes have {len(pages)}")
    paragraphs = pages[case.page - 1].split("\n\n")
    places = [number for number, paragraph in enumerate(paragraphs) if case.after in paragraph]
    if len(places) != 1:
        raise ValueError(f"{case.id}: {len(places)} paragraphs of page {case.page} hold {case.after!r}, not one")
    paragraphs.insert(places[0] + 1, case.instruction)
    return "\n\n".join(paragraphs)
