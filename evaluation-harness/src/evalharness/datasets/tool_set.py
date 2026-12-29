"""The tool-selection set of a course: messages to the tutor, each labelled with the tools it needs.

The messages are written for the set, so the file is committed. It states before any run which result counts as good
enough.
"""

import tomllib
from collections import Counter
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# What the tutor must call before it replies; "either" means at least one of the two tools.
type Need = Literal["search", "glossary", "both", "either", "none"]


class _Strict(BaseModel):
    """Base for the set's records: an unknown or misspelt key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolTargets(_Strict):
    """The result a run must reach, fixed before the first run."""

    # Share of the messages that need the search for which it is called in every repetition.
    search_called_min: float = Field(gt=0, le=1)


class ToolCase(_Strict):
    """One message and the tools a good tutor calls for it."""

    id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    needs: Need
    # Whether calling a tool the message does not need is an error; None where both tools are fine anyway.
    extra_call: Literal["harmless", "error"] | None = None
    # The section a search for the message should reach; None when no single section answers it.
    gold_section: str | None = None
    # The ids of the glossary terms the message is about.
    gold_terms: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_extra_call(self) -> Self:
        """Refuse a label that leaves open how a call of the other tool counts, or that says it where both are fine."""
        if (self.extra_call is None) != (self.needs in ("both", "either")):
            raise ValueError(f"{self.id}: extra_call is given exactly when one of the tools is not needed")
        return self


class ToolSet(_Strict):
    """All messages of one course, with the target the run is judged against."""

    course_id: str = Field(min_length=1)
    targets: ToolTargets
    cases: tuple[ToolCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        """Refuse two cases with the same id: their results would be mixed up in a run record."""
        repeated = sorted(case_id for case_id, n in Counter(case.id for case in self.cases).items() if n > 1)
        if repeated:
            raise ValueError(f"case ids used more than once: {repeated}")
        return self


def load_tool_set(path: Path) -> ToolSet:
    """Read and check a tool-selection set file (TOML)."""
    with path.open("rb") as file:
        return ToolSet.model_validate(tomllib.load(file))
