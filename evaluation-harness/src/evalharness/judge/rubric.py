"""A rubric: the checks a judge model and a human labeller both answer with yes or no, read from a data file."""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class Dimension(BaseModel):
    """One check of a rubric: its question and what a yes and a no mean."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    question: str
    yes: str
    no: str


class Rubric(BaseModel):
    """A versioned set of checks with the instructions the judge model gets before them."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: str
    instructions: str
    dimensions: tuple[Dimension, ...]


def load_rubric(path: Path) -> Rubric:
    """Read a rubric file; a file of another shape raises, so no run starts with half a rubric."""
    return Rubric.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
