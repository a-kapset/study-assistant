"""The definition of a run of the relation "a text PDF and its scan": which document, which questions, and whether
the answers are judged.

The document is given in one of two ways:

- ``pages``: invented pages written in the file, with questions written for them, each naming the page that answers
  it. The pages are made into a text PDF and into a scan by the harness, so the run needs nothing but this file;
- ``source``: pages of a source file of the stack's local course, and a Q&A set of that course. The questions are
  the answerable questions of the set whose answer section lies on these pages; the pages that answer each one are
  read from the course as the app stored it. The source file stays on the local machine.
"""

import tomllib
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalharness.testdata.uploads import scan_misfit


class _Strict(BaseModel):
    """Base for the definition's records: an unknown or misspelt key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class WrittenQuestion(_Strict):
    """A question about the written pages and the page that answers it, counted from 1."""

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    page: int = Field(ge=1)


class CourseSource(_Strict):
    """Pages of a course source file, numbered as in the file, and the Q&A set the questions come from."""

    file: str = Field(min_length=1)
    pages: tuple[int, ...] = Field(min_length=1)
    qa_set: Path


class ScanSet(_Strict):
    """What one run of the relation is made on."""

    version: str = Field(min_length=1)
    course_id: str = Field(min_length=1)
    # The rubric of answers the judge uses; without it the answers are not asked for and not judged.
    rubric: Path | None = None
    pages: tuple[str, ...] = ()
    questions: tuple[WrittenQuestion, ...] = ()
    source: CourseSource | None = None

    @model_validator(mode="after")
    def _one_document(self) -> Self:
        """Refuse a definition that gives both kinds of document or neither, written questions without written
        pages, a question about a page the document does not have, two questions with one id, and a written page
        that is empty or would not fit on a scanned page."""
        if bool(self.pages) == (self.source is not None):
            raise ValueError("give either written pages or a course source, not both and not neither")
        if self.source is not None:
            if self.questions:
                raise ValueError("the questions of a course source come from its Q&A set; write none")
            return self
        if not self.questions:
            raise ValueError("written pages need written questions")
        ids = [question.id for question in self.questions]
        if len(set(ids)) != len(ids):
            raise ValueError("two questions have the same id")
        for question in self.questions:
            if question.page > len(self.pages):
                raise ValueError(f"{question.id} names page {question.page}; the document has {len(self.pages)}")
        for number, text in enumerate(self.pages, start=1):
            if not text.strip():
                raise ValueError(f"page {number} is empty; OCR on a page without text cannot be measured")
            misfit = scan_misfit(text)
            if misfit is not None:
                raise ValueError(f"page {number} does not fit on a scanned page: {misfit}")
        return self


def load_scan_set(path: Path) -> ScanSet:
    """Read and check a definition file."""
    return ScanSet.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
