"""A course's glossary files in the common format: one JSON object per line, one term per object.

Every course writes its glossary in this format, so the code that reads it knows no course. The files are checked
as a whole before anything is stored. A name may belong to one term only: a lookup by that name could otherwise
return the definition of another term.
"""

import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from study_assistant.courses.models import CourseManifest

type _Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class GlossaryError(ValueError):
    """A course's glossary cannot be used; the message names the file, the line and what is wrong."""


class GlossaryLine(BaseModel):
    """One line of a glossary file; an unknown or misspelt key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    term: _Text
    # Other names the term is found by, e.g. an abbreviation.
    synonyms: tuple[_Text, ...] = ()
    definition: _Text


@dataclass(frozen=True)
class GlossaryTerm:
    """A term of a course, ready to be stored."""

    term: str
    # The compared forms of the term's name and its synonyms; the first one, the term's own, is its id.
    names: tuple[str, ...]
    definition: str
    source_file: str


def name_key(name: str) -> str:
    """Return the form in which names are compared: letter case, extra spaces and the way an accented letter is
    encoded make no difference."""
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


def read_course_glossary(manifest: CourseManifest, course_dir: Path) -> tuple[GlossaryTerm, ...]:
    """Read the glossary files of a course from ``course_dir`` in manifest order; a course without one gives no terms.

    The first file that cannot be read, or holds an unusable line, stops the reading, and so does a name that two
    terms of the course share. Blank lines are skipped.
    """
    terms: list[GlossaryTerm] = []
    owners: dict[str, str] = {}
    for source in manifest.sources:
        if source.role != "glossary":
            continue
        try:
            lines = (course_dir / source.file).read_text(encoding="utf-8").split("\n")
        except OSError as exc:
            raise GlossaryError(f"{source.file}: cannot read the file: {exc.strerror}") from exc
        except UnicodeDecodeError as exc:
            raise GlossaryError(f"{source.file}: the file is not UTF-8 text") from exc
        for number, text in enumerate(lines, start=1):
            if not text.strip():
                continue
            where = f"{source.file}, line {number}"
            line = _parse_line(where, text)
            # dict.fromkeys drops a synonym that differs from the term only in letter case, and keeps the order.
            names = tuple(dict.fromkeys(name_key(name) for name in (line.term, *line.synonyms)))
            for name in names:
                if name in owners:
                    raise GlossaryError(f"{where}: the name {name!r} already belongs to the term {owners[name]!r}")
                owners[name] = line.term
            terms.append(GlossaryTerm(line.term, names, line.definition, source.file))
    return tuple(terms)


def _parse_line(where: str, text: str) -> GlossaryLine:
    """Turn one line into a term; an error names the place and the fields, never the text of the glossary."""
    try:
        return GlossaryLine.model_validate_json(text)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'line'}: {error['msg']}"
            for error in exc.errors(include_input=False, include_url=False)
        )
        raise GlossaryError(f"{where}: {problems}") from exc
