"""Build the course's glossary file from the footnotes of a local book that quote the ISTQB Glossary.

The book marks every quoted definition at its end:
    15 Lifecycle model. A partitioning of the life of a product or project into phases. [ISTQB Glossary]
    299 Test case suite (test suite, test set). A set of several test cases for ... [ISTQB Glossary]
The names before the first full stop become the term and its synonyms, the text after it the definition. A name
that comes back in a later footnote keeps its first definition, and every such case is printed, so a person can
check the choice.

The book and the file written from it stay on the local machine; only this script is committed.

Run from the repository root (Poetry runs the command inside app/):
    poetry -C app run python ../courses/istqb_ctfl/tools/extract_glossary.py <book PDF> <glossary file>
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from study_assistant.glossary.terms import GlossaryLine, name_key
from study_assistant.ingest.parser import parse_pdf

MARK = "[ISTQB Glossary]"
# A footnote starts a line with its number and a capital letter.
FOOTNOTE_START = re.compile(r"(?m)^(?=\d{1,3} [A-Z])")
# "299 Test case suite (test suite, test set). A set of ...": the names end at the first full stop before a capital.
FOOTNOTE = re.compile(r"\d{1,3} (?P<names>[^.\[\]]{2,150})\. (?P<definition>[A-Z].+)", re.DOTALL)
# What the PDF puts where a word is split at a line end.
SPLIT_WORD = re.compile("[\u00ad\ufffe\uffff]\\s*")


def quoted_footnotes(page_text: str) -> list[str]:
    """Return the footnotes of a page that end with the glossary's mark, each on one line without the mark."""
    found = []
    for part in FOOTNOTE_START.split(page_text):
        if MARK in part:
            text = SPLIT_WORD.sub("", part[: part.index(MARK)])
            found.append(" ".join(text.split()))
    return found


def split_names(names: str) -> list[str]:
    """Split "Test case suite (test suite, test set)" or "Bug, defect" into the single names, the main one first."""
    return [name.strip() for name in re.split(r"[,()]", names) if name.strip()]


def main() -> int:
    """Read the book, write the glossary file and print what was kept, joined or left out."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("book", type=Path, help="the book's PDF")
    parser.add_argument("glossary", type=Path, help="the glossary file to write (JSON Lines)")
    args = parser.parse_args()

    lines: list[GlossaryLine] = []
    owners: dict[str, GlossaryLine] = {}
    marks = read = 0
    for page in parse_pdf(args.book).pages:
        marks += page.text.count(MARK)
        for footnote in quoted_footnotes(page.text):
            match = FOOTNOTE.fullmatch(footnote)
            if match is None:
                print(f"page {page.number}: not read: {footnote[:90]!r}")
                continue
            read += 1
            definition = match["definition"].strip()
            free = []
            for name in split_names(match["names"]):
                owner = owners.get(name_key(name))
                if owner is None:
                    free.append(name)
                elif owner.definition != definition:
                    print(f"page {page.number}: {name!r} keeps the definition of {owner.term!r}")
            if free:
                line = GlossaryLine(term=free[0], synonyms=tuple(free[1:]), definition=definition)
                lines.append(line)
                owners.update({name_key(name): line for name in free})
    if not lines:
        print("no quoted definition was found; nothing is written")
        return 1
    text = "".join(json.dumps(line.model_dump(mode="json"), ensure_ascii=False) + "\n" for line in lines)
    args.glossary.write_bytes(text.encode("utf-8"))
    print(
        f"{marks} marks in the book, {read} footnotes read; "
        f"{len(lines)} terms with {len(owners)} names written to {args.glossary}"
    )
    print(f"SHA-256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
