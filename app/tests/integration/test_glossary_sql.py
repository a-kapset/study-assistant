"""Glossary terms against a real PostgreSQL, as the app's own role.

The unit tests use an in-memory store that assumes what the table and its queries do: a term is found by any of its
names in any letter case, only in its own course and only by a whole name, and loading a glossary replaces the old
one. These tests check those assumptions on the real table. Course rows are created the way ingestion creates them.
"""

from typing import TYPE_CHECKING

import pytest

from study_assistant.db import PostgresDatabase
from study_assistant.glossary.repository import FoundTerm, PostgresGlossaryStore
from study_assistant.glossary.terms import GlossaryTerm, name_key
from study_assistant.ingest.repository import PostgresCorpusStore

if TYPE_CHECKING:
    from .conftest import FixedLengthEmbedder

pytestmark = [pytest.mark.database, pytest.mark.anyio]

COURSE = "river_board"
OTHER_COURSE = "hill_board"


def _term(definition: str, *names: str) -> GlossaryTerm:
    """A term with this definition, named by the first name and found by all of them."""
    return GlossaryTerm(names[0], tuple(name_key(name) for name in names), definition, "terms.jsonl")


async def _store(
    database: PostgresDatabase, embedder: FixedLengthEmbedder, **glossaries: tuple[GlossaryTerm, ...]
) -> PostgresGlossaryStore:
    """The real glossary store with a course row and the given terms for every course named."""
    corpus = PostgresCorpusStore(database)
    store = PostgresGlossaryStore(database)
    for course_id, terms in glossaries.items():
        async with corpus.course_writer(course_id, embedder.space) as writer:
            await writer.save_course(f"Course {course_id}", "en")
        await store.replace_terms(course_id, terms)
    return store


@pytest.mark.covers("US-024", "AC-2")
@pytest.mark.parametrize("name", ["Blue Ferry", "BLUE  ferry", "bf"])
async def test_a_term_is_found_by_any_of_its_names_in_any_letter_case(
    app_database: PostgresDatabase, embedder: FixedLengthEmbedder, name: str
) -> None:
    """Stores a term with a synonym and looks it up by its name, by the name in other letters and spacing, and by
    the synonym in small letters. Expects the term with its id, definition and file each time.

    Catches a query that compares the names as written, or looks at the term's own name only.
    """
    store = await _store(app_database, embedder, river_board=(_term("A boat.", "Blue Ferry", "BF"),))

    found = await store.find(COURSE, name)

    expected = FoundTerm(term_id="blue ferry", term="Blue Ferry", definition="A boat.", source_file="terms.jsonl")
    assert found == expected, f"looking up {name!r} gave {found}"


@pytest.mark.covers("US-024", "AC-2")
@pytest.mark.parametrize("name", ["ferry", "blue ferry boat", "%", ""])
async def test_a_name_the_glossary_does_not_hold_finds_nothing(
    app_database: PostgresDatabase, embedder: FixedLengthEmbedder, name: str
) -> None:
    """Looks up a part of a stored name, a longer name, a pattern sign and an empty name; expects nothing.

    Catches a lookup by similarity or by part of a name: the learner would get another term's definition as if it
    were the one asked for.
    """
    store = await _store(app_database, embedder, river_board=(_term("A boat.", "Blue Ferry"),))

    found = await store.find(COURSE, name)

    assert found is None, f"looking up {name!r} must find nothing, got {found}"


@pytest.mark.covers("US-024", "AC-4")
async def test_a_term_is_found_only_in_its_own_course(
    app_database: PostgresDatabase, embedder: FixedLengthEmbedder
) -> None:
    """Two courses define "Lock" differently, and only the other one defines "Gate". Expects the first course's own
    definition of "Lock" and nothing for "Gate".

    Catches a query without the course: a learner would read a definition from a course they are not studying.
    """
    store = await _store(
        app_database,
        embedder,
        hill_board=(_term("A closed door.", "Lock"), _term("An opening.", "Gate")),
        river_board=(_term("A water step.", "Lock"),),
    )

    lock, gate = await store.find(COURSE, "lock"), await store.find(COURSE, "gate")

    seen = (lock.definition if lock else None, gate)
    assert seen == ("A water step.", None), f"the lookup left its course: {seen}"


@pytest.mark.covers("US-024", "AC-2")
async def test_loading_a_glossary_again_replaces_only_that_courses_terms(
    app_database: PostgresDatabase, embedder: FixedLengthEmbedder
) -> None:
    """Loads a changed glossary into one of two courses: one term gone, one with a new definition. Expects the new
    state in that course and the other course's term untouched.

    Catches a loader that only adds (a removed term stays, a changed one fails on the key) and one that empties the
    table for every course.
    """
    old = (_term("Old meaning.", "Lock"), _term("An opening.", "Gate"))
    store = await _store(app_database, embedder, river_board=old, hill_board=old)

    await store.replace_terms(COURSE, (_term("New meaning.", "Lock"),))

    found = [await store.find(COURSE, "lock"), await store.find(COURSE, "gate"), await store.find(OTHER_COURSE, "gate")]
    definitions = [term.definition if term else None for term in found]
    assert definitions == ["New meaning.", None, "An opening."], f"after the reload the lookups gave {definitions}"
