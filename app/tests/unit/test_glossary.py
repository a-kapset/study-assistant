"""A course's glossary: reading its files, refusing unusable ones, and loading the terms with an ingestion."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from study_assistant.composition import build_app
from study_assistant.courses.models import CourseManifest
from study_assistant.glossary.terms import GlossaryError, GlossaryTerm, read_course_glossary
from study_assistant.settings import CoursesSettings, Settings

from .conftest import FakeCorpusStore, FakeDatabase, FakeEmbedder, FakeExamStore, FakeGlossaryStore

# The repository's own course folder: app/tests/unit/<this file> -> repository root.
REPO_COURSES = Path(__file__).resolve().parents[3] / "courses"
GLOSSARY_FILE = "terms.jsonl"


def _manifest(*glossary_files: str) -> CourseManifest:
    """A course with one text source and the given glossary files, in this order."""
    sources: list[dict[str, str]] = [{"file": "text.pdf", "role": "material", "authority": "primary"}]
    sources += [{"file": file, "role": "glossary", "authority": "primary"} for file in glossary_files]
    return CourseManifest.model_validate(
        {
            "id": "river_board",
            "title": "The river board",
            "description": "A course used only by this test.",
            "language": "en",
            "structure": {"section_heading": r"^Part (?P<id>\d+) (?P<title>.+)$"},
            "sources": sources,
        }
    )


def _line(term: str, *synonyms: str) -> str:
    """One valid glossary line for a term with these synonyms."""
    return json.dumps({"term": term, "synonyms": synonyms, "definition": f"What {term} means."})


def _write(folder: Path, name: str, *lines: str) -> None:
    """Write a glossary file with these lines."""
    (folder / name).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


@pytest.mark.covers("US-024", "AC-2")
def test_terms_of_every_glossary_file_are_read_with_their_names_and_file(tmp_path: Path) -> None:
    """Two glossary files; one term has a synonym, and a synonym that repeats the term in capitals. Expects both
    terms with their names in the compared form, each name once, and the file each comes from.

    Catches a reader that stops after the first file, loses the synonyms, refuses a harmless repeat, or names the
    wrong source.
    """
    _write(tmp_path, "rules.jsonl", _line("Blue  Ferry", "BF", "BLUE FERRY"))
    _write(tmp_path, "boards.jsonl", _line("Lock"))

    terms = read_course_glossary(_manifest("rules.jsonl", "boards.jsonl"), tmp_path)

    expected = (
        GlossaryTerm("Blue  Ferry", ("blue ferry", "bf"), "What Blue  Ferry means.", "rules.jsonl"),
        GlossaryTerm("Lock", ("lock",), "What Lock means.", "boards.jsonl"),
    )
    assert terms == expected, f"the terms read are {terms}"


@pytest.mark.covers("US-024", "AC-2")
def test_a_name_shared_by_two_terms_is_refused(tmp_path: Path) -> None:
    """The second file gives "lock" as a synonym of another term, in other letters. Expects an error with the file,
    the line and the term that has the name.

    Catches names compared only inside one file, or before letter case is levelled: a lookup of "lock" would then
    return whichever of the two definitions the database gives first.
    """
    _write(tmp_path, "rules.jsonl", _line("Lock"))
    _write(tmp_path, "boards.jsonl", _line("Ferry"), _line("Gate", "LOCK"))

    with pytest.raises(GlossaryError) as error:
        read_course_glossary(_manifest("rules.jsonl", "boards.jsonl"), tmp_path)

    message = str(error.value)
    assert "boards.jsonl, line 2" in message and "'Lock'" in message, f"place or owner missing: {message}"


@pytest.mark.covers("US-024", "AC-2")
@pytest.mark.parametrize(
    "line",
    [
        pytest.param('{"term": "Gate"', id="cut-off"),
        pytest.param('{"term": "Gate", "definition": "A gate.", "synonym": ["door"]}', id="misspelt-field"),
        pytest.param('{"term": "Gate", "definition": "  "}', id="blank-definition"),
    ],
)
def test_an_unusable_line_is_refused_with_its_place(tmp_path: Path, line: str) -> None:
    """The second line is broken JSON, has a misspelt field, or a definition of spaces only. Expects an error naming
    the file and the line.

    Catches a reader that skips such a line: the term would later be answered with "not in the glossary", and
    nobody would know that its line was lost.
    """
    _write(tmp_path, GLOSSARY_FILE, _line("Lock"), line)

    with pytest.raises(GlossaryError) as error:
        read_course_glossary(_manifest(GLOSSARY_FILE), tmp_path)

    assert f"{GLOSSARY_FILE}, line 2" in str(error.value), f"the message must name the place: {error.value}"


def _ingest(
    settings: Settings,
    db: FakeDatabase,
    corpus: FakeCorpusStore,
    embedder: FakeEmbedder,
    glossary: FakeGlossaryStore,
    root: Path,
    *lines: str,
) -> tuple[int, dict[str, object]]:
    """Ingest the demo course, extended by a glossary file with these lines, through the admin endpoint; return the
    status and the body. A call without lines leaves the listed file missing."""
    folder = root / "demo"
    folder.mkdir()
    for name in ("course.yaml", "vardolin_rules.pdf"):
        (folder / name).write_bytes((REPO_COURSES / "demo" / name).read_bytes())
    with (folder / "course.yaml").open("a", encoding="utf-8", newline="\n") as manifest:
        manifest.write(f"  - file: {GLOSSARY_FILE}\n    role: glossary\n    authority: primary\n")
    if lines:
        _write(folder, GLOSSARY_FILE, *lines)
    courses = CoursesSettings(manifest_dir=root, source_dir=root, enabled=("demo",))
    configured = settings.model_copy(update={"courses": courses})
    app = build_app(configured, db, corpus, embedder, exam_store=FakeExamStore(), glossary_store=glossary)
    with TestClient(app) as client:
        key = settings.admin.api_key.get_secret_value()
        response = client.post("/v1/admin/courses/demo/ingest", headers={"X-Admin-Key": key})
    body: dict[str, object] = response.json()
    return response.status_code, body


@pytest.mark.covers("US-024", "AC-2")
def test_ingestion_loads_the_glossary_and_reports_its_size(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_store: FakeCorpusStore,
    fake_embedder: FakeEmbedder,
    fake_glossary_store: FakeGlossaryStore,
    tmp_path: Path,
) -> None:
    """Ingests a course whose glossary has two terms and expects them stored under the course and counted.

    Catches an ingestion that forgets the glossary: after a clean start every lookup would find nothing.
    """
    lines = (_line("Lock"), _line("Gate"))
    status, body = _ingest(settings, fake_db, fake_store, fake_embedder, fake_glossary_store, tmp_path, *lines)

    stored = [term.term for term in fake_glossary_store.terms.get("demo", ())]
    seen = (status, body.get("glossary_terms"), stored)
    assert seen == (200, 2, ["Lock", "Gate"]), f"expected both terms stored and counted, got {seen}"


@pytest.mark.covers("US-024", "AC-2")
@pytest.mark.parametrize("lines", [(), ('{"term": "Gate"}',)], ids=["missing-file", "broken-line"])
def test_an_unusable_glossary_stops_ingestion_before_anything_is_written(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_store: FakeCorpusStore,
    fake_embedder: FakeEmbedder,
    fake_glossary_store: FakeGlossaryStore,
    tmp_path: Path,
    lines: tuple[str, ...],
) -> None:
    """The manifest lists a glossary file that is missing or has a line without a definition. Expects a 422
    "glossary_invalid" that names the file, with neither the corpus nor the glossary written.

    Catches a half-done ingestion, and a missing file taken for an empty glossary.
    """
    status, body = _ingest(settings, fake_db, fake_store, fake_embedder, fake_glossary_store, tmp_path, *lines)

    error = body.get("error")
    assert status == 422 and isinstance(error, dict), f"an unusable glossary must be a 422, got {status}: {body}"
    assert error["code"] == "glossary_invalid" and GLOSSARY_FILE in error["message"], f"code or file wrong: {error}"
    written = (fake_store.writers_opened, fake_glossary_store.terms)
    assert written == (0, {}), f"nothing may be written before the glossary is read, got {written}"
