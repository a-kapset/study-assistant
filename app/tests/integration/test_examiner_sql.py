"""The whole examiner on a real PostgreSQL: the app as it is built for the stack, with only the model's provider played
by a script. The unit tests replace the database, so they cannot show which role a model's SQL really runs as."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx2
import pytest
from pydantic import SecretStr

from study_assistant.composition import build_app
from study_assistant.examiner.tools import QUERY_TOOL, START_TOOL, SUBMIT_TOOL
from study_assistant.exams.repository import PostgresExamStore
from study_assistant.ingest.repository import PostgresCorpusStore
from study_assistant.settings import AdminSettings, CoursesSettings, ProgressRoleSettings, Settings

from ..unit.conftest import (
    ADMIN_KEY,
    EMBEDDING_SERVICE,
    LLM,
    OPENAI,
    RERANK,
    FakeDecisionModel,
    ScriptedProvider,
    ScriptStep,
    responses_api_reply,
    tool_calls_reply,
    tool_outputs,
)
from ..unit.test_examiner import BANK
from .conftest import APP_ROLE, APP_ROLE_PASSWORD, EMBEDDING, PROGRESS_ROLE_PASSWORD

if TYPE_CHECKING:
    from study_assistant.db import PostgresDatabase

    from .conftest import FixedLengthEmbedder, MigratedDatabase

pytestmark = [pytest.mark.database, pytest.mark.anyio]

# The repository's own course folder: app/tests/integration/<this file> -> repository root.
REPO_COURSES = Path(__file__).resolve().parents[3] / "courses"
DONE = responses_api_reply([{"type": "output_text", "text": "Done.", "annotations": []}])


@pytest.mark.covers("US-025", "AC-6", "AC-7", "AC-8")
async def test_the_apps_examiner_queries_as_the_role_of_the_progress_views(
    postgres: MigratedDatabase, app_database: PostgresDatabase, embedder: FixedLengthEmbedder
) -> None:
    """Lets two learners each start a session and answer its first question by message. Then the model of one of them
    counts the rows of the answer table, which the app's own role may read, and of the answer view. Expects the first
    query "denied" and the second to give the learner's own answer only. Catches an app built with its own role for
    the model's SQL: the first query would return the answers of everybody."""
    async with PostgresCorpusStore(app_database).course_writer("demo", embedder.space) as writer:
        await writer.save_course("Demo", "en")
    await PostgresExamStore(app_database).replace_bank("demo", BANK)
    settings = Settings(
        db=postgres.settings(APP_ROLE, APP_ROLE_PASSWORD),
        progress_role=ProgressRoleSettings(password=SecretStr(PROGRESS_ROLE_PASSWORD)),
        courses=CoursesSettings(manifest_dir=REPO_COURSES, source_dir=REPO_COURSES, enabled=("demo",)),
        embedding=EMBEDDING,
        embedding_service=EMBEDDING_SERVICE,
        rerank=RERANK,
        llm=LLM,
        openai=OPENAI,
        admin=AdminSettings(api_key=SecretStr(ADMIN_KEY)),
    )
    provider = ScriptedProvider(DONE)
    app = build_app(
        settings, embedder=embedder, chat_model=provider.model(settings), decision_model=FakeDecisionModel()
    )

    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://app") as client,
    ):

        async def send(key: str, *script: ScriptStep, **more: object) -> dict[str, Any]:
            """Send one message of the learner with this key while the model follows ``script``."""
            provider.steps, provider.requests = script, []
            body = {"course_id": "demo", "message": "Hello"} | more
            response = await client.post("/v1/examiner", json=body, headers={"Authorization": f"Bearer {key}"})
            assert response.status_code == 200, f"a message was answered {response.status_code}: {response.text}"
            reply: dict[str, Any] = response.json()
            return reply

        keys = []
        for _ in range(2):
            registered = await client.post("/v1/admin/learners", headers={"X-Admin-Key": ADMIN_KEY})
            keys.append(registered.json()["api_key"])
            started = await send(keys[-1], tool_calls_reply((START_TOOL, {})), DONE)
            named = {"session_id": started["session_id"], "item_id": BANK[0].id, "message": "b"}
            await send(keys[-1], tool_calls_reply((SUBMIT_TOOL, {"selected": ["b"]})), DONE, **named)

        asked = [
            tool_calls_reply((QUERY_TOOL, {"query": f"SELECT count(*) FROM {source}"}))
            for source in ("exam_answers", "learner_answers")
        ]
        reply = await send(keys[0], *asked, DONE)

    statuses = [call["status"] for call in reply["tool_calls"]]
    assert statuses == ["denied", "ok"], f"the table and the view were answered {statuses}"
    shown = tool_outputs(provider.requests[-1])[-1]
    assert shown.endswith("\n[1]\n</rows>"), f"the learner has one answer, the view gave {shown!r}"
