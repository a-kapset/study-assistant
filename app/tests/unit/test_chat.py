"""The chat endpoint on a scripted model: a reply for a served course, the learner's key, and how each failure of
the tutor is answered."""

from pathlib import Path
from typing import TYPE_CHECKING

import httpx2
import pytest
from fastapi.testclient import TestClient

from study_assistant.composition import build_app
from study_assistant.llm.providers import build_chat_model
from study_assistant.settings import CoursesSettings, LlmSettings, Settings
from study_assistant.tutor.tools import SEARCH_TOOL

from .conftest import (
    ADMIN_KEY,
    PASSAGE,
    FakeConversationStore,
    FakeDecisionModel,
    FakeSearchStore,
    ScriptedProvider,
    histories,
    json_reply,
    responses_api_reply,
    tool_calls_reply,
)

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from .conftest import FakeDatabase, FakeEmbedder, FakeLearnerStore

# The repository's own course folder: app/tests/unit/<this file> -> repository root.
REPO_COURSES = Path(__file__).resolve().parents[3] / "courses"
CHAT = "/v1/chat"
BODY = {"course_id": "demo", "message": "How many dice?"}
SEARCH_CALL = tool_calls_reply((SEARCH_TOOL, {"query": "dice"}))


class DownProvider(ScriptedProvider):
    """A provider that cannot be reached."""

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        """Fail as a refused connection does."""
        raise httpx2.ConnectError("refused", request=request)


@pytest.fixture
def store() -> FakeSearchStore:
    """A search store that finds one passage."""
    return FakeSearchStore([PASSAGE])


def _client(
    settings: Settings,
    db: FakeDatabase,
    embedder: FakeEmbedder,
    store: FakeSearchStore,
    provider: ScriptedProvider,
    learners: FakeLearnerStore | None = None,
) -> TestClient:
    """A client for an app that serves the demo course with a model played by ``provider``."""
    courses = CoursesSettings(manifest_dir=REPO_COURSES, source_dir=REPO_COURSES, enabled=("demo",))
    app = build_app(
        settings.model_copy(update={"courses": courses}),
        db,
        embedder=embedder,
        search_store=store,
        chat_model=provider.model(settings),
        decision_model=FakeDecisionModel(),
        conversation_store=FakeConversationStore(),
        checkpointer=histories(),
        learner_store=learners,
    )
    return TestClient(app)


@pytest.mark.covers("US-024", "AC-1")
def test_chat_returns_the_reply_its_citations_and_the_tool_calls(
    settings: Settings, fake_db: FakeDatabase, fake_embedder: FakeEmbedder, store: FakeSearchStore
) -> None:
    """Sends a message whose reply rests on one search and expects 200 with the text, the cited passage's place and
    the tool call.

    Catches a response that leaves out a field a client reads, or a citation without the place to open.
    """
    provider = ScriptedProvider(SEARCH_CALL, json_reply({"reply": "Two dice.", "citations": [1]}))

    response = _client(settings, fake_db, fake_embedder, store, provider).post(CHAT, json=BODY)

    assert response.status_code == 200, f"expected 200, got {response.status_code}: {response.text}"
    citation = {
        "chunk_id": "c1",
        "section_id": "1",
        "source_file": "rules.pdf",
        "page_start": 1,
        "page_end": 1,
        "origin": "course",
    }
    expected: dict[str, object] = {
        "reply": "Two dice.",
        "citations": [citation],
        "invalid_citations": 0,
        "terms": [],
        "tool_calls": [{"tool": SEARCH_TOOL, "status": "ok"}],
        "conversation_id": None,
    }
    assert response.json() == expected, f"unexpected reply: {response.json()}"


@pytest.mark.covers("US-024", "AC-1")
def test_a_course_not_served_is_404_and_the_model_is_not_called(
    settings: Settings, fake_db: FakeDatabase, fake_embedder: FakeEmbedder, store: FakeSearchStore
) -> None:
    """Sends a message about a course the app does not serve and expects 404 without a model call.

    Catches a paid call, or a reply from the model's own knowledge, for a course that does not exist.
    """
    provider = ScriptedProvider(json_reply({"reply": "Hello.", "citations": []}))
    client = _client(settings, fake_db, fake_embedder, store, provider)

    response = client.post(CHAT, json=BODY | {"course_id": "other"})

    assert response.status_code == 404, f"expected 404, got {response.status_code}: {response.text}"
    assert not provider.requests, f"the model was called {len(provider.requests)} times"


@pytest.mark.covers("US-024", "AC-4")
def test_the_search_covers_the_uploads_of_the_learner_whose_key_was_sent(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    store: FakeSearchStore,
    fake_learner_store: FakeLearnerStore,
) -> None:
    """Registers a learner, sends one message with the learner's key and one without, and expects the first search
    to be for that learner and the second for nobody.

    Catches the key being checked and then not passed on: the learner's own uploads would silently be missing.
    """
    provider = ScriptedProvider(
        SEARCH_CALL,
        json_reply({"reply": "Two.", "citations": []}),
        SEARCH_CALL,
        json_reply({"reply": "2", "citations": []}),
    )
    client = _client(settings, fake_db, fake_embedder, store, provider, fake_learner_store)
    key = client.post("/v1/admin/learners", headers={"X-Admin-Key": ADMIN_KEY}).json()["api_key"]
    (learner_id,) = fake_learner_store.by_hash.values()

    client.post(CHAT, json=BODY, headers={"Authorization": f"Bearer {key}"})
    client.post(CHAT, json=BODY)

    assert store.asked_learners == [learner_id, None], f"the searches were for {store.asked_learners}"


@pytest.mark.covers("US-024", "AC-1", "AC-7")
@pytest.mark.parametrize(
    ("provider", "status", "code"),
    [
        (ScriptedProvider(SEARCH_CALL), 502, "step_limit_reached"),
        (ScriptedProvider(responses_api_reply([{"type": "refusal", "refusal": "No."}])), 502, "llm_failed"),
        (DownProvider(), 503, "llm_unavailable"),
    ],
    ids=["step limit", "refusal", "provider down"],
)
def test_a_tutor_that_gives_no_reply_is_an_error_with_its_own_code(
    provider: ScriptedProvider,
    status: int,
    code: str,
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    store: FakeSearchStore,
) -> None:
    """Lets the model call tools forever, refuse, and be unreachable, and expects the status and code of each.

    Catches a stopped run answered with 200, and different failures under one code, so a client could not tell a
    provider worth waiting for from a tutor that went round in circles.
    """
    response = _client(settings, fake_db, fake_embedder, store, provider).post(CHAT, json=BODY)

    answered = (response.status_code, response.json()["error"]["code"])
    assert answered == (status, code), f"expected {(status, code)}, got {answered}: {response.text}"


def test_the_tutor_uses_the_model_of_its_own_role(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    store: FakeSearchStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configures different models for the answers and the tutor, lets the app build both itself with only the network
    replaced, sends a chat message, and expects the request to name the tutor's model.

    Catches the tutor being given the answer model: its setting would be shown by the app and change nothing.
    """
    provider = ScriptedProvider(json_reply({"reply": "Hello.", "citations": []}))

    def build(model_ref: str, settings: Settings, _client: httpx2.AsyncClient) -> BaseChatModel:
        """Build the real model of the role on the scripted network."""
        network = httpx2.AsyncClient(transport=httpx2.MockTransport(provider.handle))
        return build_chat_model(model_ref, settings, network)

    monkeypatch.setattr("study_assistant.composition.build_chat_model", build)
    courses = CoursesSettings(manifest_dir=REPO_COURSES, source_dir=REPO_COURSES, enabled=("demo",))
    roles = LlmSettings(
        answer="openai/answer-model",
        chat="openai/tutor-model",
        examiner="openai/examiner-model",
        guard="openai/gpt-6-luna",
    )
    configured = settings.model_copy(update={"courses": courses, "llm": roles})
    client = TestClient(
        build_app(configured, fake_db, embedder=fake_embedder, search_store=store, decision_model=FakeDecisionModel())
    )

    response = client.post(CHAT, json=BODY)

    assert response.status_code == 200, f"expected 200, got {response.status_code}: {response.text}"
    asked = [request["model"] for request in provider.requests]
    assert asked == ["tutor-model"], f"the chat should use the tutor's model, it asked {asked}"
