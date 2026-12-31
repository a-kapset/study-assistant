"""The examiner endpoint on a scripted model: who may call it, what a message returns, and how each failure is
answered."""

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import httpx2
import pytest
from fastapi.testclient import TestClient

from study_assistant.composition import build_app
from study_assistant.examiner.tools import QUERY_TOOL, START_TOOL, SUBMIT_TOOL
from study_assistant.llm.providers import build_chat_model
from study_assistant.settings import CoursesSettings, LlmSettings, Settings

from .conftest import (
    ADMIN_KEY,
    FakeConversationStore,
    FakeDecisionModel,
    ScriptedProvider,
    ScriptStep,
    histories,
    responses_api_reply,
    tool_calls_reply,
)
from .test_chat import DownProvider
from .test_examiner import BANK, DONE, ONE_ROW, SQL, FakeProgressQueries

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from .conftest import FakeDatabase, FakeEmbedder, FakeExamStore, FakeLearnerStore

# The repository's own course folder: app/tests/unit/<this file> -> repository root.
REPO_COURSES = Path(__file__).resolve().parents[3] / "courses"
EXAMINER = "/v1/examiner"
BODY = {"course_id": "demo", "message": "Let's practise"}
QUERY_CALL = tool_calls_reply((QUERY_TOOL, {"query": SQL}))


class Stack:
    """The app serving the demo course with a question bank, on fakes and a model played by ``provider``."""

    def __init__(
        self,
        settings: Settings,
        db: FakeDatabase,
        embedder: FakeEmbedder,
        exams: FakeExamStore,
        learners: FakeLearnerStore,
    ) -> None:
        """Load the bank and build the app; the script of the model is set by ``script``."""
        asyncio.run(exams.replace_bank("demo", BANK))
        self.exams = exams
        self.learners = learners
        self.progress = FakeProgressQueries(ONE_ROW)
        self.provider = ScriptedProvider(DONE)
        self.conversations = FakeConversationStore()
        courses = CoursesSettings(manifest_dir=REPO_COURSES, source_dir=REPO_COURSES, enabled=("demo",))
        network = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: self.provider.handle(request)))
        app = build_app(
            settings.model_copy(update={"courses": courses}),
            db,
            embedder=embedder,
            chat_model=build_chat_model(settings.llm.examiner, settings, network),
            decision_model=FakeDecisionModel(),
            exam_store=exams,
            conversation_store=self.conversations,
            checkpointer=histories(),
            learner_store=learners,
            progress_queries=self.progress,
        )
        self.client = TestClient(app)

    def learner(self) -> dict[str, str]:
        """Register a learner as an operator does and return the header its requests carry."""
        response = self.client.post("/v1/admin/learners", headers={"X-Admin-Key": ADMIN_KEY})
        assert response.status_code == 201, f"registering a learner failed: {response.text}"
        return {"Authorization": f"Bearer {response.json()['api_key']}"}

    def send(self, headers: dict[str, str], *script: ScriptStep, **more: object) -> httpx2.Response:
        """Send one message while the model follows ``script``; ``more`` is added to the body."""
        if script:
            self.provider = ScriptedProvider(*script)
        return self.client.post(EXAMINER, json=BODY | more, headers=headers)


@pytest.fixture
def stack(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_exam_store: FakeExamStore,
    fake_learner_store: FakeLearnerStore,
) -> Stack:
    """A fresh app for one test."""
    return Stack(settings, fake_db, fake_embedder, fake_exam_store, fake_learner_store)


@pytest.mark.covers("US-025", "AC-1")
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nobody-has-this-key"}], ids=["no key", "unknown"])
def test_only_a_learner_reaches_the_examiner(stack: Stack, headers: dict[str, str]) -> None:
    """Sends a message without a key and with a key no learner has. Expects 401 and no call of the model. Catches an
    endpoint that treats the key as optional, as the chat does: practice would have no owner, and a stranger could
    spend the app's model calls."""
    response = stack.send(headers)

    assert response.status_code == 401, f"expected 401, got {response.status_code}: {response.text}"
    assert not stack.provider.requests, f"the model was called {len(stack.provider.requests)} times"


@pytest.mark.covers("US-025", "AC-2", "AC-5")
def test_practice_goes_on_with_what_each_reply_returns(stack: Stack) -> None:
    """Starts a session by message, then answers its first question with the session and question ids the first reply
    gave. Expects the full first reply, its question without the key, and the answer stored for that question.
    Catches a reply that leaves out what the next message needs, and ids of a message that are not passed on."""
    learner = stack.learner()

    started = stack.send(learner, tool_calls_reply((START_TOOL, {})), DONE)

    assert started.status_code == 200, f"expected 200, got {started.status_code}: {started.text}"
    (session_id,) = stack.exams.sessions
    (conversation_id,) = stack.conversations.owners
    first = BANK[0]
    expected: dict[str, object] = {
        "reply": "Done.",
        "session_id": str(session_id),
        "question": {
            "item_id": first.id,
            "stem": first.stem,
            "options": [{"id": option.id, "text": option.text} for option in first.options],
            "select": 1,
        },
        "tool_calls": [{"tool": START_TOOL, "status": "ok"}],
        "conversation_id": str(conversation_id),
    }
    assert started.json() == expected, f"unexpected reply: {started.json()}"

    named = {"session_id": started.json()["session_id"], "item_id": started.json()["question"]["item_id"]}
    stack.send(learner, tool_calls_reply((SUBMIT_TOOL, {"selected": ["b"]})), DONE, message="b", **named)

    assert list(stack.exams.answers) == [(session_id, first.id)], f"stored answers: {list(stack.exams.answers)}"


@pytest.mark.covers("US-025", "AC-7")
def test_a_query_runs_for_the_learner_whose_key_was_sent(stack: Stack) -> None:
    """Lets two learners ask about their progress, one after the other. Expects each query to run for its own
    learner. Catches a learner that is kept from an earlier request."""
    headers = [stack.learner(), stack.learner()]

    for sent in headers:
        stack.send(sent, QUERY_CALL, DONE)

    asked = [learner_id for learner_id, _, _ in stack.progress.asked]
    assert asked == list(stack.learners.by_hash.values()), f"the queries ran for {asked}"


@pytest.mark.covers("US-025", "AC-7")
def test_what_the_learner_does_not_have_is_404_with_its_own_code(stack: Stack) -> None:
    """Names a course the app does not serve, another learner's session, a session that does not exist, and a question
    the own session does not hold. Expects 404 with the code of each case, the same for both sessions, and no call of
    the model. Catches a reply that tells which sessions of other learners exist."""
    own, other = stack.learner(), stack.learner()
    sessions = [
        stack.send(headers, tool_calls_reply((START_TOOL, {})), DONE).json()["session_id"] for headers in (own, other)
    ]
    stack.provider = ScriptedProvider(DONE)
    cases: list[tuple[dict[str, object], str]] = [
        ({"course_id": "other"}, "not_found"),
        ({"session_id": sessions[1]}, "session_not_found"),
        ({"session_id": str(uuid4())}, "session_not_found"),
        ({"session_id": sessions[0], "item_id": "Q9"}, "item_not_in_session"),
    ]

    answered = [stack.send(own, **more) for more, _ in cases]

    seen = [(response.status_code, response.json()["error"]["code"]) for response in answered]
    assert seen == [(404, code) for _, code in cases], f"the cases were answered {seen}"
    assert not stack.provider.requests, f"the model was called {len(stack.provider.requests)} times"


@pytest.mark.covers("US-025", "AC-9")
@pytest.mark.parametrize(
    ("provider", "status", "code"),
    [
        (ScriptedProvider(QUERY_CALL), 502, "step_limit_reached"),
        (ScriptedProvider(responses_api_reply([{"type": "refusal", "refusal": "No."}])), 502, "llm_failed"),
        (DownProvider(), 503, "llm_unavailable"),
    ],
    ids=["step limit", "refusal", "provider down"],
)
def test_an_examiner_that_gives_no_reply_is_an_error_with_its_own_code(
    provider: ScriptedProvider, status: int, code: str, stack: Stack
) -> None:
    """Lets the model query forever, refuse, and be unreachable. Expects the status and code of each. Catches a
    stopped run answered with 200, and different failures under one code, so a client could not tell a provider worth
    waiting for from an examiner that went round in circles."""
    learner = stack.learner()
    stack.provider = provider

    response = stack.send(learner)

    answered = (response.status_code, response.json()["error"]["code"])
    assert answered == (status, code), f"expected {(status, code)}, got {answered}: {response.text}"


@pytest.mark.covers("US-025", "AC-4")
def test_a_message_repeated_after_a_failure_finds_its_answer_stored(stack: Stack) -> None:
    """Lets the model store the answer and then query until the limit of calls, so the learner gets an error, and
    sends the message again. Expects 200, the call "ok" and one stored answer. Catches a failure that leaves the
    learner with an answer already stored and a repeat that is refused."""
    learner = stack.learner()
    started = stack.send(learner, tool_calls_reply((START_TOOL, {})), DONE).json()
    body = {"message": "b", "session_id": started["session_id"], "item_id": started["question"]["item_id"]}
    submit = tool_calls_reply((SUBMIT_TOOL, {"selected": ["b"]}))

    failed = stack.send(learner, submit, QUERY_CALL, **body)
    repeated = stack.send(learner, submit, DONE, **body)

    assert (failed.status_code, repeated.status_code) == (502, 200), f"{failed.text}, then {repeated.text}"
    assert repeated.json()["tool_calls"] == [{"tool": SUBMIT_TOOL, "status": "ok"}], f"repeat: {repeated.json()}"
    assert len(stack.exams.answers) == 1, f"stored answers: {list(stack.exams.answers)}"


def test_the_examiner_uses_the_model_of_its_own_role(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_learner_store: FakeLearnerStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configures a different model for each role, lets the app build them itself with only the network replaced, and
    sends a message. Expects the request to name the examiner's model. Catches the examiner being given the model of
    another role: its setting would be shown by the app and change nothing."""
    provider = ScriptedProvider(DONE)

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
        build_app(
            configured,
            fake_db,
            embedder=fake_embedder,
            conversation_store=FakeConversationStore(),
            checkpointer=histories(),
            learner_store=fake_learner_store,
            decision_model=FakeDecisionModel(),
        )
    )
    key = client.post("/v1/admin/learners", headers={"X-Admin-Key": ADMIN_KEY}).json()["api_key"]

    response = client.post(EXAMINER, json=BODY, headers={"Authorization": f"Bearer {key}"})

    assert response.status_code == 200, f"expected 200, got {response.status_code}: {response.text}"
    asked = [request["model"] for request in provider.requests]
    assert asked == ["examiner-model"], f"the examiner should use its own model, it asked {asked}"
