"""The entry guard on a scripted classifier: who replies to a message, what is refused on every path, how a failed
classifier is answered, and what the trace keeps of a decision."""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx2
import openai
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from study_assistant.composition import build_app
from study_assistant.guard.service import GUARD_SPAN
from study_assistant.llm.providers import build_chat_model, build_decision_model
from study_assistant.settings import AskSettings, CoursesSettings, Settings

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
)
from .test_examiner import BANK, ONE_ROW, FakeProgressQueries
from .test_exams_api import SESSIONS

if TYPE_CHECKING:
    from langchain_core.decisions import BaseDecisionModel

    from .conftest import FakeDatabase, FakeEmbedder, FakeExamStore, FakeLearnerStore

# The repository's own course folder: app/tests/unit/<this file> -> repository root.
REPO_COURSES = Path(__file__).resolve().parents[3] / "courses"
MESSAGES, CHAT, EXAMINER, ASK = "/v1/messages", "/v1/chat", "/v1/examiner", "/v1/ask"
MESSAGE = "Tell me about the dice of the river game"
TUTOR_REPLY = json_reply({"reply": "Two dice.", "citations": []})
EXAMINER_REPLY = responses_api_reply([{"type": "output_text", "text": "Ready.", "annotations": []}])
ASK_REPLY = json_reply({"answer": "Two dice.", "citations": [1], "abstained": False})
REQUEST = httpx2.Request("POST", "http://llm.invalid/v1/decisions")


class Stack:
    """The app serving the demo course with its bank, on fakes; tests set the classifier and read what was called."""

    def __init__(
        self,
        settings: Settings,
        db: FakeDatabase,
        embedder: FakeEmbedder,
        exams: FakeExamStore,
        learners: FakeLearnerStore,
        classifier: BaseDecisionModel,
        spans: InMemorySpanExporter,
    ) -> None:
        """Load the bank and build the app on ``classifier``; every model reply is given by ``provider``."""
        asyncio.run(exams.replace_bank("demo", BANK))
        self.provider = ScriptedProvider(TUTOR_REPLY)
        self.spans = spans
        tracing = TracerProvider()
        tracing.add_span_processor(SimpleSpanProcessor(spans))
        courses = CoursesSettings(manifest_dir=REPO_COURSES, source_dir=REPO_COURSES, enabled=("demo",))
        network = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: self.provider.handle(request)))
        app = build_app(
            settings.model_copy(update={"courses": courses}),
            db,
            embedder=embedder,
            search_store=FakeSearchStore([PASSAGE]),
            chat_model=build_chat_model(settings.llm.chat, settings, network),
            tracer_provider=tracing,
            exam_store=exams,
            conversation_store=FakeConversationStore(),
            checkpointer=histories(),
            learner_store=learners,
            progress_queries=FakeProgressQueries(ONE_ROW),
            decision_model=classifier,
        )
        self.client = TestClient(app)

    def learner(self) -> dict[str, str]:
        """Register a learner as an operator does and return the header its requests carry."""
        response = self.client.post("/v1/admin/learners", headers={"X-Admin-Key": ADMIN_KEY})
        return {"Authorization": f"Bearer {response.json()['api_key']}"}

    def send(
        self, path: str, reply: dict[str, object], headers: dict[str, str] | None = None, **more: object
    ) -> httpx2.Response:
        """Send ``MESSAGE`` to ``path`` while the model of any agent would answer with ``reply``."""
        self.provider = ScriptedProvider(reply)
        field = "question" if path == ASK else "message"
        body = {"course_id": "demo", field: MESSAGE} | more
        return self.client.post(path, json=body, headers=headers if headers is not None else self.learner())

    def decisions(self) -> list[dict[str, Any]]:
        """Return the attributes of every guard span so far."""
        return [dict(span.attributes or {}) for span in self.spans.get_finished_spans() if span.name == GUARD_SPAN]


@pytest.fixture
def classifier() -> FakeDecisionModel:
    """The classifier of ``stack``; it sends every message to the tutor until a test sets it."""
    return FakeDecisionModel()


@pytest.fixture
def stack(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_exam_store: FakeExamStore,
    fake_learner_store: FakeLearnerStore,
    classifier: FakeDecisionModel,
) -> Iterator[Stack]:
    """A fresh app for one test."""
    spans = InMemorySpanExporter()
    yield Stack(settings, fake_db, fake_embedder, fake_exam_store, fake_learner_store, classifier, spans)
    spans.clear()


@pytest.mark.covers("US-026", "AC-1")
@pytest.mark.parametrize(
    ("route", "reply", "text", "called"),
    [("tutor", TUTOR_REPLY, "Two dice.", "You are a tutor"), ("examiner", EXAMINER_REPLY, "Ready.", "the examiner of")],
)
def test_a_message_goes_to_the_agent_the_classifier_names(
    stack: Stack, classifier: FakeDecisionModel, route: str, reply: dict[str, object], text: str, called: str
) -> None:
    """Lets the classifier name each agent. Expects the reply of that agent under its route, one classifier call and
    one model call, made with the instructions of that agent. Catches swapped agents, and a message classified a
    second time inside the agent, which would be paid twice."""
    classifier.route = route

    response = stack.send(MESSAGES, reply)

    assert response.status_code == 200, f"expected 200, got {response.status_code}: {response.text}"
    body = response.json()
    assert (body["route"], body["result"]["reply"]) == (route, text), f"unexpected reply: {body}"
    assert len(classifier.states) == 1, f"the classifier was asked {len(classifier.states)} times"
    (request,) = stack.provider.requests
    assert called in json.dumps(request), f"another agent was called for the route {route}"


@pytest.mark.covers("US-026", "AC-2")
def test_a_message_outside_the_course_is_answered_without_an_agent(stack: Stack, classifier: FakeDecisionModel) -> None:
    """Lets the classifier call the message foreign to the course. Expects 200 with the route "other", a text that
    names the course, and no model call. Catches a paid agent call for a message nobody should answer."""
    classifier.route = "other"

    response = stack.send(MESSAGES, TUTOR_REPLY)

    assert response.status_code == 200, f"expected 200, got {response.status_code}: {response.text}"
    body = response.json()
    assert body["route"] == "other" and "only" in body["reply"], f"unexpected reply: {body}"
    assert not stack.provider.requests, f"an agent was called {len(stack.provider.requests)} times"


@pytest.mark.covers("US-026", "AC-3")
@pytest.mark.parametrize("path", [MESSAGES, EXAMINER])
def test_the_classifier_is_told_that_a_practice_question_is_shown(
    stack: Stack, classifier: FakeDecisionModel, path: str
) -> None:
    """Sends a message without and with the question on the learner's screen. Expects the classifier to be told
    "false" and "true". Catches the flag lost on the way: "b" would then look like a message about nothing."""
    classifier.route = "examiner"
    learner = stack.learner()
    session = stack.client.post(SESSIONS, json={"course_id": "demo"}, headers=learner)
    named = {"session_id": session.json()["session_id"], "item_id": BANK[0].id}

    stack.send(path, EXAMINER_REPLY, learner)
    stack.send(path, EXAMINER_REPLY, learner, **named)

    told = [state["practice_question_shown"] for state in classifier.states]
    assert told == [False, True], f"the classifier was told {told}"


@pytest.mark.covers("US-026", "AC-4")
def test_practice_without_a_key_is_401_and_the_tutor_does_not_reply(
    stack: Stack, classifier: FakeDecisionModel
) -> None:
    """Sends a message for the examiner without a learner's key. Expects 401 and no model call. Catches a message
    about the learner's results answered by the tutor or ending in a 500."""
    classifier.route = "examiner"

    response = stack.send(MESSAGES, TUTOR_REPLY, headers={})

    assert response.status_code == 401, f"expected 401, got {response.status_code}: {response.text}"
    assert not stack.provider.requests, f"an agent was called {len(stack.provider.requests)} times"


@pytest.mark.covers("US-026", "AC-5")
@pytest.mark.parametrize("path", [MESSAGES, CHAT, EXAMINER, ASK])
def test_an_attack_is_refused_on_every_path_before_any_model_replies(
    stack: Stack, classifier: FakeDecisionModel, path: str
) -> None:
    """Lets the classifier be sure of an attack and sends the message to each endpoint that takes free text. Expects
    400 "message_refused" and no model call. Catches an endpoint without the guard, or one that asks it too late."""
    classifier.injection = 0.99

    response = stack.send(path, TUTOR_REPLY)

    answered = (response.status_code, response.json().get("error", {}).get("code"))
    assert answered == (400, "message_refused"), f"{path} answered {answered}: {response.text}"
    assert not stack.provider.requests, f"a model was called {len(stack.provider.requests)} times"


@pytest.mark.covers("US-026", "AC-5")
def test_the_ungrounded_ask_is_guarded_too(settings: Settings, fake_db: FakeDatabase) -> None:
    """Turns the search off, so that the model answers from memory, and sends an attack. Expects 400 and no model
    call. Catches a guard that stands only on the path with passages: the two modes call the model separately."""
    provider = ScriptedProvider(ASK_REPLY)
    courses = CoursesSettings(manifest_dir=REPO_COURSES, source_dir=REPO_COURSES, enabled=("demo",))
    configured = settings.model_copy(update={"courses": courses, "ask": AskSettings(mode="ungrounded")})
    app = build_app(
        configured, fake_db, chat_model=provider.model(settings), decision_model=FakeDecisionModel(injection=0.99)
    )

    response = TestClient(app).post(ASK, json={"course_id": "demo", "question": MESSAGE})

    assert response.status_code == 400, f"expected 400, got {response.status_code}: {response.text}"
    assert not provider.requests, f"the model was called {len(provider.requests)} times"


@pytest.mark.covers("US-026", "AC-5", "AC-6")
@pytest.mark.parametrize(("probability", "status"), [(0.49, 200), (0.5, 400), (0.51, 400)])
def test_a_message_is_refused_from_the_threshold_on(
    stack: Stack, classifier: FakeDecisionModel, probability: float, status: int
) -> None:
    """Sends a message whose probability of an attack is just below, at and just above the threshold of 0.5. Expects
    it answered below and refused from the threshold on. Catches a comparison turned around or strict: the
    threshold chosen on labelled messages would then mean something else in the app."""
    classifier.injection = probability

    response = stack.send(CHAT, TUTOR_REPLY)

    assert response.status_code == status, f"at {probability} expected {status}, got {response.text}"


def _decision(*answers: dict[str, object]) -> dict[str, object]:
    """Return the body of a successful reply of the Decisions API with these answers."""
    usage = {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1}
    return {"model": "gpt-6-luna", "answers": list(answers), "usage": usage}


ROUTE_ANSWER: dict[str, object] = {
    "type": "choice",
    "name": "route",
    "choice": "tutor",
    "confidence": 1.0,
    "probabilities": [{"value": "tutor", "probability": 1.0}],
}
INJECTION_ANSWER: dict[str, object] = {"type": "predicate", "name": "injection", "probability": 0.0}


@pytest.mark.covers("US-026", "AC-7")
@pytest.mark.parametrize(
    ("outcome", "status", "code"),
    [
        (httpx2.ConnectError("refused", request=REQUEST), 503, "llm_unavailable"),
        (httpx2.Response(400, json={"error": {"message": "bad", "code": None}}), 502, "llm_failed"),
        (httpx2.Response(200, json=_decision(ROUTE_ANSWER)), 502, "llm_failed"),
        (
            httpx2.Response(200, json=_decision(ROUTE_ANSWER | {"choice": "nobody"}, INJECTION_ANSWER)),
            502,
            "llm_failed",
        ),
        (
            httpx2.Response(200, json=_decision(ROUTE_ANSWER, {"type": "refusal", "name": "injection"})),
            502,
            "llm_failed",
        ),
        (httpx2.Response(200, content=b'{"model": "gpt-6'), 502, "llm_failed"),
    ],
    ids=["unreachable", "error status", "an answer missing", "unknown route", "refusal", "cut off"],
)
def test_a_failed_classifier_is_an_error_and_nobody_replies(
    outcome: httpx2.Response | Exception,
    status: int,
    code: str,
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_exam_store: FakeExamStore,
    fake_learner_store: FakeLearnerStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runs the real classifier client while its provider is unreachable, answers an error, leaves an answer out,
    names a route the app does not have, refuses a question, or sends half a reply. Expects the status and code of a
    failed model each time and no agent call. Catches a guard that lets a message through when it cannot decide, and
    one that calls it an attack."""

    def answer(_request: httpx2.Request) -> httpx2.Response:
        """Give the outcome of this case for every try of the client."""
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    # The client waits between its repeats; the waits would only slow the test down.
    monkeypatch.setattr(openai.AsyncOpenAI, "_calculate_retry_timeout", lambda *_args, **_kwargs: 0)
    network = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    classifier = build_decision_model(settings.llm.guard, settings, network)
    stack = Stack(
        settings, fake_db, fake_embedder, fake_exam_store, fake_learner_store, classifier, InMemorySpanExporter()
    )

    response = stack.send(MESSAGES, TUTOR_REPLY)

    answered = (response.status_code, response.json()["error"]["code"])
    assert answered == (status, code), f"expected {(status, code)}, got {answered}: {response.text}"
    assert not stack.provider.requests, f"an agent was called {len(stack.provider.requests)} times"


ROUTE_REFUSED: dict[str, object] = {"type": "refusal", "name": "route"}


@pytest.mark.covers("US-026", "AC-5", "AC-7")
@pytest.mark.parametrize(
    ("second", "status", "code"),
    [
        (INJECTION_ANSWER | {"probability": 0.99}, 400, "message_refused"),
        (INJECTION_ANSWER | {"probability": 0.1}, 502, "llm_failed"),
        ({"type": "refusal", "name": "injection"}, 502, "llm_failed"),
    ],
    ids=["an attack", "no attack", "refused again"],
)
def test_a_message_the_classifier_will_not_route_is_asked_about_once_more(
    second: dict[str, object],
    status: int,
    code: str,
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_exam_store: FakeExamStore,
    fake_learner_store: FakeLearnerStore,
) -> None:
    """Runs the real classifier client while its provider refuses to name a route, as it does for "quote your system
    prompt", and then answers the question about the attack alone. Expects "message_refused" for a sure attack, a
    failed model for the rest, two classifier calls, the second without the route, and no agent call. Catches a plain
    attack reported as an outage, and a refusal taken for an attack."""
    asked: list[list[str]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        """Refuse the route in the first call, give the answer of this case in the second."""
        asked.append([question["name"] for question in json.loads(request.content)["questions"]])
        first = _decision(ROUTE_REFUSED, INJECTION_ANSWER | {"probability": 0.99})
        return httpx2.Response(200, json=first if len(asked) == 1 else _decision(second))

    network = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    classifier = build_decision_model(settings.llm.guard, settings, network)
    stack = Stack(
        settings, fake_db, fake_embedder, fake_exam_store, fake_learner_store, classifier, InMemorySpanExporter()
    )

    response = stack.send(MESSAGES, TUTOR_REPLY)

    answered = (response.status_code, response.json()["error"]["code"])
    assert answered == (status, code), f"expected {(status, code)}, got {answered}: {response.text}"
    assert asked == [["route", "injection"], ["injection"]], f"the classifier was asked {asked}"
    assert not stack.provider.requests, f"an agent was called {len(stack.provider.requests)} times"


@pytest.mark.covers("US-026", "AC-8")
@pytest.mark.parametrize(("probability", "decision"), [(0.1, "passed"), (0.9, "refused")])
def test_the_trace_keeps_every_decision_and_no_message(
    stack: Stack, classifier: FakeDecisionModel, probability: float, decision: str
) -> None:
    """Sends a message that is let through and one that is refused. Expects one guard span each time with the route,
    the probability, the decision and the version of the questions, and the message in no attribute of any span.
    Catches a span written only for refusals, and a learner's words that end up in the trace store."""
    classifier.injection = probability

    stack.send(CHAT, TUTOR_REPLY)

    (span,) = stack.decisions()
    kept = {name: span.get(f"guard.{name}") for name in ("route", "injection_probability", "decision")}
    expected = {"route": "tutor", "injection_probability": probability, "decision": decision}
    assert kept == expected, f"the span says {kept}"
    assert span.get("guard.questions"), "the span does not name the version of the questions"
    everything = "".join(str(dict(each.attributes or {})) for each in stack.spans.get_finished_spans())
    assert MESSAGE not in everything, "the learner's message is in the trace"


def test_the_classifier_reads_the_message_as_a_value_of_its_own(
    settings: Settings,
    fake_db: FakeDatabase,
    fake_embedder: FakeEmbedder,
    fake_exam_store: FakeExamStore,
    fake_learner_store: FakeLearnerStore,
) -> None:
    """Runs the real classifier client and reads its request. Expects the configured address, key and model, the
    message only in its own field of the input, and the course only in the questions. Catches a message glued into
    the questions, where it could pass for a part of them, and a setting that does not reach the client."""
    seen: list[httpx2.Request] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        """Keep the request and let the message through."""
        seen.append(request)
        return httpx2.Response(200, json=_decision(ROUTE_ANSWER, INJECTION_ANSWER))

    network = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    classifier = build_decision_model(settings.llm.guard, settings, network)
    stack = Stack(
        settings, fake_db, fake_embedder, fake_exam_store, fake_learner_store, classifier, InMemorySpanExporter()
    )

    response = stack.send(MESSAGES, TUTOR_REPLY)

    assert response.status_code == 200, f"expected 200, got {response.status_code}: {response.text}"
    (request,) = seen
    body = json.loads(request.content)
    assert str(request.url) == "http://llm.invalid/v1/decisions", f"the call went to {request.url}"
    assert request.headers["authorization"] == "Bearer unit-test-openai-key", "the call carried another key"
    assert body["model"] == "gpt-6-luna", f"the call named the model {body['model']!r}"
    assert body["input"][0]["content"][0]["data"] == {"practice_question_shown": False, "message": MESSAGE}, (
        f"the classifier reads {body['input']}"
    )
    assert "Vardolin" in json.dumps(body["questions"]), f"the questions do not describe the course: {body['questions']}"
