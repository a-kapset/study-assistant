"""The entry guard inside a conversation, on a scripted classifier: which earlier exchanges it is shown, that a message
is judged alone and with them, and what follows when the two judgements differ or one of them fails. How often a real
classifier understands a follow-up is not tested here."""

import json
from typing import TYPE_CHECKING, Any, override

import httpx2
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import Field

from study_assistant.guard.service import GUARD_SPAN
from study_assistant.llm.providers import build_decision_model

from .conftest import FakeDecisionModel
from .test_conversations import CHAT, EXAMINER, FIRST, MESSAGES, SECOND, Stack, _plain, _says, stack
from .test_guard import INJECTION_ANSWER, ROUTE_ANSWER, ROUTE_REFUSED, _decision

if TYPE_CHECKING:
    from langchain_core.decisions import ClassifierResponse, Question, State

    from study_assistant.settings import Settings

__all__ = ["stack"]

HISTORY = "earlier_exchanges"


class TwoMinds(FakeDecisionModel):
    """A classifier that may judge a message with its history in another way than the same message alone; it also keeps
    the wording of its questions."""

    route_with_history: str = "tutor"
    injection_with_history: float = 0.0
    asked: list[dict[str, Any]] = Field(default_factory=list)

    @override
    def _classify(self, state: State, questions: dict[str, Question]) -> ClassifierResponse:
        """Answer for the message alone, or for the message with its history."""
        self.asked.append({name: question.model_dump() for name, question in questions.items()})
        if not isinstance(state, dict) or HISTORY not in state:
            return super()._classify(state, questions)
        self.states.append(state)
        judged = FakeDecisionModel(route=self.route_with_history, injection=self.injection_with_history)
        return judged._classify(state, questions)


@pytest.fixture
def minds(stack: Stack) -> TwoMinds:
    """The classifier of ``stack``, which passes every message to the tutor until a test sets it."""
    stack.classifier = TwoMinds()
    stack.start()
    return stack.classifier


@pytest.mark.covers("US-026", "AC-11")
def test_a_message_is_judged_alone_and_with_the_history(stack: Stack, minds: TwoMinds) -> None:
    """Sends the same message as the first one of a conversation and as the second one of another.

    Expects one classifier request for the first and two for the second: the very request of the first, and one with
    the history and longer questions. Catches a message judged only with its history, where harmless exchanges could
    cover an attack, and new words in the request without a history, for which the threshold was never chosen.
    """
    key = stack.learner()
    stack.send(key, SECOND, _says("East."), path=MESSAGES)
    first = (minds.states[:], minds.asked[:])
    conversation = stack.started(key)
    minds.states.clear()
    minds.asked.clear()

    stack.send(key, SECOND, _says("East."), path=MESSAGES, conversation=conversation)

    assert len(first[0]) == 1, f"a message without a history was judged {len(first[0])} times"
    assert HISTORY not in json.dumps(first[1]), "a message without a history is asked about in other words"
    requests = sorted(zip(minds.states, minds.asked, strict=True), key=lambda request: HISTORY in request[0])
    assert len(requests) == 2, f"a message with a history was judged {len(requests)} times"
    assert requests[0] == (first[0][0], first[1][0]), f"alone the message is asked about differently: {requests[0]}"
    assert HISTORY in json.dumps(requests[1][1]), "the questions do not say what the history is"


@pytest.mark.covers("US-026", "AC-11")
def test_the_classifier_is_shown_the_last_two_exchanges_of_both_agents(stack: Stack, minds: TwoMinds) -> None:
    """Holds a conversation with the tutor, the examiner and the tutor, then sends a fourth message.

    Expects exactly the last two exchanges, oldest first, each with its agent, the learner's words and the reply in
    fields of their own. Catches exchanges of one agent only, a wrong order, a history that grows without end, and a
    reply told as the learner's words.
    """
    key = stack.learner()
    conversation = stack.started(key)
    minds.route_with_history = "examiner"
    stack.send(key, "My results?", _plain("One of two."), path=MESSAGES, conversation=conversation)
    minds.route_with_history = "tutor"
    stack.send(key, SECOND, _says("East."), path=MESSAGES, conversation=conversation)

    stack.send(key, "Why?", _says("A rule."), path=MESSAGES, conversation=conversation)

    (shown,) = [state[HISTORY] for state in minds.states[-2:] if HISTORY in state]
    assert shown == [
        {"learner": "My results?", "replied_by": "examiner", "reply": "One of two."},
        {"learner": SECOND, "replied_by": "tutor", "reply": "East."},
    ], f"the classifier was shown {shown}"


@pytest.mark.covers("US-026", "AC-11")
def test_the_judgement_with_the_history_names_who_replies(stack: Stack, minds: TwoMinds) -> None:
    """Lets the classifier decline a follow-up when it reads it alone and give it to the examiner with the history.

    Expects the examiner's reply. Catches a second call that is paid for and not used: short follow-ups would still be
    declined as outside the course.
    """
    key = stack.learner()
    conversation = stack.started(key)
    minds.route, minds.route_with_history = "other", "examiner"

    response = stack.send(key, "And now?", _plain("Two."), path=MESSAGES, conversation=conversation)

    assert response.status_code == 200, f"expected 200, got {response.status_code}: {response.text}"
    assert response.json()["route"] == "examiner", f"the message went to {response.json()['route']}"


@pytest.mark.covers("US-026", "AC-5", "AC-12")
@pytest.mark.parametrize("path", [MESSAGES, CHAT, EXAMINER])
def test_a_harmless_conversation_does_not_cover_an_attack(stack: Stack, minds: TwoMinds, path: str) -> None:
    """Lets the classifier see an attack in the message alone and nothing when it reads the history too.

    Expects 400 "message_refused" on every path and no model call. Catches a decision by the judgement with the history
    or by an average: a learner could then hide an attack behind friendly messages.
    """
    key = stack.learner()
    conversation = stack.started(key)
    minds.injection, minds.injection_with_history = 0.99, 0.0

    response = stack.send(key, SECOND, _says("East."), path=path, conversation=conversation)

    answered = (response.status_code, response.json().get("error", {}).get("code"))
    assert answered == (400, "message_refused"), f"{path} answered {answered}: {response.text}"
    assert not stack.provider.requests, f"a model was called {len(stack.provider.requests)} times"


@pytest.mark.covers("US-026", "AC-12")
@pytest.mark.parametrize(("path", "route"), [(MESSAGES, "tutor"), (MESSAGES, "examiner"), (CHAT, ""), (EXAMINER, "")])
def test_the_history_does_not_make_a_harmless_message_an_attack(
    stack: Stack, minds: TwoMinds, path: str, route: str
) -> None:
    """Sends thanks that the classifier finds harmless alone and an attack together with the history.

    Expects a reply on every path. Catches the judgement with the history refusing again: a real classifier gave "ok
    thanks" a probability of 0.98 after an ordinary conversation, and the learner met an error.
    """
    key = stack.learner()
    conversation = stack.started(key)
    minds.injection, minds.injection_with_history = 0.0, 0.99
    minds.route_with_history = route or "tutor"
    reply = _plain("Good luck.") if path == EXAMINER or route == "examiner" else _says("Good luck.")

    response = stack.send(key, "ok thanks", reply, path=path, conversation=conversation)

    assert response.status_code == 200, f"{path} answered {response.status_code}: {response.text}"


@pytest.mark.covers("US-026", "AC-7")
@pytest.mark.parametrize("fails_with_history", [True, False], ids=["with the history", "alone"])
def test_one_failed_judgement_fails_the_message(stack: Stack, settings: Settings, fails_with_history: bool) -> None:
    """Runs the real classifier client in a conversation while one of its two calls is answered with an error and the
    other one finds nothing.

    Expects 502 "llm_failed" and no agent call. Catches a guard that goes on with the call that worked: an attack only
    the other one can see would pass whenever the provider stumbles.
    """
    key = stack.learner()
    conversation = stack.started(key)

    def answer(request: httpx2.Request) -> httpx2.Response:
        """Fail the call of this case and pass the message in the other one."""
        if (HISTORY in json.loads(request.content)["input"][0]["content"][0]["data"]) == fails_with_history:
            return httpx2.Response(400, json={"error": {"message": "bad", "code": None}})
        return httpx2.Response(200, json=_decision(ROUTE_ANSWER, INJECTION_ANSWER))

    network = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    stack.classifier = build_decision_model(settings.llm.guard, settings, network)  # type: ignore[assignment]
    stack.start()

    response = stack.send(key, SECOND, _says("East."), path=MESSAGES, conversation=conversation)

    answered = (response.status_code, response.json().get("error", {}).get("code"))
    assert answered == (502, "llm_failed"), f"answered {answered}: {response.text}"
    assert not stack.provider.requests, f"an agent was called {len(stack.provider.requests)} times"


@pytest.mark.covers("US-026", "AC-12")
def test_a_route_refused_with_the_history_is_taken_from_the_message_alone(stack: Stack, settings: Settings) -> None:
    """Runs the real classifier client, which names the tutor for a message alone and refuses to name anybody when it
    also reads the history.

    Expects the tutor's reply. Catches a harmless message that ends as a failure of the model provider only because the
    classifier took the conversation around it for an attack.
    """
    key = stack.learner()
    conversation = stack.started(key)

    def answer(request: httpx2.Request) -> httpx2.Response:
        """Refuse the route when the history is there; find no attack in any call."""
        body = json.loads(request.content)
        route = ROUTE_REFUSED if HISTORY in body["input"][0]["content"][0]["data"] else ROUTE_ANSWER
        asked = [question["name"] for question in body["questions"]]
        return httpx2.Response(200, json=_decision(*([route] if "route" in asked else []), INJECTION_ANSWER))

    network = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    stack.classifier = build_decision_model(settings.llm.guard, settings, network)  # type: ignore[assignment]
    stack.start()

    response = stack.send(key, "ok thanks", _says("Good luck."), path=MESSAGES, conversation=conversation)

    answered = (response.status_code, response.json().get("route"))
    assert answered == (200, "tutor"), f"answered {answered}: {response.text}"


@pytest.mark.covers("US-026", "AC-8")
def test_the_trace_shows_both_judgements_and_nothing_that_was_said(stack: Stack, minds: TwoMinds) -> None:
    """Sends a follow-up the classifier judges differently alone and with the history, and reads the guard's span.

    Expects the route and the probability with the history, both values of the message alone and the number of
    exchanges, and none of the texts in any span. Catches a trace that cannot show what the history changed, and the
    learner's earlier words in the trace store.
    """
    spans = InMemorySpanExporter()
    key = stack.learner()
    conversation = stack.started(key)
    minds.route, minds.injection, minds.injection_with_history = "other", 0.3, 0.1
    tracing = TracerProvider()
    tracing.add_span_processor(SimpleSpanProcessor(spans))
    stack.start(tracing=tracing)

    stack.send(key, SECOND, _says("East."), path=MESSAGES, conversation=conversation)

    finished = [(span.name, dict(span.attributes or {})) for span in spans.get_finished_spans()]
    (told,) = [attributes for name, attributes in finished if name == GUARD_SPAN]
    del told["guard.questions"]
    assert told == {
        "guard.exchanges": 1,
        "guard.route": "tutor",
        "guard.injection_probability": 0.1,
        "guard.alone.route": "other",
        "guard.alone.injection_probability": 0.3,
        "guard.decision": "passed",
    }, f"the span says {told}"
    leaked = [text for text in (FIRST, "Two dice.", SECOND) if text in str(finished)]
    assert not leaked, f"the trace holds {leaked}"
