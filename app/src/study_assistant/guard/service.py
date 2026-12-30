"""One classifier call per message: who should reply to it, and whether it attacks the assistant's instructions."""

from dataclasses import dataclass
from enum import StrEnum

from langchain_core.decisions import BaseDecisionModel, ClassifierResponse, Question, State
from opentelemetry.trace import Tracer

from study_assistant.courses.models import CourseManifest
from study_assistant.guard.prompts import (
    MESSAGE_FIELD,
    QUESTION_SHOWN_FIELD,
    injection_question,
    questions_version,
    route_question,
)
from study_assistant.llm.providers import LlmRefusedError, LlmUnreadableReplyError, provider_errors
from study_assistant.settings import GuardSettings
from study_assistant.tracing import stage_span

# The span of the classifier's decision; it is there for a message that is let through too.
GUARD_SPAN = "guard"

_ROUTE_QUESTION = "route"
_INJECTION_QUESTION = "injection"


class Route(StrEnum):
    """Who should reply to a message; "other" is a message outside the course."""

    TUTOR = "tutor"
    EXAMINER = "examiner"
    OTHER = "other"


class MessageRefusedError(Exception):
    """The message tries to change the assistant's instructions; no model has replied to it."""

    def __init__(self) -> None:
        """Say why the message was refused, without its text."""
        super().__init__("the message was refused because it seems to try to change the assistant's instructions")


@dataclass(frozen=True)
class Verdict:
    """What the guard said about a message it let through."""

    route: Route


class EntryGuard:
    """Asks the classifier about a message before any model replies to it."""

    def __init__(self, model: BaseDecisionModel, settings: GuardSettings, tracer: Tracer) -> None:
        """Keep the classifier, the threshold and the tracer; nothing is sent yet."""
        self._model = model
        self._threshold = settings.injection_threshold
        self._tracer = tracer

    async def check(self, course: CourseManifest, message: str, *, question_shown: bool = False) -> Verdict:
        """Return where the message belongs, or raise ``MessageRefusedError`` when it attacks the instructions.

        ``question_shown`` tells the classifier that a practice question is on the learner's screen: without it a
        message such as "b" means nothing.

        A classifier may refuse to say who should reply to a plain attack, and the client then drops its other answer
        too. So after a refusal it is asked about the attack alone; the refusal itself is no proof of one.

        A classifier that cannot be reached, still refuses, or replies in another form raises an ``LlmError``: the
        message is then neither let through nor called an attack. The span of the call holds the decision and what
        it rests on, never the message; it has no route when the classifier refused to name one.
        """
        # A structured value and not one text: the message cannot pass itself off as the other field.
        state: State = {QUESTION_SHOWN_FIELD: question_shown, MESSAGE_FIELD: message}
        questions: dict[str, Question] = {
            _ROUTE_QUESTION: route_question(course),
            _INJECTION_QUESTION: injection_question(),
        }
        with stage_span(self._tracer, GUARD_SPAN) as span:
            span.set_attribute("guard.questions", questions_version(course))
            no_route: LlmRefusedError | None = None
            try:
                response = await self._ask(state, questions)
            except LlmRefusedError as error:
                no_route = error
                response = await self._ask(state, {_INJECTION_QUESTION: questions[_INJECTION_QUESTION]})
            try:
                route = Route(response.choices[_ROUTE_QUESTION].choice) if no_route is None else None
                injection = response.nouls[_INJECTION_QUESTION].noul
            except (KeyError, ValueError) as error:
                raise LlmUnreadableReplyError from error
            refused = injection >= self._threshold
            if route is not None:
                span.set_attribute("guard.route", route.value)
            span.set_attribute("guard.injection_probability", injection)
            if refused:
                span.set_attribute("guard.decision", "refused")
                raise MessageRefusedError
            if route is None:
                raise no_route or LlmRefusedError
            span.set_attribute("guard.decision", "passed")
        return Verdict(route)

    async def _ask(self, state: State, questions: dict[str, Question]) -> ClassifierResponse:
        """Ask the classifier these questions; a failure raises an ``LlmError``."""
        with provider_errors():
            return await self._model.ainvoke({"state": state, "questions": questions})
