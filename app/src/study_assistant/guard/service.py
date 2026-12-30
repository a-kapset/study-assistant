"""One classifier call per message: who should reply to it, and whether it attacks the assistant's instructions."""

from dataclasses import dataclass
from enum import StrEnum

from langchain_core.decisions import BaseDecisionModel, Question, State
from opentelemetry.trace import Tracer

from study_assistant.courses.models import CourseManifest
from study_assistant.guard.prompts import (
    MESSAGE_FIELD,
    QUESTION_SHOWN_FIELD,
    injection_question,
    questions_version,
    route_question,
)
from study_assistant.llm.providers import LlmUnreadableReplyError, provider_errors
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

        A classifier that cannot be reached, refuses or replies in another form raises an ``LlmError``: the message
        is then neither let through nor called an attack. The span of the call holds the decision and what it rests
        on, never the message.
        """
        # A structured value and not one text: the message cannot pass itself off as the other field.
        state: State = {QUESTION_SHOWN_FIELD: question_shown, MESSAGE_FIELD: message}
        questions: dict[str, Question] = {
            _ROUTE_QUESTION: route_question(course),
            _INJECTION_QUESTION: injection_question(),
        }
        with stage_span(self._tracer, GUARD_SPAN) as span:
            span.set_attribute("guard.questions", questions_version(course))
            with provider_errors():
                response = await self._model.ainvoke({"state": state, "questions": questions})
            try:
                route = Route(response.choices[_ROUTE_QUESTION].choice)
                injection = response.nouls[_INJECTION_QUESTION].noul
            except (KeyError, ValueError) as error:
                raise LlmUnreadableReplyError from error
            refused = injection >= self._threshold
            span.set_attribute("guard.route", route.value)
            span.set_attribute("guard.injection_probability", injection)
            span.set_attribute("guard.decision", "refused" if refused else "passed")
        if refused:
            raise MessageRefusedError
        return Verdict(route)
