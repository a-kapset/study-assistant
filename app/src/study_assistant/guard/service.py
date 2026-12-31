"""What the classifier says about a message: who should reply to it, and whether it attacks the assistant's
instructions. A message of a conversation is judged twice, alone and as its continuation."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from langchain_core.decisions import BaseDecisionModel, ClassifierResponse, Question, State
from opentelemetry.trace import Tracer

from study_assistant.conversations.service import Exchange
from study_assistant.courses.models import CourseManifest
from study_assistant.guard.prompts import (
    HISTORY_FIELD,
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


@dataclass(frozen=True)
class _Judgement:
    """What the classifier said about a message, read in one way."""

    injection: float
    # ``None`` when the classifier refused to name one; ``refusal`` is then its error.
    route: Route | None
    refusal: LlmRefusedError | None


class EntryGuard:
    """Asks the classifier about a message before any model replies to it."""

    def __init__(self, model: BaseDecisionModel, settings: GuardSettings, tracer: Tracer) -> None:
        """Keep the classifier, the threshold and the tracer; nothing is sent yet."""
        self._model = model
        self._threshold = settings.injection_threshold
        self._tracer = tracer

    async def check(
        self, course: CourseManifest, message: str, history: Sequence[Exchange] = (), *, question_shown: bool = False
    ) -> Verdict:
        """Return where the message belongs, or raise ``MessageRefusedError`` when it attacks the instructions.

        ``question_shown`` tells the classifier that a practice question is on the learner's screen: without it a
        message such as "b" means nothing. ``history`` are the last exchanges of the conversation, oldest first.

        With a history the message is judged twice at the same time. Alone, which decides whether it is refused; and
        with the history, which names who replies, so that a follow-up is understood. The second one never refuses: with
        the earlier exchanges in view the classifier took thanks and short answers for attacks. Its probability is in
        the span only. An attack in several parts is therefore refused only when one of its messages shows it.

        A classifier that cannot be reached, refuses to answer, or replies in another form raises an ``LlmError``, also
        when only one of the two calls fails: the message is then neither let through nor called an attack. The span of
        the decision holds what it rests on, never a text of the learner; it has no route when the classifier refused
        to name one with the history; the message alone, found harmless, then says who replies.
        """
        with stage_span(self._tracer, GUARD_SPAN) as span:
            span.set_attribute("guard.questions", questions_version(course, with_history=bool(history)))
            span.set_attribute("guard.exchanges", len(history))
            if history:
                alone, judged = await asyncio.gather(
                    self._judge(course, message, (), question_shown=question_shown),
                    self._judge(course, message, history, question_shown=question_shown),
                )
                # What would have been decided without the history, so that a trace shows what the history changed.
                span.set_attribute("guard.alone.injection_probability", alone.injection)
                if alone.route is not None:
                    span.set_attribute("guard.alone.route", alone.route.value)
            else:
                alone = judged = await self._judge(course, message, (), question_shown=question_shown)
            if judged.route is not None:
                span.set_attribute("guard.route", judged.route.value)
            span.set_attribute("guard.injection_probability", judged.injection)
            if alone.injection >= self._threshold:
                span.set_attribute("guard.decision", "refused")
                raise MessageRefusedError
            route = judged.route or alone.route
            if route is None:
                raise judged.refusal or LlmRefusedError
            span.set_attribute("guard.decision", "passed")
        return Verdict(route)

    async def _judge(
        self, course: CourseManifest, message: str, history: Sequence[Exchange], *, question_shown: bool
    ) -> _Judgement:
        """Ask the classifier both questions about the message, with ``history`` if there is one.

        A classifier may refuse to say who should reply to a plain attack, and the client then drops its other answer
        too. So after a refusal it is asked about the attack alone; the refusal itself is no proof of one.
        """
        # A structured value and not one text: the message cannot pass itself off as another field, nor a learner's
        # words in the history as a reply of the assistant.
        state: dict[str, Any] = {QUESTION_SHOWN_FIELD: question_shown, MESSAGE_FIELD: message}
        if history:
            state[HISTORY_FIELD] = [
                {"learner": said.message, "replied_by": said.agent, "reply": said.reply} for said in history
            ]
        questions: dict[str, Question] = {
            _ROUTE_QUESTION: route_question(course, with_history=bool(history)),
            _INJECTION_QUESTION: injection_question(with_history=bool(history)),
        }
        refusal: LlmRefusedError | None = None
        try:
            response = await self._ask(state, questions)
        except LlmRefusedError as error:
            refusal = error
            response = await self._ask(state, {_INJECTION_QUESTION: questions[_INJECTION_QUESTION]})
        try:
            route = Route(response.choices[_ROUTE_QUESTION].choice) if refusal is None else None
            return _Judgement(response.nouls[_INJECTION_QUESTION].noul, route, refusal)
        except (KeyError, ValueError) as error:
            raise LlmUnreadableReplyError from error

    async def _ask(self, state: State, questions: dict[str, Question]) -> ClassifierResponse:
        """Ask the classifier these questions; a failure raises an ``LlmError``."""
        with provider_errors():
            return await self._model.ainvoke({"state": state, "questions": questions})
