"""Answers to a learner's question about a course, written by the answer model.

In the grounded mode the model answers only from the course passages a search finds and cites them by number; when
no passage is close enough, the question is declined without calling the model. In the ungrounded mode the model
answers from what it knows, without a search: the same questions answered both ways show how much the passages add.
"""

from collections.abc import Sequence
from uuid import UUID

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from opentelemetry.trace import Tracer
from pydantic import BaseModel, ConfigDict, ValidationError

from study_assistant.answer.models import AbstainReason, Answer, Citation
from study_assistant.answer.prompts import grounded_instructions, passages_block, tutor_instructions
from study_assistant.courses.models import CourseManifest
from study_assistant.guard.service import EntryGuard
from study_assistant.llm.providers import LlmError, ainvoke, final_text
from study_assistant.retrieval.models import SearchHit
from study_assistant.retrieval.service import CourseSearch
from study_assistant.settings import AskSettings, SearchSettings
from study_assistant.tracing import stage_span

# The span of the request's trace that covers the model call and the reading of its reply.
GENERATE_SPAN = "generate_answer"

# What the learner reads when no course passage is close enough to the question.
NO_PASSAGES_ANSWER = "The course material has no passage close enough to this question, so it is not answered."
# What the learner reads when the search could not compare the question with the course by meaning.
SEARCH_DEGRADED_ANSWER = (
    "The course search is running in a reduced mode right now, so this question is not answered. "
    "Please try again later."
)


class EmptyAnswerError(LlmError):
    """The model replied, but its reply has no text, for example because the model refused to answer."""

    def __init__(self) -> None:
        """Say what was wrong with the reply; the reply itself is not shown."""
        super().__init__("the model replied without any answer text")


class MalformedAnswerError(LlmError):
    """The model's reply does not have the form it was asked for."""

    def __init__(self) -> None:
        """Say what was wrong with the reply; the reply itself is not shown."""
        super().__init__("the model's reply does not have the form it was asked for")


class _GroundedReply(BaseModel):
    """The reply the model is asked for in the grounded mode; the instructions name these fields."""

    model_config = ConfigDict(extra="forbid")
    answer: str
    # Numbers of the passages the answer uses, as given in the passages block.
    citations: list[int]
    # True when the model says the passages do not answer the question; the answer then says so.
    abstained: bool


class Answerer:
    """Answer a learner's question about a course in the configured mode."""

    def __init__(
        self,
        model: BaseChatModel,
        search: CourseSearch,
        guard: EntryGuard,
        ask: AskSettings,
        search_settings: SearchSettings,
        tracer: Tracer,
    ) -> None:
        """Keep the model, the search, the guard, the mode and the tracer; the grounded mode searches with the
        default number of hits and lowest score. Nothing is sent until the first question."""
        self._tracer = tracer
        self._model = model
        self._grounded_model = model.with_structured_output(_GroundedReply, method="json_schema", strict=True)
        self._search = search
        self._guard = guard
        self._mode = ask.mode
        self._k = search_settings.default_k
        self._min_score = search_settings.min_score

    async def answer(self, course: CourseManifest, question: str, learner_id: UUID | None = None) -> Answer:
        """Return the answer to ``question`` about ``course``.

        Before the model is called, the guard reads the question and raises ``MessageRefusedError`` for an attack. A
        question declined without the model does not reach the guard.

        In the grounded mode, with ``learner_id`` the passages are searched in that learner's uploads too;
        without it, in the course material only.

        A failed model call raises an ``LlmError``; a failed search raises the search's own errors.
        """
        if self._mode == "ungrounded":
            text = await self._answer_from_memory(course, question)
            return Answer(answer=text, abstain_reason=None, citations=[], invalid_citations=0)
        return await self._answer_from_passages(course, question, learner_id)

    async def _answer_from_memory(self, course: CourseManifest, question: str) -> str:
        """Ask the model without any course passage and return the text of its reply.

        A reply without text raises ``EmptyAnswerError``, so a refusal never looks like an answer.
        """
        await self._guard.check(course, question)
        messages: list[BaseMessage] = [SystemMessage(tutor_instructions(course)), HumanMessage(question)]
        with stage_span(self._tracer, GENERATE_SPAN):
            reply = await ainvoke(self._model, messages)
            text = final_text(reply).strip()
            if not text:
                raise EmptyAnswerError
            return text

    async def _answer_from_passages(self, course: CourseManifest, question: str, learner_id: UUID | None) -> Answer:
        """Search the course, and answer only from the passages found, or decline when none is close enough.

        A search ranked by words only, because the embedding server could not be reached, is declined without
        calling the model: those passages have no lowest score, so a question outside the course would still get
        some, and the model could answer from them as if the course covered it. A search that only lost the
        reranker keeps the strategy's passages above the lowest score and is answered as usual.

        The passages go to the model in their own message, after the instructions and before the question, so
        neither the course text nor the learner's question becomes part of the instructions. A reply that does not
        have the asked-for form raises ``MalformedAnswerError``; one without answer text ``EmptyAnswerError``. The
        model call and the reading of its reply are one span of the request's trace, after the search's own span.
        """
        result = await self._search.search(course.id, question, self._k, self._min_score, learner_id)
        if result.degraded_reason == "embedder_unavailable":
            return Answer(
                answer=SEARCH_DEGRADED_ANSWER, abstain_reason="search_degraded", citations=[], invalid_citations=0
            )
        if not result.hits:
            # Nothing close enough was found: the model is not called, so it cannot answer from what it knows.
            return Answer(answer=NO_PASSAGES_ANSWER, abstain_reason="no_passages", citations=[], invalid_citations=0)
        await self._guard.check(course, question)
        messages: list[BaseMessage] = [
            SystemMessage(grounded_instructions(course)),
            HumanMessage(passages_block(result.hits)),
            HumanMessage(question),
        ]
        with stage_span(self._tracer, GENERATE_SPAN):
            try:
                reply = await ainvoke(self._grounded_model, messages)
            except ValidationError as error:
                raise MalformedAnswerError from error
            if not isinstance(reply, _GroundedReply):
                raise MalformedAnswerError
            text = reply.answer.strip()
            if not text:
                raise EmptyAnswerError
            citations, invalid = _cite(reply.citations, result.hits)
        reason: AbstainReason | None = "model_declined" if reply.abstained else None
        return Answer(answer=text, abstain_reason=reason, citations=citations, invalid_citations=invalid)


def valid_citations(numbers: Sequence[int], shown: int) -> tuple[list[int], int]:
    """Split the passage numbers a model cited into those that name one of the ``shown`` passages and a count of
    the others.

    Each passage number is kept once, in the order the model first cited it; every number outside 1..shown is
    left out and counted, repeats included.
    """
    cited: list[int] = []
    invalid = 0
    for number in numbers:
        if not 1 <= number <= shown:
            invalid += 1
        elif number not in cited:
            cited.append(number)
    return cited, invalid


def _cite(numbers: Sequence[int], hits: Sequence[SearchHit]) -> tuple[list[Citation], int]:
    """Turn the passage numbers the model cited into citations and count the numbers that name no passage."""
    cited, invalid = valid_citations(numbers, len(hits))
    return [citation_of(hits[number - 1]) for number in cited], invalid


def citation_of(hit: SearchHit) -> Citation:
    """Return where the learner can read the passage of ``hit``."""
    return Citation(
        chunk_id=hit.chunk_id,
        section_id=hit.section_id,
        source_file=hit.source_file,
        page_start=hit.page_start,
        page_end=hit.page_end,
        origin=hit.origin,
    )
