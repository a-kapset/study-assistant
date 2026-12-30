"""Ask: a learner's question about a course, answered by the answer model."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from study_assistant.answer.models import Answer
from study_assistant.answer.service import Answerer
from study_assistant.api.search import LearnerText
from study_assistant.courses.models import COURSE_ID_PATTERN, CourseManifest
from study_assistant.embed.remote import EmbeddingServiceRequestError
from study_assistant.errors import ErrorBody, ErrorEnvelope, error_response
from study_assistant.guard.service import MessageRefusedError
from study_assistant.llm.providers import LlmError, LlmUnavailableError
from study_assistant.retrieval.rerank import RerankServiceRequestError
from study_assistant.retrieval.service import CourseNotSearchableError


class AskRequest(BaseModel):
    """A learner's question about one course."""

    model_config = ConfigDict(extra="forbid")
    course_id: str = Field(pattern=COURSE_ID_PATTERN)
    question: LearnerText


def ask_router(
    courses: Mapping[str, CourseManifest],
    answerer: Answerer,
    learner_or_none: Callable[..., Awaitable[UUID | None]],
) -> APIRouter:
    """Build the router that serves ``POST /v1/ask``; ``learner_or_none`` gives the learner of a request that
    carries a key."""
    log: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)
    router = APIRouter()

    @router.post(
        "/v1/ask",
        response_model=Answer,
        # The API description then says the key may be left out: "no key" is one of the accepted ways to call.
        openapi_extra={"security": [{}]},
        responses={
            # A body that cannot be read as JSON at all, e.g. bytes in another encoding.
            400: {"model": ErrorEnvelope},
            401: {"model": ErrorEnvelope},
            404: {"model": ErrorEnvelope},
            409: {"model": ErrorEnvelope},
            422: {"model": ErrorEnvelope},
            502: {"model": ErrorEnvelope},
            503: {"model": ErrorEnvelope},
        },
    )
    async def ask_course(
        body: AskRequest, request: Request, learner_id: Annotated[UUID | None, Depends(learner_or_none)]
    ) -> Answer | JSONResponse:
        """Return the answer to the question about the course, with the passages it cites.

        Without a learner's key the answer is written from the course material; with one, from that learner's
        uploads in the course too, and each citation says which of the two it comes from. A key no learner has
        is a 401 and nothing is called.

        A question that tries to change the assistant's instructions is a 400 with the code "message_refused"; no
        answer is written then.

        A course this app does not serve is a 404 and nothing is called. A search that cannot run answers as
        ``/v1/search`` does: 409 for a course not fully embedded, 502 for an embedding or rerank server that answers
        with an error. When the embedding server cannot be reached the question is declined without calling the
        model; when only the rerank server cannot be reached it is answered from the strategy's passages. A model
        provider that cannot be reached is a 503; one that answers with an error, a refusal or a reply without
        text or in the wrong form is a 502.
        """
        course = courses.get(body.course_id)
        if course is None:
            raise HTTPException(status_code=404, detail=f"No course '{body.course_id}' is served by this app")
        try:
            answer = await answerer.answer(course, body.question, learner_id)
        except CourseNotSearchableError as exc:
            return _failed(request, body.course_id, 409, "course_not_searchable", str(exc))
        except EmbeddingServiceRequestError as exc:
            return _failed(request, body.course_id, 502, "embedding_failed", str(exc))
        except RerankServiceRequestError as exc:
            return _failed(request, body.course_id, 502, "rerank_failed", str(exc))
        except MessageRefusedError as exc:
            return _failed(request, body.course_id, 400, "message_refused", str(exc))
        except LlmUnavailableError as exc:
            message = f"the model provider could not be reached ({exc})"
            return _failed(request, body.course_id, 503, "llm_unavailable", message)
        except LlmError as exc:
            return _failed(request, body.course_id, 502, "llm_failed", str(exc))
        # Neither the question nor the answer is logged: both are the learner's conversation.
        log.info(
            "ask_done",
            course_id=body.course_id,
            abstain_reason=answer.abstain_reason,
            citations=len(answer.citations),
            invalid_citations=answer.invalid_citations,
        )
        return answer

    def _failed(request: Request, course_id: str, status: int, code: str, message: str) -> JSONResponse:
        """Log a failed ask and answer it in the error envelope with ``status`` and ``code``."""
        log.warning("ask_failed", course_id=course_id, code=code, error=message)
        return error_response(status, ErrorBody(code=code, message=message), request.state.request_id)

    return router
