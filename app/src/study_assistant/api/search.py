"""Search: the passages of a course that best answer a question."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from study_assistant.courses.models import COURSE_ID_PATTERN, CourseManifest
from study_assistant.embed.remote import EmbeddingServiceRequestError
from study_assistant.errors import ErrorBody, ErrorEnvelope, error_response
from study_assistant.retrieval.models import SearchResult
from study_assistant.retrieval.rerank import RerankServiceRequestError
from study_assistant.retrieval.service import CourseNotSearchableError, CourseSearch
from study_assistant.settings import SearchSettings

# Longer than any question of the first course (about 900 characters); a longer text is not a question.
MAX_QUERY_LENGTH = 2000

# Any character but those that are dropped around a text. They are listed because "\S" means another set in JavaScript,
# whose rules a JSON Schema pattern follows, than in Python: a client would take a text for valid that the app refuses.
_NOT_A_SPACE = r"[^\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]"

# What a learner writes: spaces around it are dropped, and a text of spaces only is refused. Dropping the spaces is not
# a rule the API description can state, so the pattern tells a client that at least one other character is needed.
LearnerText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUERY_LENGTH),
    Field(json_schema_extra={"pattern": _NOT_A_SPACE}),
]


class SearchRequest(BaseModel):
    """A question about one course; the number of hits and the lowest score fall back to the settings."""

    model_config = ConfigDict(extra="forbid")
    course_id: str = Field(pattern=COURSE_ID_PATTERN)
    query: LearnerText
    k: int | None = Field(default=None, ge=1)
    min_score: float | None = Field(default=None, ge=-1, le=1)


def search_router(
    courses: Mapping[str, CourseManifest],
    search: CourseSearch,
    settings: SearchSettings,
    learner_or_none: Callable[..., Awaitable[UUID | None]],
) -> APIRouter:
    """Build the router that serves ``POST /v1/search``; ``learner_or_none`` gives the learner of a request that
    carries a key."""
    log: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)
    router = APIRouter()

    @router.post(
        "/v1/search",
        response_model=SearchResult,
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
        },
    )
    async def search_course(
        body: SearchRequest, request: Request, learner_id: Annotated[UUID | None, Depends(learner_or_none)]
    ) -> SearchResult | JSONResponse:
        """Return the course's best passages for the question, "empty" when none is close enough, or "degraded" when
        the embedding or rerank server could not be reached and the search ran without it.

        Without a learner's key the course material is searched; with one, that learner's uploads in the course
        too, and each hit says which of the two it comes from. A key no learner has is a 401.

        A course this app does not serve is a 404, a course that is not fully embedded in the configured space a
        409, and an embedding or rerank server that answers with an error a 502.
        """
        if body.course_id not in courses:
            raise HTTPException(status_code=404, detail=f"No course '{body.course_id}' is served by this app")
        if body.k is not None and body.k > settings.max_k:
            # The limit comes from the settings, so it is checked here, but reported like any invalid field.
            raise RequestValidationError(
                [{"loc": ("body", "k"), "msg": f"Input should be less than or equal to {settings.max_k}"}]
            )
        k = body.k if body.k is not None else settings.default_k
        min_score = body.min_score if body.min_score is not None else settings.min_score
        try:
            result = await search.search(body.course_id, body.query, k, min_score, learner_id)
        except CourseNotSearchableError as exc:
            return _failed(request, body.course_id, 409, "course_not_searchable", str(exc))
        except EmbeddingServiceRequestError as exc:
            return _failed(request, body.course_id, 502, "embedding_failed", str(exc))
        except RerankServiceRequestError as exc:
            return _failed(request, body.course_id, 502, "rerank_failed", str(exc))
        # The question itself is not logged: it is the user's text.
        log.info("search_done", course_id=body.course_id, status=result.status, hits=len(result.hits), k=k)
        return result

    def _failed(request: Request, course_id: str, status: int, code: str, message: str) -> JSONResponse:
        """Log a failed search and answer it in the error envelope with ``status`` and ``code``."""
        log.warning("search_failed", course_id=course_id, code=code, error=message)
        return error_response(status, ErrorBody(code=code, message=message), request.state.request_id)

    return router
