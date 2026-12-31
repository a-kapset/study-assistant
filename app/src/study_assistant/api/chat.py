"""Chat: a learner's message to the tutor, which chooses itself whether to use the course's tools."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from study_assistant.agent_run import StepLimitError
from study_assistant.api.conversations import CONVERSATION_STATUS, require_key_for_conversation
from study_assistant.api.search import LearnerText
from study_assistant.conversations.service import ConversationError
from study_assistant.courses.models import COURSE_ID_PATTERN, CourseManifest
from study_assistant.errors import ErrorBody, ErrorEnvelope, error_response
from study_assistant.guard.service import MessageRefusedError
from study_assistant.llm.providers import LlmError, LlmUnavailableError
from study_assistant.tutor.service import ChatReply, Tutor


class ChatRequest(BaseModel):
    """One message of a learner about one course; with a key the tutor remembers the conversation."""

    model_config = ConfigDict(extra="forbid")
    course_id: str = Field(pattern=COURSE_ID_PATTERN)
    message: LearnerText
    # The conversation to go on with, as an earlier reply named it. It needs the learner's key.
    conversation_id: UUID | None = None


def chat_router(
    courses: Mapping[str, CourseManifest],
    tutor: Tutor,
    learner_or_none: Callable[..., Awaitable[UUID | None]],
) -> APIRouter:
    """Build the router that serves ``POST /v1/chat``; ``learner_or_none`` gives the learner of a request that
    carries a key."""
    log: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)
    router = APIRouter()

    @router.post(
        "/v1/chat",
        response_model=ChatReply,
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
    async def chat(
        body: ChatRequest, request: Request, learner_id: Annotated[UUID | None, Depends(learner_or_none)]
    ) -> ChatReply | JSONResponse:
        """Return the tutor's reply to the message, the passages it cites and the tools that were called.

        With a learner's key the tutor's search covers that learner's uploads in the course too. A key no learner
        has is a 401 and a course this app does not serve a 404; nothing is called then.

        A conversation the learner does not have in this course is a 404 "conversation_not_found". One that is answering
        another message is a 409 "conversation_busy" and one at its limit of messages a 409 "conversation_full".
        Neither this message nor one that failed is remembered.

        A message that tries to change the assistant's instructions is a 400 with the code "message_refused"; the
        tutor is not called then.

        A tool that fails does not fail the request: its call is listed with the status "error". A tutor that
        reaches the limit of its model calls is a 502 with the code "step_limit_reached". A model provider that
        cannot be reached is a 503; one that answers with an error, a refusal or a reply without text or in the
        wrong form is a 502.
        """
        course = courses.get(body.course_id)
        if course is None:
            raise HTTPException(status_code=404, detail=f"No course '{body.course_id}' is served by this app")
        require_key_for_conversation(learner_id, body.conversation_id)
        try:
            reply = await tutor.reply(course, body.message, learner_id, conversation_id=body.conversation_id)
        except ConversationError as exc:
            return _failed(request, body.course_id, CONVERSATION_STATUS[type(exc)], exc.code, str(exc))
        except StepLimitError as exc:
            return _failed(request, body.course_id, 502, "step_limit_reached", str(exc))
        except MessageRefusedError as exc:
            return _failed(request, body.course_id, 400, "message_refused", str(exc))
        except LlmUnavailableError as exc:
            message = f"the model provider could not be reached ({exc})"
            return _failed(request, body.course_id, 503, "llm_unavailable", message)
        except LlmError as exc:
            return _failed(request, body.course_id, 502, "llm_failed", str(exc))
        # Neither the message nor the reply is logged: both are the learner's conversation.
        log.info(
            "chat_done",
            course_id=body.course_id,
            tool_calls=[f"{call.tool}:{call.status}" for call in reply.tool_calls],
            citations=len(reply.citations),
            invalid_citations=reply.invalid_citations,
        )
        return reply

    def _failed(request: Request, course_id: str, status: int, code: str, message: str) -> JSONResponse:
        """Log a failed chat and answer it in the error envelope with ``status`` and ``code``."""
        log.warning("chat_failed", course_id=course_id, code=code, error=message)
        return error_response(status, ErrorBody(code=code, message=message), request.state.request_id)

    return router
