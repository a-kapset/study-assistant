"""The examiner: a learner's message that practises or asks about the learner's own results."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from study_assistant.agent_run import StepLimitError
from study_assistant.api.conversations import CONVERSATION_STATUS
from study_assistant.api.exams import Identifier
from study_assistant.api.search import LearnerText
from study_assistant.conversations.service import ConversationError
from study_assistant.courses.models import COURSE_ID_PATTERN, CourseManifest
from study_assistant.errors import ErrorBody, ErrorEnvelope, error_response
from study_assistant.examiner.service import Examiner, ExaminerReply
from study_assistant.exams.service import ItemNotInSessionError, SessionNotFoundError
from study_assistant.guard.service import MessageRefusedError
from study_assistant.llm.providers import LlmError, LlmUnavailableError


class ExaminerRequest(BaseModel):
    """One message of a learner about practice in one course; the examiner remembers the conversation."""

    model_config = ConfigDict(extra="forbid")
    course_id: str = Field(pattern=COURSE_ID_PATTERN)
    message: LearnerText
    # The session the learner practises in, as the last reply named it.
    session_id: UUID | None = None
    # The question of that session the message is about, as the last reply showed it. An answer is stored for this
    # question only, so a message sent twice cannot answer the question after it.
    item_id: Identifier | None = None
    # The conversation to go on with, as an earlier reply named it. Without it a new one starts.
    conversation_id: UUID | None = None


def examiner_router(
    courses: Mapping[str, CourseManifest], examiner: Examiner, current_learner: Callable[..., Awaitable[UUID]]
) -> APIRouter:
    """Build the router that serves ``POST /v1/examiner``; it needs a learner's key, as every practice endpoint."""
    log: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)
    router = APIRouter()

    @router.post(
        "/v1/examiner",
        response_model=ExaminerReply,
        # 400: a body that cannot be read as JSON at all, e.g. bytes in another encoding.
        responses={status: {"model": ErrorEnvelope} for status in (400, 401, 404, 409, 422, 502, 503)},
    )
    async def examine(
        body: ExaminerRequest, request: Request, learner_id: Annotated[UUID, Depends(current_learner)]
    ) -> ExaminerReply | JSONResponse:
        """Return the examiner's reply, the session and the question that waits for an answer, and the tools called.

        A course this app does not serve, a session the learner does not have in the course and a question the
        session does not hold are a 404; no model is called then.

        A conversation the learner does not have in this course is a 404 "conversation_not_found". One that is answering
        another message is a 409 "conversation_busy" and one at its limit of messages a 409 "conversation_full".
        Neither this message nor one that failed is remembered.

        A message that tries to change the assistant's instructions is a 400 with the code "message_refused"; the
        examiner is not called then.

        A tool call that was refused or failed does not fail the request: it is listed as "denied" or "error". An
        examiner that reaches the limit of its model calls is a 502 with the code "step_limit_reached". A model
        provider that cannot be reached is a 503; one that answers with an error, a refusal or a reply without text
        is a 502. An answer stored before such a failure stays stored, and sending the message again does not store
        it twice.
        """
        course = courses.get(body.course_id)
        if course is None:
            raise HTTPException(status_code=404, detail=f"No course '{body.course_id}' is served by this app")
        try:
            reply = await examiner.reply(
                course,
                learner_id,
                body.message,
                body.session_id,
                body.item_id,
                conversation_id=body.conversation_id,
            )
        except SessionNotFoundError as exc:
            return _failed(request, body.course_id, 404, "session_not_found", str(exc))
        except ItemNotInSessionError as exc:
            return _failed(request, body.course_id, 404, "item_not_in_session", str(exc))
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
            "examiner_done",
            course_id=body.course_id,
            session_id=str(reply.session_id) if reply.session_id is not None else None,
            tool_calls=[f"{call.tool}:{call.status}" for call in reply.tool_calls],
        )
        return reply

    def _failed(request: Request, course_id: str, status: int, code: str, message: str) -> JSONResponse:
        """Log a failed message and answer it in the error envelope with ``status`` and ``code``."""
        log.warning("examiner_failed", course_id=course_id, code=code, error=message)
        return error_response(status, ErrorBody(code=code, message=message), request.state.request_id)

    return router
