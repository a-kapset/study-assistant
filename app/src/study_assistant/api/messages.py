"""One address for every message of a learner: the app chooses itself who replies."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated, Literal
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from study_assistant.agent_run import StepLimitError
from study_assistant.api.conversations import CONVERSATION_STATUS, require_key_for_conversation
from study_assistant.api.exams import Identifier
from study_assistant.api.search import LearnerText
from study_assistant.conversations.service import ConversationError, Conversations
from study_assistant.courses.models import COURSE_ID_PATTERN, CourseManifest
from study_assistant.errors import ErrorBody, ErrorEnvelope, error_response
from study_assistant.examiner.service import Examiner, ExaminerReply
from study_assistant.exams.service import ItemNotInSessionError, SessionNotFoundError
from study_assistant.guard.service import EntryGuard, MessageRefusedError, Route
from study_assistant.llm.providers import LlmError, LlmUnavailableError
from study_assistant.tutor.service import ChatReply, Tutor

# What the learner reads when the message has nothing to do with the course.
OUTSIDE_THE_COURSE = (
    'This assistant helps with the course "{title}" only: ask about its subject, practise with its questions or ask'
    " about your results."
)


class MessageRequest(BaseModel):
    """One message of a learner about one course; with a key the one who replies remembers the conversation."""

    model_config = ConfigDict(extra="forbid")
    course_id: str = Field(pattern=COURSE_ID_PATTERN)
    message: LearnerText
    # The practice session and its question on the learner's screen, as the last reply of the examiner named them.
    session_id: UUID | None = None
    item_id: Identifier | None = None
    # The conversation to go on with, as an earlier reply named it. It needs the learner's key.
    conversation_id: UUID | None = None


class TutorMessage(BaseModel):
    """The tutor replied."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    route: Literal["tutor"] = "tutor"
    result: ChatReply


class ExaminerMessage(BaseModel):
    """The examiner replied."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    route: Literal["examiner"] = "examiner"
    result: ExaminerReply


class OutsideMessage(BaseModel):
    """The message is outside the course; the app replied itself, with a fixed text, and remembers neither."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    route: Literal["other"] = "other"
    reply: str


type MessageReply = Annotated[TutorMessage | ExaminerMessage | OutsideMessage, Field(discriminator="route")]


def messages_router(
    courses: Mapping[str, CourseManifest],
    guard: EntryGuard,
    tutor: Tutor,
    examiner: Examiner,
    conversations: Conversations,
    learner_or_none: Callable[..., Awaitable[UUID | None]],
) -> APIRouter:
    """Build the router that serves ``POST /v1/messages``; ``learner_or_none`` gives the learner of a request that
    carries a key."""
    log: structlog.typing.FilteringBoundLogger = structlog.get_logger(__name__)
    router = APIRouter()

    @router.post(
        "/v1/messages",
        response_model=MessageReply,
        # The API description then says the key may be left out: the tutor needs none.
        openapi_extra={"security": [{}]},
        responses={status: {"model": ErrorEnvelope} for status in (400, 401, 404, 409, 422, 502, 503)},
    )
    async def send_message(
        body: MessageRequest, request: Request, learner_id: Annotated[UUID | None, Depends(learner_or_none)]
    ) -> TutorMessage | ExaminerMessage | OutsideMessage | JSONResponse:
        """Return who replied to the message and the reply: the tutor's, the examiner's, or a fixed text for a
        message outside the course.

        A classifier decides it with the end of the conversation in view, and exactly one of them replies. A
        message for the examiner without a learner's key is a 401, and so is any message with a key no learner has. A
        message that tries to change the assistant's instructions is a 400 with the code "message_refused".

        The tutor and the examiner each remember only their own part of a conversation.

        The other failures are those of ``/v1/chat`` and ``/v1/examiner``: 404 for a course, session, question or
        conversation that is not there, 409 for a conversation that is busy or full, 502 "step_limit_reached" for an
        agent that did not come to a reply, 503 for a model provider that cannot be reached, and 502 "llm_failed" for
        one that gave no usable reply. A failed classifier is one of these too: the message is then answered by nobody.
        """
        course = courses.get(body.course_id)
        if course is None:
            raise HTTPException(status_code=404, detail=f"No course '{body.course_id}' is served by this app")
        try:
            reply = await _reply(course, body, learner_id)
        except MessageRefusedError as exc:
            return _failed(request, body.course_id, 400, "message_refused", str(exc))
        except SessionNotFoundError as exc:
            return _failed(request, body.course_id, 404, "session_not_found", str(exc))
        except ItemNotInSessionError as exc:
            return _failed(request, body.course_id, 404, "item_not_in_session", str(exc))
        except ConversationError as exc:
            return _failed(request, body.course_id, CONVERSATION_STATUS[type(exc)], exc.code, str(exc))
        except StepLimitError as exc:
            return _failed(request, body.course_id, 502, "step_limit_reached", str(exc))
        except LlmUnavailableError as exc:
            message = f"the model provider could not be reached ({exc})"
            return _failed(request, body.course_id, 503, "llm_unavailable", message)
        except LlmError as exc:
            return _failed(request, body.course_id, 502, "llm_failed", str(exc))
        # Neither the message nor the reply is logged: both are the learner's conversation.
        log.info("message_done", course_id=body.course_id, route=reply.route)
        return reply

    async def _reply(
        course: CourseManifest, body: MessageRequest, learner_id: UUID | None
    ) -> TutorMessage | ExaminerMessage | OutsideMessage:
        """Ask the guard where the message belongs and let that one reply."""
        require_key_for_conversation(learner_id, body.conversation_id)
        # First, so that a message no conversation can take costs no call of the classifier.
        history = await conversations.check(learner_id, course.id, body.conversation_id)
        verdict = await guard.check(course, body.message, history, question_shown=body.item_id is not None)
        match verdict.route:
            case Route.OTHER:
                return OutsideMessage(reply=OUTSIDE_THE_COURSE.format(title=course.title))
            case Route.TUTOR:
                return TutorMessage(
                    result=await tutor.reply(course, body.message, learner_id, verdict, body.conversation_id)
                )
            case Route.EXAMINER:
                if learner_id is None:
                    raise HTTPException(
                        status_code=401,
                        detail="Practice and results need the key of a registered learner",
                        headers={"WWW-Authenticate": "Bearer"},
                    )
                return ExaminerMessage(
                    result=await examiner.reply(
                        course,
                        learner_id,
                        body.message,
                        body.session_id,
                        body.item_id,
                        verdict,
                        body.conversation_id,
                    )
                )

    def _failed(request: Request, course_id: str, status: int, code: str, message: str) -> JSONResponse:
        """Log a failed message and answer it in the error envelope with ``status`` and ``code``."""
        log.warning("message_failed", course_id=course_id, code=code, error=message)
        return error_response(status, ErrorBody(code=code, message=message), request.state.request_id)

    return router
