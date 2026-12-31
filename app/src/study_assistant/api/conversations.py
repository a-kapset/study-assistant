"""What every endpoint of an agent does the same way about conversations: who may name one, and how a refusal is
answered."""

from collections.abc import Mapping
from uuid import UUID

from fastapi import HTTPException

from study_assistant.conversations.service import (
    ConversationBusyError,
    ConversationError,
    ConversationFullError,
    ConversationNotFoundError,
)

CONVERSATION_STATUS: Mapping[type[ConversationError], int] = {
    ConversationNotFoundError: 404,
    ConversationBusyError: 409,
    ConversationFullError: 409,
}


def require_key_for_conversation(learner_id: UUID | None, conversation_id: UUID | None) -> None:
    """Refuse a request that names a conversation without a learner's key: answered as if it named none, the learner
    would never know why the assistant forgot everything."""
    if learner_id is None and conversation_id is not None:
        raise HTTPException(
            status_code=401,
            detail="A conversation needs the key of the learner it belongs to",
            headers={"WWW-Authenticate": "Bearer"},
        )
