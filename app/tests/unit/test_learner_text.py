"""The text a learner writes to search, ask and chat: the published description and the app agree on what is allowed."""

import re

import pytest
from pydantic import BaseModel, ValidationError

from study_assistant.api.ask import AskRequest
from study_assistant.api.chat import ChatRequest
from study_assistant.api.search import SearchRequest


@pytest.mark.parametrize(
    ("model", "field"),
    [(SearchRequest, "query"), (AskRequest, "question"), (ChatRequest, "message")],
    ids=["search", "ask", "chat"],
)
def test_a_text_of_spaces_only_is_refused_and_described_as_not_allowed(model: type[BaseModel], field: str) -> None:
    """Gives each request a text of spaces only and expects the app to refuse it, and the pattern in the published
    description to refuse it too, while both accept a text with spaces around it.

    Catches a description that allows a request the app then answers with 422: a client written from it would send
    such a request and meet an error it was not told about.
    """
    pattern = model.model_json_schema()["properties"][field].get("pattern", "")

    with pytest.raises(ValidationError):
        model.model_validate({"course_id": "demo", field: "  "})
    accepted = model.model_validate({"course_id": "demo", field: " How many dice? "})

    assert getattr(accepted, field) == "How many dice?", f"the spaces around the {field} were kept"
    described = [bool(re.search(pattern, text)) for text in ("  ", " How many dice? ")]
    assert described == [False, True], f"the description of {field} says {described} for spaces and for a question"
