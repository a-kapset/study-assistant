"""The text a learner writes to the app: the published description and the app agree on what is allowed."""

import re

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from study_assistant.api.ask import AskRequest
from study_assistant.api.chat import ChatRequest
from study_assistant.api.examiner import ExaminerRequest
from study_assistant.api.messages import MessageRequest
from study_assistant.api.search import LearnerText, SearchRequest


@pytest.mark.parametrize(
    ("model", "field"),
    [
        (SearchRequest, "query"),
        (AskRequest, "question"),
        (ChatRequest, "message"),
        (ExaminerRequest, "message"),
        (MessageRequest, "message"),
    ],
    ids=["search", "ask", "chat", "examiner", "messages"],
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


def test_the_description_and_the_app_mean_the_same_characters_by_a_space() -> None:
    """Sends every character up to the last kind of space, and the invisible mark U+FEFF, as a whole text. Expects the
    published pattern to allow exactly those the app accepts, and to name characters only, no class such as "any space".

    Catches a class in the pattern: languages count different characters to it, so the description would allow a text,
    for example the control character U+0085, that the app refuses, or refuse one it accepts.
    """
    text = TypeAdapter[str](LearnerText)
    pattern = text.json_schema()["pattern"]

    def accepted(character: str) -> bool:
        """Say whether the app takes the character for a text."""
        try:
            text.validate_python(character)
        except ValidationError:
            return False
        return True

    differ = [hex(ord(c)) for c in map(chr, [*range(0x3001), 0xFEFF]) if accepted(c) != bool(re.search(pattern, c))]

    assert not differ, f"the description and the app disagree on {differ}"
    assert not re.search(r"\\[sSwWdD]", pattern), f"the pattern {pattern} holds a class of characters"
