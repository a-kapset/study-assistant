"""Tests of what the judge model is sent: the case as blocks of material and the shape asked of its reply."""

import pytest

from evalharness.judge.explanation import JudgeCase, judge_messages, reply_schema
from evalharness.judge.rubric import Dimension, Rubric

RUBRIC = Rubric(
    version="test_v1",
    instructions="Check the explanation.",
    dimensions=(
        Dimension(id="first", question="Is the first thing right?", yes="It is.", no="It is not."),
        Dimension(id="second", question="Is the second thing right?", yes="It is.", no="It is not."),
    ),
)
CASE = JudgeCase(
    stem="Which lamps does a trap use?",
    options={"a": "A red lamp", "b": "A mercury lamp", "c": "An actinic tube", "d": "A candle"},
    keys=("b", "c"),
    selected=("a", "b"),
    passages=("Traps use mercury lamps.", "Actinic tubes are used where mains power is missing."),
    explanation="Options b and c are correct.",
)


def _block(text: str, name: str) -> str:
    """Return what stands between the opening and the closing mark of the block ``name`` in ``text``."""
    return text.split(f"<{name}>")[1].split(f"</{name}>")[0].strip()


@pytest.mark.covers("US-022", "AC-1")
def test_the_judge_is_told_the_correct_options_and_the_learners_choice_apart() -> None:
    """Builds the messages for a question with two correct options, where the learner chose one right and one wrong.

    What it checks: the block of correct options lists exactly the two keys and the block of the learner's choice
    exactly the two chosen options.
    What it tells: a pass means the judge checks an explanation against the real key and the real choice. A
    failure points to how the case is written into the message.
    Why it is worth having: the app's own explanation call had exactly this defect planted (the key passed as the
    choice, only the first key passed) and the exact rule did not see it; a judge fed the same way would agree
    with a wrong explanation and still return clean verdicts.
    """
    material = str(judge_messages(RUBRIC, CASE)[1]["content"])

    told = (_block(material, "correct_options"), _block(material, "learner_chose"))
    assert told == ("b, c", "a, b"), f"key and choice not told as given: {told}"


@pytest.mark.covers("US-022", "AC-1")
def test_the_judge_gets_every_passage_and_the_explanation() -> None:
    """Builds the messages for a case with two passages.

    What it checks: the passages block holds both passage texts, numbered in the order shown, and the explanation
    block holds the explanation.
    What it tells: a pass means the judge can check support against all the evidence the app's model had. A
    failure points to the passages or explanation part of the message.
    Why it is worth having: a judge that sees only the first passage calls every reason from the second one
    unsupported, which would look like a defect of the app.
    """
    material = str(judge_messages(RUBRIC, CASE)[1]["content"])

    passages = _block(material, "passages")
    expected = "[1] Traps use mercury lamps.\n\n[2] Actinic tubes are used where mains power is missing."
    assert passages == expected, f"passages not passed in full and in order: {passages!r}"
    assert _block(material, "explanation") == CASE.explanation, "the explanation is not passed as written"


@pytest.mark.covers("US-022", "AC-1")
def test_the_reply_must_answer_every_check_with_reasoning_before_the_verdict() -> None:
    """Builds the reply shape for a rubric of two checks.

    What it checks: both checks are required, and each asks for the reasoning first and the verdict second, both
    required.
    What it tells: a pass means the model cannot skip a check and writes down what it found before it decides. A
    failure points to the schema builder.
    Why it is worth having: with the verdict first the reasoning is written to fit a decision already made, and
    nothing in a reply shows that the order changed.
    """
    schema = reply_schema(RUBRIC)

    assert schema["required"] == ["first", "second"], f"a check can be skipped: {schema['required']}"
    for check in schema["properties"].values():
        order = (list(check["properties"]), check["required"])
        assert order == (["reasoning", "verdict"], ["reasoning", "verdict"]), f"wrong order or optional: {order}"
