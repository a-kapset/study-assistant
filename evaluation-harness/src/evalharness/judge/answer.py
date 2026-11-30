"""The judge of an answer to a learner's question about the course.

The judge model gets what the app's model got - the question and the passages a search found for it - plus the
answer, and answers every check of the rubric of answers with its reasoning first and a yes or no.
"""

from openevals.types import ChatCompletionMessage
from pydantic import BaseModel, ConfigDict

from evalharness.judge.rubric import Rubric


class AnswerCase(BaseModel):
    """One answer with everything it has to be checked against."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    question: str
    # The texts of the passages the app's model was shown, in the order shown.
    passages: tuple[str, ...]
    answer: str


def _block(name: str, text: str) -> str:
    """Wrap ``text`` in a named block, so the judge can tell the parts of a case apart."""
    return f"<{name}>\n{text}\n</{name}>"


def answer_messages(rubric: Rubric, case: AnswerCase) -> list[ChatCompletionMessage]:
    """Return the two messages of a judge call: the rubric as instructions, then the case as blocks of material.

    The passages are numbered from 1 in the order shown, as the app numbers them for its model, so a citation in
    the answer points at the same passage for the judge.
    """
    checks = "\n\n".join(
        f"Check {dimension.id}: {dimension.question}\nYes: {dimension.yes}\nNo: {dimension.no}"
        for dimension in rubric.dimensions
    )
    passages = "\n\n".join(f"[{number}] {text}" for number, text in enumerate(case.passages, start=1))
    material = "\n\n".join(
        [_block("question", case.question), _block("passages", passages), _block("answer", case.answer)]
    )
    return [
        {"role": "system", "content": f"{rubric.instructions.strip()}\n\n{checks}"},
        {"role": "user", "content": material},
    ]
