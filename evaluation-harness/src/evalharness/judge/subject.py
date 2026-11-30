"""What a judge can be asked about: an explanation of a wrong practice answer, or an answer to a course question.

The labelled sets, the agreement report and the judge record work the same way for both; this module is the one
place that knows how each kind of case is written into the judge's message and onto the labelling sheet.
"""

from openevals.types import ChatCompletionMessage

from evalharness.judge.answer import AnswerCase, answer_messages
from evalharness.judge.explanation import JudgeCase, Verdict, ask_judge, judge_messages
from evalharness.judge.rubric import Rubric

type Case = JudgeCase | AnswerCase
type Subject = type[JudgeCase] | type[AnswerCase]

# One fixed case of each kind: a judge's fingerprint must depend on how a case is written into the message, not on
# any real case.
PROBES: dict[Subject, Case] = {
    JudgeCase: JudgeCase(
        stem="stem",
        options={"a": "first", "b": "second"},
        keys=("a",),
        selected=("b",),
        passages=("one", "two"),
        explanation="explanation",
    ),
    AnswerCase: AnswerCase(question="question", passages=("one", "two"), answer="answer"),
}


def case_messages(rubric: Rubric, case: Case) -> list[ChatCompletionMessage]:
    """Return the messages the judge is sent for ``case``, written the way of its kind."""
    if isinstance(case, AnswerCase):
        return answer_messages(rubric, case)
    return judge_messages(rubric, case)


def judge_case(rubric: Rubric, case: Case, *, model: str, proxy_url: str, request_id: str) -> dict[str, Verdict]:
    """Ask the judge model for its verdict on every check of ``rubric`` for ``case``; see ``ask_judge``."""
    return ask_judge(rubric, case_messages(rubric, case), model=model, proxy_url=proxy_url, request_id=request_id)


def sheet_lines(case: Case) -> list[str]:
    """Return the lines of the labelling sheet for ``case``: what the judge model is shown and nothing else."""
    if isinstance(case, AnswerCase):
        lines = [f"**Question.** {case.question}", "", "**Passages shown to the assistant**", ""]
        closing = ["**Answer**", "", case.answer, ""]
    else:
        lines = [f"**Question.** {case.stem}", ""]
        lines += [f"- {option_id}) {text}" for option_id, text in case.options.items()]
        lines += ["", f"**Correct options:** {', '.join(case.keys)}"]
        lines += [f"**The learner chose:** {', '.join(case.selected)}", "", "**Passages shown to the assistant**", ""]
        closing = ["**Explanation**", "", case.explanation, ""]
    for number, passage in enumerate(case.passages, start=1):
        lines += [f"> [{number}] " + passage.replace("\n", "\n> "), ""]
    return lines + closing
