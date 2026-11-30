"""Tests of how the set of answers for the judge is composed: which questions a group may take, which replies of
the app become a case, and what the person who labels is shown."""

import json
from pathlib import Path

import httpx2
import pytest

from evalharness.datasets.qa_set import QaCase
from evalharness.judge.answer import AnswerCase
from evalharness.judge.answer_set import NotAnswered, answered_case, question_pools
from evalharness.judge.explanation_set import blind_cases, write_set
from evalharness.judge.rubric import Dimension, Rubric

RUBRIC = Rubric(
    version="test_v1",
    instructions="Check the answer.",
    dimensions=(Dimension(id="first", question="Is the first thing right?", yes="It is.", no="It is not."),),
)
# Twelve questions the course answers and six it does not.
CASES = [
    QaCase(id=f"QA-{n:02d}", question=f"Question {n}?", gold_section="1.1" if n <= 12 else None) for n in range(1, 19)
]
QUESTION = QaCase(id="QA-01", question="Which lamps does a trap use?", gold_section="1.1")


def _app(search: dict[str, object], ask: dict[str, object], ask_status: int = 200) -> httpx2.Client:
    """Return a client of a fake app that answers a search with ``search`` and an ask with ``ask``."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        """Serve the two endpoints the set builder calls."""
        if request.url.path == "/v1/search":
            return httpx2.Response(200, json=search)
        return httpx2.Response(ask_status, content=json.dumps(ask))

    return httpx2.Client(base_url="http://sut.test", transport=httpx2.MockTransport(handler))


def _answer(reason: str | None = None) -> dict[str, object]:
    """Build an ask reply that answers, or declines for ``reason``."""
    return {"answer": "Mercury lamps [1].", "abstain_reason": reason, "citations": [], "invalid_citations": 0}


@pytest.mark.covers("US-022", "AC-8")
def test_a_group_draws_only_questions_of_its_kind_and_each_question_once() -> None:
    """Splits a Q&A set of twelve questions the course answers and six it does not into the pools the groups draw
    from.

    What it checks: the pool of answerable questions holds exactly the twelve, the other pool exactly the six, each
    once, and the same seed gives the same order while another seed gives another.
    What it tells: a pass means a group planned on questions outside the course gets only those, no question
    appears twice in a set, and a set can be built again the same way. A failure points to the pools.
    Why it is worth having: the group whose defect is "never decline" shows nothing on a question the course
    answers; fed from the wrong pool it would add ordinary answers under the name of a planted family, and the
    agreement per family would be read wrongly.
    """
    pools = question_pools(CASES, seed=7)

    split = {answerable: sorted(case.id for case in pool) for answerable, pool in pools.items()}
    expected = {True: [f"QA-{n:02d}" for n in range(1, 13)], False: [f"QA-{n:02d}" for n in range(13, 19)]}
    assert split == expected, f"pools do not split the questions by kind, each once: {split}"
    order = [case.id for case in pools[True]]
    assert [case.id for case in question_pools(CASES, seed=7)[True]] == order, "the same seed gave another order"
    assert [case.id for case in question_pools(CASES, seed=8)[True]] != order, "the seed does not change the order"


@pytest.mark.covers("US-022", "AC-8")
def test_an_answer_becomes_a_case_with_the_passages_its_search_found() -> None:
    """Asks a fake app a question for which its search finds two passages and its ask answers.

    What it checks: the case holds the question, both passage texts in the order found, and the answer text.
    What it tells: a pass means the person who labels and the judge model see the answer next to the passages it
    was written from. A failure points to how the builder reads the two responses.
    Why it is worth having: the ask response carries no passage text, so the builder joins two responses; a case
    built with the passages in another order would make every citation number in the answer point at the wrong
    passage.
    """
    search: dict[str, object] = {
        "hits": [{"text": "Traps use mercury lamps."}, {"text": "Actinic tubes need no mains power."}]
    }

    with _app(search, _answer()) as app:
        case = answered_case(app, "evalharness_course", QUESTION, "evalharness-request")

    expected = AnswerCase(
        question=QUESTION.question,
        passages=("Traps use mercury lamps.", "Actinic tubes need no mains power."),
        answer="Mercury lamps [1].",
    )
    assert case == expected, f"the case is not the question, the passages found and the answer: {case}"


@pytest.mark.covers("US-022", "AC-8")
@pytest.mark.parametrize(
    ("search", "ask", "ask_status"),
    [
        pytest.param({"hits": []}, _answer("no_passages"), 200, id="search-found-nothing"),
        pytest.param({"hits": [{"text": "P"}]}, _answer("model_declined"), 200, id="the-model-declined"),
        pytest.param({"hits": [{"text": "P"}]}, {"error": {"code": "llm_failed"}}, 502, id="the-ask-failed"),
    ],
)
def test_a_question_the_app_did_not_answer_gives_no_case(
    search: dict[str, object], ask: dict[str, object], ask_status: int
) -> None:
    """Asks a fake app a question that it does not answer: its search finds nothing, its model declines, or the ask
    fails.

    What it checks: the builder raises its "not answered" error instead of returning a case.
    What it tells: a pass means every case of a set holds a real answer, and a question without one is replaced by
    the next. A failure points to the builder's reading of the ask response.
    Why it is worth having: the app's sentence that it declines would otherwise sit in the set as an answer; it
    states nothing about the subject, so it would be labelled as passing and make the judge look better than it is.
    """
    with _app(search, ask, ask_status) as app, pytest.raises(NotAnswered):
        answered_case(app, "evalharness_course", QUESTION, "evalharness-request")


@pytest.mark.covers("US-022", "AC-8")
def test_the_sheet_of_answers_shows_the_case_and_never_its_group(tmp_path: Path) -> None:
    """Writes a set of twelve answers of three families and reads the sheet meant for the person who labels.

    What it checks: under each number the sheet shows the question, the passage and the answer of that case, the
    numbers start with A, and the sheet names no family, no question id and no part.
    What it tells: a pass means the person labels answers from the same material the judge gets, blind. A failure
    points to how an answer case is printed on the sheet.
    Why it is worth having: the sheet was written for explanations; an answer case printed without its passages
    could not be labelled for support, and one printed with its family would turn the labels into a copy of the plan.
    """
    built = [
        (family, f"QA-{family}-{n}", AnswerCase(question=f"Question {n}?", passages=(f"Passage {n}.",), answer="Yes."))
        for family in ("real", "planted", "edge")
        for n in range(4)
    ]
    cases = blind_cases(built, seed=7, prefix="A")

    write_set(tmp_path / "set", RUBRIC, cases)

    sheet = (tmp_path / "set" / "sheet_test_v1.md").read_text(encoding="utf-8")
    first = cases[0].case
    assert isinstance(first, AnswerCase), f"the set holds another kind of case: {first}"
    shown = sheet.split("## A01")[1].split("## A02")[0]
    expected = f"**Question.** {first.question}\n\n**Passages shown to the assistant**\n\n> [1] {first.passages[0]}"
    assert expected in shown and "**Answer**\n\nYes." in shown, (
        f"A01 does not show its question, passage, answer: {shown}"
    )
    leaked = [word for word in ("real", "planted", "edge", "tuning", "reported", "QA-") if word in sheet]
    assert leaked == [], f"the sheet names a group, a question id or a part: {leaked}"
