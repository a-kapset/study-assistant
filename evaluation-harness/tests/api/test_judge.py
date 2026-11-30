"""API tests of the judge model on the running stack: a real explanation and a real answer of the app, judged
through the LLM proxy.

A learner the test registers answers the first question of the invented course ``lumen_moths`` wrongly and asks for
the explanation; the app's model call and the judge's call are both answered by the proxy from recordings of the
real models, made once. So the tests cost nothing and show that the whole path works: the app's reply becomes a
case, the judge's client reaches the proxy's route, and a real reply of the judge model is read into verdicts.
"""

from collections.abc import Iterator
from pathlib import Path

import httpx2
import pytest
import yaml

from evalharness.datasets.qa_set import QaCase
from evalharness.datasets.question_bank import BankQuestion, read_question_bank
from evalharness.exam_client import ExamClient, Learner
from evalharness.judge.answer_set import answered_case
from evalharness.judge.cases import explained_case, first_wrong_selection
from evalharness.judge.explanation import JudgeCase, JudgeFailed, judge_explanation
from evalharness.judge.rubric import Rubric, load_rubric
from evalharness.judge.subject import judge_case
from evalharness.proxy.faults import FaultKind, fault_suffix
from evalharness.proxy.ledger import read_ledger
from evalharness.settings import HarnessSettings, StackSettings

# The invented course whose material and question bank are committed, so the recordings can be committed too.
COURSE = "lumen_moths"
_RUBRIC_FILE = Path(__file__).parents[2] / "rubrics" / "explanation_v2.toml"
_EXPLAIN_TIMEOUT_S = 90.0
_ANSWER_RUBRIC_FILE = Path(__file__).parents[2] / "rubrics" / "answer_v2.toml"
# A question the invented demo course answers; the reply of the app's model to it is recorded.
_DEMO_QUESTION = "How many barges does each player receive?"


@pytest.fixture
def rubric() -> Rubric:
    """Read the rubric of explanations."""
    return load_rubric(_RUBRIC_FILE)


@pytest.fixture
def proxy_url(settings: HarnessSettings, stack: StackSettings) -> str:
    """The address of the LLM proxy as the stack publishes it on this machine."""
    return f"http://{settings.db_host}:{stack.eval_proxy_published_port}"


@pytest.fixture
def case(settings: HarnessSettings, admin_headers: dict[str, str], proxy_in_front: None) -> Iterator[JudgeCase]:
    """Have a new learner answer the course's first question wrongly, and return the app's explanation as a case.

    The learner is removed afterwards with its session and answer.
    """
    folder = settings.stack_env_file.resolve().parent / "courses" / COURSE
    manifest = yaml.safe_load((folder / "course.yaml").read_text(encoding="utf-8"))
    bank: dict[str, BankQuestion] = {}
    for source in manifest["sources"]:
        if source["role"] == "question_bank":
            bank.update(read_question_bank(folder / source["file"]))
    question = next(iter(bank.values()))
    with ExamClient(settings, admin_headers["X-Admin-Key"]) as client:
        learner: Learner = client.register_learner()
        try:
            yield explained_case(
                client, learner, COURSE, bank, question.item_id, first_wrong_selection(question), _EXPLAIN_TIMEOUT_S
            )
        finally:
            client.remove_learner(learner)


@pytest.mark.covers("US-022", "AC-1", "AC-3")
def test_a_real_explanation_gets_a_reasoned_verdict_on_every_check(
    case: JudgeCase, rubric: Rubric, proxy_url: str, settings: HarnessSettings
) -> None:
    """Judges the app's explanation of a wrongly answered question; the proxy answers the judge's call from the
    recorded reply of the real judge model.

    What it checks: the judge returns, for every check of the rubric, a yes or no with a reasoning that is not
    empty, and the proxy's ledger has the call as a replayed call of the judge model with its cost.
    What a result tells: a pass means the judge's request for today's explanation is the recorded one, the real
    client reaches the proxy's route, a real structured reply is read into verdicts, and judge calls are counted in
    money. A replay miss means the explanation, the rubric or the message format changed: record again and read the
    new verdicts. Another failure points to the reading of the reply.
    Why it is worth having: the unit tests build replies by hand; only a reply of the real model shows that its
    shape is the one the judge reads, at no cost.
    """
    request_id = "evalharness-judge-recorded"

    verdicts = judge_explanation(rubric, case, model=settings.judge_model, proxy_url=proxy_url, request_id=request_id)

    line = [line for line in read_ledger(settings.proxy_ledger_file) if line.request_id == request_id][-1]
    reasoned = {check for check, verdict in verdicts.items() if verdict.reasoning.strip()}
    assert reasoned == {dimension.id for dimension in rubric.dimensions}, (
        f"checks without a reasoned verdict: {verdicts}"
    )
    assert (line.source, line.model_requested) == ("cassette", settings.judge_model), (
        f"not a replayed judge call: {line}"
    )
    assert line.cost_usd is not None and line.cost_usd > 0, f"the judge call has no cost in the ledger: {line}"


@pytest.mark.covers("US-022", "AC-2")
@pytest.mark.parametrize("kind", ["rate_limited", "empty_output", "truncated_body"])
def test_a_failed_judge_call_is_reported_as_not_judged(
    kind: FaultKind, case: JudgeCase, rubric: Rubric, proxy_url: str, settings: HarnessSettings
) -> None:
    """Judges a real explanation while the proxy answers the judge's call with a provider failure: a rate limit, a
    successful reply without text, or a reply cut off in the middle.

    What it checks: the judge raises its "not judged" error, which carries the request id, and returns no verdict.
    What a result tells: a pass means a provider problem in a judged run shows as cases that were not judged. A
    failure means a broken reply was read as verdicts, or the error left the judge in another form than a run can
    count.
    Why it is worth having: a judged run makes hundreds of calls on a small account, so rate limits will happen; a
    failure read as "no" on every check would lower the app's score and look like a finding.
    """
    request_id = "evalharness-judge-fault" + fault_suffix(kind)

    with pytest.raises(JudgeFailed) as failed:
        judge_explanation(rubric, case, model=settings.judge_model, proxy_url=proxy_url, request_id=request_id)

    assert failed.value.request_id == request_id, f"the error does not name its call: {failed.value}"


@pytest.mark.covers("US-022", "AC-8")
def test_a_real_answer_gets_a_reasoned_verdict_on_every_check_of_the_rubric_of_answers(
    proxy_url: str, settings: HarnessSettings, proxy_in_front: None
) -> None:
    """Asks the invented demo course a question it answers, and judges the app's answer by the rubric of answers;
    the proxy answers the app's model call and the judge's call from recorded replies of the real models.

    What it checks: the judge returns, for every check of the rubric of answers, a yes or no with a reasoning that
    is not empty, and the proxy's ledger has the call as a replayed call of the judge model.
    What a result tells: a pass means an answer of the running app, joined with the passages its search found,
    becomes a case the real judge model replies to in the shape the harness reads. A replay miss means the answer,
    the passages, the rubric or the message format changed: record again and read the new verdicts. Another
    failure points to the reading of the reply or to how the case is built from the two responses.
    Why it is worth having: the unit tests build the case and the replies by hand; only this test joins a real
    search response and a real ask response and sends a real judge reply through the reading, at no cost.
    """
    rubric = load_rubric(_ANSWER_RUBRIC_FILE)
    question = QaCase(id="evalharness_demo", question=_DEMO_QUESTION, gold_section=None)
    request_id = "evalharness-judge-answer-recorded"
    with httpx2.Client(base_url=str(settings.sut_base_url), timeout=settings.request_timeout_s, trust_env=False) as app:
        case = answered_case(app, "demo", question, "evalharness-judge-answer-ask")

    verdicts = judge_case(rubric, case, model=settings.judge_model, proxy_url=proxy_url, request_id=request_id)

    line = [line for line in read_ledger(settings.proxy_ledger_file) if line.request_id == request_id][-1]
    reasoned = {check for check, verdict in verdicts.items() if verdict.reasoning.strip()}
    assert reasoned == {dimension.id for dimension in rubric.dimensions}, (
        f"checks without a reasoned verdict: {verdicts}"
    )
    assert (line.source, line.model_requested) == ("cassette", settings.judge_model), (
        f"not a replayed judge call: {line}"
    )
