"""API test of the examiner on the running stack: real practice, the real progress role and recorded replies of a real
model."""

from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from pydantic import JsonValue

from evalharness.datasets.progress_set import load_progress_set
from evalharness.evaluation.progress_run import practise
from evalharness.exam_client import ExamClient, Learner
from evalharness.oracles.progress import number_in_reply
from evalharness.progress_db import ProgressDb
from evalharness.proxy.ledger import read_ledger
from evalharness.settings import HarnessSettings, StackSettings
from evalharness.transport import SutTransport

pytestmark = pytest.mark.usefixtures("proxy_in_front")

SET_FILE = Path(__file__).parents[2] / "datasets/lumen_moths/progress_v1.toml"
# Recorded: the model counts the wrong answers with one query and names the number.
QUESTION = "PQ-04"


@pytest.fixture
def exams(settings: HarnessSettings, stack: StackSettings) -> Iterator[ExamClient]:
    """Open a client of the practice endpoints for one test."""
    with ExamClient(settings, stack.admin_api_key.get_secret_value()) as client:
        yield client


@pytest.fixture
def learner(exams: ExamClient) -> Iterator[Learner]:
    """Register a learner and remove it, with its sessions and answers, after the test."""
    registered = exams.register_learner()
    yield registered
    exams.remove_learner(registered)


@pytest.mark.covers("US-025", "AC-6")
async def test_the_reply_names_the_number_that_is_stored(
    sut: SutTransport, exams: ExamClient, learner: Learner, settings: HarnessSettings, stack: StackSettings
) -> None:
    """What it checks: a learner practises seven sessions and asks how many answers were wrong. The number in the reply
    is the one a query written by hand finds in the app's tables.

    What it tells: a pass means the examiner's query went the whole way on this stack: the app connected as the role for
    progress queries, the views showed this learner's answers, and the rows reached the model. A failure at the
    recordings says the model was told something else than when they were made: another result, an error of the
    database, or changed instructions.

    Why it is worth having: when that role cannot connect, the app still answers 200 and says that the results cannot be
    read, and its readiness check does not look at the role. The app's own tests use another database and never read the
    stack's configuration. The model's words are recorded, so this test does not show how often it is right.
    """
    progress = load_progress_set(SET_FILE)
    question = next(question for question in progress.questions if question.id == QUESTION)
    place = practise(exams, learner, progress.course_id, progress.sessions)
    right = ProgressDb(settings, stack).number(progress.tables + question.sql, learner.learner_id, progress.course_id)

    observation = await sut.request(
        "POST",
        "/v1/examiner",
        json={
            "course_id": progress.course_id,
            "message": question.message,
            "session_id": place.session_id,
            "item_id": place.item_id,
        },
        headers=learner.headers,
    )

    lines = [line for line in read_ledger(settings.proxy_ledger_file) if line.request_id == observation.request_id]
    assert [line.source for line in lines] == ["cassette"] * 3, (
        f"the model was told something else than in the recording, for example that the results cannot be read: {lines}"
    )
    assert observation.status_code == 200, f"the examiner gave no reply: {observation.body_text}"
    reply = cast(str, cast(dict[str, JsonValue], observation.body_json)["reply"])
    assert number_in_reply(reply, right, percent=False) == "only", (
        f"{right} answers were wrong, the reply says: {reply}"
    )
