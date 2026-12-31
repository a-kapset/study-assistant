"""API test of conversations on the running stack: real storage and recorded replies of the real models."""

import asyncio
from collections.abc import Iterator, Sequence
from typing import cast

import pytest
from pydantic import JsonValue

from evalharness.exam_client import ExamClient, Learner
from evalharness.proxy.ledger import read_ledger
from evalharness.settings import HarnessSettings, StackSettings
from evalharness.transport import SutTransport

pytestmark = pytest.mark.usefixtures("proxy_in_front")

COURSE = "lumen_moths"
# Two conversations that end with the same message. All their model calls are recorded.
FEEDING = ("How should a keeper feed lumen moths, and what happens if they are fed wrongly?", "Say that more simply.")
TERM = ("What is a Candon?", "Say that more simply.")


@pytest.fixture
def learners(settings: HarnessSettings, stack: StackSettings) -> Iterator[tuple[Learner, Learner]]:
    """Two learners of the app, removed after the test together with what was said."""
    with ExamClient(settings, stack.admin_api_key.get_secret_value()) as client:
        registered: list[Learner] = []
        try:
            for _ in range(2):
                registered.append(client.register_learner())
            yield registered[0], registered[1]
        finally:
            for learner in registered:
                client.remove_learner(learner)


async def _hold(
    sut: SutTransport, settings: HarnessSettings, learner: Learner, messages: Sequence[str]
) -> list[list[str]]:
    """Hold one conversation and return, for each message, the (shortened) names of the requests the models received,
    sorted: the classifier is asked twice at the same time, and either call may be logged first.

    The proxy names a request by a hash of its content, so two equal names mean the model was told the same, letter
    for letter.
    """
    conversation: JsonValue = None
    names: list[list[str]] = []
    for message in messages:
        observation = await sut.request(
            "POST",
            "/v1/messages",
            json={"course_id": COURSE, "message": message, "conversation_id": conversation},
            headers=learner.headers,
            timeout_s=60.0,
        )
        lines = [line for line in read_ledger(settings.proxy_ledger_file) if line.request_id == observation.request_id]
        names.append(sorted(f"{line.source} {line.key[:32]}" for line in lines))
        if observation.status_code != 200:
            break
        result = cast(dict[str, dict[str, JsonValue]], observation.body_json)["result"]
        conversation = result["conversation_id"]
    return names


@pytest.mark.covers("US-027", "AC-1")
async def test_conversations_held_at_once_do_not_change_what_a_model_is_told(
    sut: SutTransport, settings: HarnessSettings, learners: tuple[Learner, Learner]
) -> None:
    """What it checks: two conversations are held one after the other, then six at the same time, of two learners and
    several of each learner. Every model request of the six must equal that of the same conversation held alone. The
    two conversations end with the same message, and its requests must differ between them: only then does a request
    hold the history, and only then can a foreign history be seen in it.

    What it tells: a pass means nothing another learner, or the same learner elsewhere, says at the same time reaches
    the model. A failure "not recorded" for the conversations held alone means the instructions, tools or passages
    changed and the replies must be recorded again; a difference in those held at once means histories are mixed.

    Why it is worth having: one agent object serves all learners of a course. State kept in it instead of in the
    request shows only when messages overlap, and the app's own tests send them one after another. Comparing whole
    requests also finds a leak the model would not mention in its reply. It sees state that is shared for at least as
    long as a database query takes; a shorter overlap can pass unnoticed.
    """
    first, second = learners
    feeding = await _hold(sut, settings, first, FEEDING)
    term = await _hold(sut, settings, second, TERM)
    told = [name for names in (*feeding, *term) for name in names]
    assert len(feeding) == len(term) == 2 and all(name.startswith("cassette ") for name in told), (
        f"a call of the conversations held alone is not recorded: {feeding} {term}"
    )
    # The classifier also reads the last message alone; that request is the only one the two conversations share.
    shared = set(feeding[1]) & set(term[1])
    assert len(shared) == 1, f"the last message was sent without its history {len(shared)} times, not once"

    alone = [(first, FEEDING, feeding), (second, TERM, term), (first, TERM, term)] * 2
    at_once = await asyncio.gather(*(_hold(sut, settings, learner, messages) for learner, messages, _ in alone))

    mixed = [(messages[0], names) for (_, messages, own), names in zip(alone, at_once, strict=True) if names != own]
    assert not mixed, f"{len(mixed)} of 6 conversations gave the model something else than when held alone: {mixed}"
