"""Cases for the judge taken from the running app: a learner answers a question wrongly and asks why."""

from collections.abc import Mapping
from typing import cast

from pydantic import JsonValue

from evalharness.datasets.question_bank import BankQuestion
from evalharness.exam_client import ExamClient, Learner
from evalharness.judge.explanation import JudgeCase


class NotExplained(Exception):
    """The app gave no explanation to judge: the setup failed, the app refused, or the explanation declines."""


def first_wrong_selection(question: BankQuestion) -> tuple[str, ...]:
    """Return a wrong answer fixed by the bank: its first option that is not correct, and for a question with
    several correct options also the first correct one, so the answer has the asked number of options and is
    partly right."""
    wrong = next(option for option in question.option_ids if option not in question.keys)
    if len(question.keys) == 1:
        return (wrong,)
    right = next(option for option in question.option_ids if option in question.keys)
    return tuple(sorted((right, wrong), key=question.option_ids.index))


def explained_case(
    client: ExamClient,
    learner: Learner,
    course_id: str,
    bank: Mapping[str, BankQuestion],
    item_id: str,
    selected: tuple[str, ...],
    timeout_s: float,
    request_id: str | None = None,
) -> JudgeCase:
    """Answer the question ``item_id`` with ``selected`` in a new session of ``learner`` and return the app's
    explanation as a case for the judge.

    The session runs on the question's learning objective; questions shown before it get a wrong answer fixed by
    the bank, so the app's requests are the same every time. The stem and the option texts are the ones the app
    showed, the correct options come from the bank file, the passages and the explanation from the app's reply.
    ``request_id`` goes with the request for the explanation alone; a repetition mark in it gets the app's model
    call a recording of its own.
    """
    question = bank[item_id]
    started = client.start_session(learner, {"course_id": course_id, "objective_id": question.objective_id})
    if started.status_code != 201:
        raise NotExplained(f"the session did not start: {started.status_code} {started.text[:200]}")
    session_id = started.json()["session_id"]
    shown: dict[str, JsonValue] | None = None
    for _ in range(started.json()["question_count"]):
        current = cast(dict[str, JsonValue], client.next_question(learner, session_id).json()["question"])
        current_id = cast(str, current["item_id"])
        answer = selected if current_id == item_id else first_wrong_selection(bank[current_id])
        answered = client.answer(learner, session_id, current_id, list(answer))
        if answered.status_code != 200 or answered.json()["correct"] is not False:
            raise NotExplained(f"the answer to {current_id} was not taken as wrong: {answered.text[:200]}")
        if current_id == item_id:
            shown = current
            break
    if shown is None:
        raise NotExplained(f"the session on {question.objective_id} never showed {item_id}")
    response = client.explain(learner, session_id, item_id, timeout_s, request_id)
    if response.status_code != 200:
        raise NotExplained(f"no explanation of {item_id}: {response.status_code} {response.text[:200]}")
    body = response.json()
    if body["abstain_reason"] is not None:
        raise NotExplained(f"the explanation of {item_id} declines: {body['abstain_reason']}")
    options = cast(list[dict[str, str]], shown["options"])
    return JudgeCase(
        stem=cast(str, shown["stem"]),
        options={option["id"]: option["text"] for option in options},
        keys=tuple(option for option in question.option_ids if option in question.keys),
        selected=selected,
        passages=tuple(passage["text"] for passage in body["passages"]),
        explanation=body["explanation"],
    )
