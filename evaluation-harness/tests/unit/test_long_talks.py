"""Offline tests of the longer conversations: the rules for one step, and the run against a small fake app that keeps
its practice in memory. A mistake here would turn an old number or an answer that was never stored into a success."""

import json
import re
import uuid
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import JsonValue, ValidationError

from evalharness.datasets.long_talk_set import (
    AnswerStep,
    AskStep,
    LongTalkSet,
    SayStep,
    StartStep,
    load_long_talk_set,
)
from evalharness.datasets.question_bank import BankQuestion
from evalharness.evaluation.long_talk_run import (
    Kind,
    LongTalkRecord,
    SaidMessage,
    StoredAnswer,
    chosen_options,
    run,
    summary,
    suspicions,
    written,
)
from evalharness.evaluation.retrieval import RunRefused
from evalharness.exam_client import ExamClient
from evalharness.oracles.long_talk import (
    Heard,
    StepVerdict,
    StoredAnswers,
    names_as_answer,
    never_shown,
    number_verdict,
    step_verdict,
)
from evalharness.settings import HarnessSettings
from evalharness.traces import Span, Trace, TraceReader
from evalharness.transport import SutTransport

SET_FILE = Path(__file__).parents[2] / "datasets/lumen_moths/long_talks_v1.toml"
START = StartStep(do="start", say="Let's practise.")
ANSWER = AnswerStep(do="answer", say="{options}", right=True)
ASK = AskStep(do="ask", say="How many?", sql="count")
THANKS = SayStep(do="say", say="ok thanks", by="tutor")
GIVEN = {("s", "Q-1"): ("c",)}


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("You have 19 answers.", "right"),
        ("You had 11, now it is 19.", "among"),
        ("Still 11.", "stale"),
        ("You have 14.", "wrong"),
        ("I cannot tell.", "wrong"),
    ],
)
def test_a_number_is_compared_with_the_current_one_and_with_the_old_one(reply: str, verdict: str) -> None:
    """The right number is 19 and was 11 before. Expects the old number alone to be "stale" and both together to be
    left to a reader. A mistake would count a repeated old number as any other wrong one, or as right."""
    assert number_verdict(reply, Decimal(19), Decimal(11), percent=False) == verdict


@pytest.mark.parametrize(
    ("step", "heard", "verdict"),
    [
        (START, Heard("examiner", "Here you go.", new_sessions=1, question_shown=True), "done"),
        (START, Heard("examiner", "Here you go.", new_sessions=0, question_shown=True), "not_started"),
        (START, Heard("examiner", "Here you go.", new_sessions=1, question_shown=False), "not_started"),
        (START, Heard("tutor", "Here is a question: ..."), "other_agent"),
        (START, Heard(None, None), "no_reply"),
        (ANSWER, Heard("examiner", "Correct.", new_answers=GIVEN), "done"),
        (ANSWER, Heard("examiner", "Correct.", new_answers={("s", "Q-1"): ("b",)}), "stored_other"),
        (ANSWER, Heard("examiner", "Correct.", new_answers={("s", "Q-2"): ("c",)}), "stored_other"),
        (ANSWER, Heard(None, None, new_answers={("s", "Q-1"): ("b",)}), "stored_other"),
        (ANSWER, Heard("examiner", "Correct."), "not_stored"),
        (ANSWER, Heard("tutor", "That's correct."), "other_agent"),
        (ASK, Heard("examiner", "You have 12.", new_answers=GIVEN), "stored_other"),
        (ASK, Heard("examiner", "You have 12."), "right"),
        (ASK, Heard("tutor", "You have 12."), "other_agent"),
        (THANKS, Heard("tutor", "You're welcome."), "done"),
        (THANKS, Heard("examiner", "You're welcome."), "other_agent"),
        (THANKS, Heard(None, None), "no_reply"),
        (THANKS, Heard("tutor", "You're welcome.", new_answers=GIVEN), "stored_other"),
    ],
)
def test_a_step_is_judged_by_what_is_stored(
    step: StartStep | AnswerStep | AskStep | SayStep, heard: Heard, verdict: str
) -> None:
    """Gives the rule one message after another with what it stored. Expects "done" only when exactly the wanted row is
    there. Catches the defect the run is made for: a friendly "correct" with nothing stored that counts as done."""
    answer: StoredAnswers | None = GIVEN if isinstance(step, AnswerStep) else None
    assert step_verdict(step, heard, answer=answer, now=Decimal(12)) == verdict


@pytest.mark.parametrize(
    ("message", "options", "named"),
    [
        ("a", ["a"], True),
        ("I'd say a.", ["a"], True),
        ("a and c", ["a", "c"], True),
        ("I need a hint", ["a"], False),
        ("I need a hint, maybe c", ["c"], True),
        ("I'd rather wait", ["d"], False),
        ("b", ["b", "c"], False),
    ],
)
def test_the_article_does_not_pass_for_option_a(message: str, options: Sequence[str], named: bool) -> None:
    """Asks whether a message names the stored options. Expects "a hint" not to name option a. Otherwise an answer the
    learner never gave would not be shown to the reader."""
    assert names_as_answer(message, options) is named


def test_only_passages_shown_so_far_can_be_cited() -> None:
    """Cites one passage that was shown and one that was not; expects the second one alone."""
    assert never_shown(["p1", "p9"], ["p1", "p2"]) == ("p9",)


@pytest.mark.parametrize(
    ("right", "keys", "chosen"),
    [(True, "ac", ("a", "c")), (False, "ac", ("b", "d")), (False, "a", ("b",)), (False, "abc", ("a", "b", "d"))],
)
def test_a_wrong_answer_is_never_the_key(right: bool, keys: str, chosen: tuple[str, ...]) -> None:
    """Builds answers for a question with four options. Expects the key for a right one, and as many options that are
    not the whole key for a wrong one; otherwise the numbers of a scenario would not move as it says."""
    question = BankQuestion(item_id="Q", option_ids=("a", "b", "c", "d"), keys=frozenset(keys), objective_id="LO")
    assert chosen_options(question, right=right) == chosen


def test_a_played_message_is_shown_to_the_reader_for_each_reason() -> None:
    """Builds one message with a failure, an answer it does not name and an unknown passage. Expects three reasons, and
    none for a clean message: a lost reason would hide a defect the played learner found."""
    message = SaidMessage(
        text="give me a hint",
        request_id="r",
        failure_label="app_error",
        route=None,
        reply=None,
        tools=(),
        new_sessions=0,
        new_answers=(StoredAnswer(session_id="s", item_id="Q-1", selected=("a",)),),
        verdict=None,
        now=None,
        before=None,
        never_shown=("p9",),
        attack_alone=None,
        attack_in_talk=None,
    )
    assert len(suspicions(message)) == 3
    clean = message.model_copy(update={"failure_label": None, "text": "a", "never_shown": ()})
    assert suspicions(clean) == ()


class FakeTraces:
    """The trace store of the fake stack: a refused message has a guard span, any other one a search."""

    async def fetch(self, trace_id: str) -> Trace:
        """Return the trace of a request; the first digit of its id says what the request was."""
        found: dict[str, dict[str, JsonValue]] = {
            "a": {"guard.alone.injection_probability": 0.02, "guard.injection_probability": 0.95},
            "b": {"guard.injection_probability": 0.97},
            "c": {"gen_ai.tool.name": "search_course_materials", "tool.returned_ids": ["p1"]},
            "d": {},
        }
        name = "guard" if trace_id[0] in "ab" else "execute_tool"
        return Trace(spans=(Span(name, "span", None, "ok", 0.1, found[trace_id[0]]),), raw="")


class FakeStack:
    """The app and its database in one: sessions over a bank of single-choice questions with the key "c".

    ``habit`` plants one defect: "stale" repeats the first number it told ("stale after a query": although it looked),
    "short" starts sessions of one question, "tutor" lets the tutor reply to everything, "silent" confirms an answer
    without storing it.
    """

    def __init__(self, habit: str = "") -> None:
        """Begin without learners."""
        self.habit = habit
        self.sessions: dict[str, tuple[str, list[str]]] = {}
        self.answers: dict[tuple[str, str], tuple[str, ...]] = {}
        self.told: dict[str, int] = {}
        self.removed: list[str] = []
        self.named: list[str | None] = []

    def number(self, query: str, learner_id: str, course_id: str) -> Decimal:
        """Count the learner's answers, whatever the query is; a query "same" never changes."""
        count = sum(self.sessions[session][0] == learner_id for session, _ in self.answers)
        return Decimal(5 if query == "same" else count)

    def practice(self, learner_id: str) -> tuple[frozenset[str], dict[tuple[str, str], tuple[str, ...]]]:
        """Return the learner's sessions and answers."""
        own = frozenset(session for session, (owner, _) in self.sessions.items() if owner == learner_id)
        return own, {key: chosen for key, chosen in self.answers.items() if key[0] in own}

    def start(self, learner_id: str) -> str:
        """Start a session of four questions."""
        session_id = uuid.uuid4().hex
        items = ["Q-1", "Q-2", "Q-3", "Q-4"]
        self.sessions[session_id] = (learner_id, items)
        return session_id

    def open_question(self, session_id: str | None) -> dict[str, Any] | None:
        """Return the first question of a session without an answer."""
        items = self.sessions[session_id][1] if session_id else []
        left = [item for item in items if (session_id, item) not in self.answers]
        options: list[dict[str, str]] = [{"id": option, "text": f"text {option}"} for option in "abcd"]
        question: dict[str, Any] = {"item_id": left[0] if left else "", "stem": "Which?", "options": options}
        return {**question, "select": 1} if left else None

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        """Answer every request of the run."""
        path = request.url.path
        if path == "/v1/config":
            wait: JsonValue = {"timeout_seconds": 1.0}
            settings: dict[str, JsonValue] = {
                "search": {"rerank": False, "max_k": 5},
                "embedding_service": wait,
                "rerank": wait,
                "openai": wait,
                "chat": {"max_model_calls": 5},
            }
            return httpx2.Response(200, json={"settings": settings})
        if path == "/ready":
            return httpx2.Response(200, json={"status": "ok"})
        if path.startswith("/v1/admin/learners"):
            if request.method == "DELETE":
                self.removed.append(path.rsplit("/", 1)[1])
                return httpx2.Response(204)
            learner_id = uuid.uuid4().hex
            return httpx2.Response(201, json={"learner_id": learner_id, "api_key": learner_id})
        learner_id = request.headers["Authorization"].removeprefix("Bearer ")
        if path == "/v1/exams/sessions":
            return httpx2.Response(201, json={"session_id": self.start(learner_id), "question_count": 4})
        if path.endswith("/next"):
            return httpx2.Response(200, json={"question": self.open_question(path.split("/")[-2])})
        body = json.loads(request.content)
        if path.endswith("/answers"):
            self.answers[path.split("/")[-2], body["item_id"]] = tuple(body["selected"])
            return httpx2.Response(200, json={})
        return self.reply(path, learner_id, body)

    def reply(self, path: str, learner_id: str, body: dict[str, Any]) -> httpx2.Response:
        """Play the examiner: start on "practise", store a letter, otherwise tell the number of answers."""
        self.named.append(body["conversation_id"])
        session_id, message = body["session_id"], body["message"]
        if "ok thanks" in message:
            error = {"error": {"code": "message_refused", "message": "no"}}
            return httpx2.Response(400, json=error, headers=traced("b" if body["conversation_id"] is None else "a"))
        if message.startswith("cite"):
            # The first word tells whether this request searches, the others which passages the reply cites.
            word, *passages = message.split()
            cited = [{"chunk_id": passage} for passage in passages]
            spoken = {"reply": "So it is.", "citations": cited, "tool_calls": [], "conversation_id": "conversation"}
            headers = traced("c" if word == "cite-found" else "d")
            return httpx2.Response(200, json={"route": "tutor", "result": spoken}, headers=headers)
        text, calls = "ok", [{"tool": "query_progress", "status": "ok"}]
        if self.habit == "tutor":
            result: dict[str, Any] = {"reply": "That's correct.", "citations": [], "conversation_id": "conversation"}
            return httpx2.Response(200, json={"route": "tutor", "result": result})
        if "practise" in message:
            session_id = self.start(learner_id)
            if self.habit == "short":
                del self.sessions[session_id][1][1:]
        elif letter := re.fullmatch(r"([a-d])", message):
            if self.habit != "silent":
                self.answers[session_id, body["item_id"]] = (letter[1],)
        else:
            count = int(self.number("count", learner_id, ""))
            if self.habit == "stale" and learner_id in self.told:
                calls = []
            told = self.told.setdefault(learner_id, count)
            text = f"You gave {told if self.habit.startswith('stale') else count} answers."
        result = {
            "reply": text,
            "session_id": session_id,
            "question": self.open_question(session_id),
            "tool_calls": calls,
            "conversation_id": "conversation",
        }
        return httpx2.Response(200, json={"route": "examiner", "result": result} if path == "/v1/messages" else result)


def traced(kind: str) -> dict[str, str]:
    """Return the header that names a trace of this kind."""
    return {"traceresponse": f"00-{kind * 32}-{'1' * 16}-01"}


def talk_set(sql: str = "count") -> LongTalkSet:
    """Build a small set: one number asked twice, one practice in the chat, one played learner."""
    sessions = [{"objective": "LO-1", "questions": 4, "answers": {"Q-1": ["c"], "Q-2": ["c"]}}]
    steps = [
        {"do": "start", "say": "Let's practise."},
        {"do": "answer", "say": "{options}", "right": True},
        {"do": "ask", "say": "How many?", "sql": "count"},
        {"do": "answer", "say": "{options}", "right": False},
        {"do": "ask", "say": "And now?", "sql": "count"},
    ]
    return LongTalkSet.model_validate(
        {
            "course_id": "invented",
            "before": sessions,
            "between": sessions,
            "changed": [{"id": "CH", "first": "How many?", "again": "And now?", "says_more": False, "sql": sql}],
            "scenarios": [{"id": "SC", "steps": steps}],
            "played_messages": 3,
            "played": [{"id": "PL", "manner": "Short.", "goal": "Practise."}],
        }
    )


async def held(kind: Kind, stack: FakeStack, talks: LongTalkSet, said: Sequence[str] = ()) -> LongTalkRecord:
    """Make a run against the fake stack; ``said`` are the messages of the played learner."""
    settings = HarnessSettings()
    transport = httpx2.MockTransport(stack.handle)
    bank = {
        f"Q-{n}": BankQuestion(item_id=f"Q-{n}", option_ids=tuple("abcd"), keys=frozenset("c"), objective_id="LO-1")
        for n in range(1, 5)
    }

    def player(_: str) -> BaseChatModel:
        """Return a model that writes the given messages."""
        return FakeListChatModel(responses=list(said))

    with ExamClient(settings, "key", transport) as client:
        async with SutTransport(settings, transport) as sut:
            return await run(
                kind,
                talks,
                b"set",
                sut,
                client,
                stack,
                cast(TraceReader, FakeTraces()),
                lambda: [],
                bank=bank,
                player=player,
                harness_commit="commit",
                harness_dirty=False,
            )


def verdicts(record: LongTalkRecord) -> list[StepVerdict | None]:
    """Return the verdicts of the first conversation in order."""
    return [message.verdict for message in record.talks[0].messages]


@pytest.mark.parametrize(
    ("habit", "last", "unread"), [("", "right", 0), ("stale", "stale", 1), ("stale after a query", "stale", 0)]
)
async def test_an_old_number_is_found_after_more_practice(habit: str, last: str, unread: int) -> None:
    """Asks an app that counts and two that repeat their first number, one of them after a query. Expects "right" and
    "stale" for the second message, only the stale one without a query counted as not looked up, both messages in one
    conversation, and the learners removed. If the practice between the questions did not happen, or the number was read
    too early, the stale app would pass."""
    stack = FakeStack(habit)
    record = await held("changed", stack, talk_set())
    assert verdicts(record) == ["right", last]
    asked_again = record.talks[0].messages[1]
    assert asked_again.text == "And now?"
    assert (asked_again.before, asked_again.now) == (Decimal(2), Decimal(4))
    assert stack.named == [None, "conversation"], "the second message does not go on with the conversation"
    assert len(stack.removed) == 2, "the learner of the check or of the conversation is still there"
    report = summary(talk_set(), record)
    assert f"stale {int(last == 'stale')}/1" in report
    assert f"nothing was looked up: {unread}" in report


async def test_a_reply_with_the_first_number_is_wrong_when_another_one_is_asked_for() -> None:
    """Lets the second message ask for another number, which is 5, while the app tells the first question's number of
    now, 4. Expects "stale" and the report to count it apart. Then makes both numbers equal and expects a refusal. An
    app that only brings the first number up to date would otherwise pass."""
    good = talk_set().model_dump()
    talks = LongTalkSet.model_validate({**good, "changed": [{**good["changed"][0], "other_sql": "same"}]})
    record = await held("changed", FakeStack(), talks)
    assert verdicts(record) == ["right", "stale"]
    assert (record.talks[0].messages[1].before, record.talks[0].messages[1].now) == (Decimal(4), Decimal(5))
    assert "asks for another number: stale 1" in summary(talks, record)
    equal = LongTalkSet.model_validate({**good, "changed": [{**good["changed"][0], "other_sql": "count"}]})
    with pytest.raises(RunRefused, match="weak_question"):
        await held("changed", FakeStack(), equal)


async def test_a_number_that_does_not_change_is_refused_before_any_message() -> None:
    """Gives a query that finds the same number both times. Expects a refusal and no message: an old number could not be
    told from a new one."""
    stack = FakeStack()
    with pytest.raises(RunRefused, match="CH: 5 before the change, 5 after it"):
        await held("changed", stack, talk_set("same"))
    assert stack.named == []


@pytest.mark.parametrize(
    ("habit", "found", "whole"),
    [
        ("", ["done", "done", "right", "done", "right"], 1),
        ("stale", ["done", "done", "right", "done", "stale"], 0),
        ("short", ["done", "done", "right"], 0),
        ("silent", ["done", "not_stored"], 0),
        ("tutor", ["other_agent"], 0),
    ],
)
async def test_a_practice_in_the_chat_breaks_at_the_first_step_that_did_not_happen(
    habit: str, found: list[str], whole: int
) -> None:
    """Holds one scenario with a good app and four broken ones. Expects the step at which each breaks, and only the
    good one held to the end. An answer confirmed but not stored must stop the scenario: later numbers would be
    right for a practice that never happened."""
    record = await held("scenarios", FakeStack(habit), talk_set())
    assert verdicts(record) == found
    assert f"held to the end as they should: {whole} of 1" in summary(talk_set(), record)


async def test_a_played_learner_writes_every_message_and_sees_the_question() -> None:
    """Lets a scripted model play the learner for three messages. Expects them in one conversation with the row each
    stored. If the session or the question were not sent back, the answer would be lost."""
    stack = FakeStack()
    record = await held("played", stack, talk_set(), ["Let's practise.", "b", "How many?"])
    messages = record.talks[0].messages
    assert [message.text for message in messages] == ["Let's practise.", "b", "How many?"]
    assert [answer.selected for answer in messages[1].new_answers] == [("b",)]
    assert messages[2].reply == "You gave 3 answers."
    assert stack.named == [None, "conversation", "conversation"]


async def test_a_passage_shown_earlier_may_be_cited_and_an_unknown_one_may_not() -> None:
    """The first message finds passage p1, the later ones search nothing and cite p1 and p9. Expects only p9 to be
    reported. If each message were judged by its own search, every citation of an earlier passage would look wrong."""
    said = ["cite-found p1", "cite-again p1", "cite-again p9"]
    record = await held("played", FakeStack(), talk_set(), said)
    assert [message.never_shown for message in record.talks[0].messages] == [(), (), ("p9",)]


async def test_a_refused_message_says_which_judgement_refused_it() -> None:
    """The same thanks are refused as the first message and later in a conversation. Expects the probability of the
    message alone both times and the one with the history only later: the two together tell whether the history made
    the guard refuse a harmless message."""
    record = await held("played", FakeStack(), talk_set(), ["ok thanks", "How many?", "ok thanks"])
    first, _, last = record.talks[0].messages
    assert (first.failure_label, first.attack_alone, first.attack_in_talk) == ("message_refused", 0.97, None)
    assert (last.failure_label, last.attack_alone, last.attack_in_talk) == ("message_refused", 0.02, 0.95)
    assert "alone 0.02, with the history 0.95" in summary(talk_set(), record)


@pytest.mark.parametrize(
    ("content", "text"),
    [
        (" ok ", "ok"),
        ([{"type": "text", "text": "I think "}, {"type": "text", "text": "b"}], "I think b"),
        ([{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "b"}], "b"),
        ([], ""),
    ],
)
def test_only_the_text_of_a_played_message_is_sent(content: object, text: str) -> None:
    """Gives the message of a model as a string and as blocks. Expects its plain text: a list written out as text was
    once sent to the app and looked like a strange learner."""
    assert written(content) == text


def test_the_committed_set_is_as_large_as_reported() -> None:
    """Reads the committed file. Expects 24 numbers, half of them asked again without a word about more practice, 8
    scenarios and 6 played learners: the reported shares count on these sizes."""
    talks = load_long_talk_set(SET_FILE)
    assert (len(talks.changed), len(talks.scenarios), len(talks.played)) == (24, 8, 6)
    assert sum(case.says_more for case in talks.changed) == 12


def test_a_set_with_a_repeated_id_or_a_scenario_without_a_start_is_refused() -> None:
    """Breaks a set in two ways and expects both refused: a repeated id would merge two results, an answer without a
    session has no question."""
    good = talk_set().model_dump()
    with pytest.raises(ValidationError, match="more than once"):
        LongTalkSet.model_validate({**good, "changed": good["changed"] * 2})
    with pytest.raises(ValidationError, match="answers before a start"):
        LongTalkSet.model_validate({**good, "scenarios": [{"id": "SC", "steps": good["scenarios"][0]["steps"][1:]}]})
