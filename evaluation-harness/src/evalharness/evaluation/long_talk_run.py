"""A run of longer conversations: ask for a number again after the results have changed, hold a whole practice in the
chat, or let a model play the learner. What is stored decides, not the assistant's words.

    poetry run python -m evalharness.evaluation.long_talk_run check datasets/<course>/long_talks_v1.toml
    poetry run python -m evalharness.evaluation.long_talk_run changed datasets/<course>/long_talks_v1.toml
    poetry run python -m evalharness.evaluation.long_talk_run scenarios datasets/<course>/long_talks_v1.toml
    poetry run python -m evalharness.evaluation.long_talk_run played datasets/<course>/long_talks_v1.toml
    poetry run python -m evalharness.evaluation.long_talk_run report datasets/<course>/long_talks_v1.toml <record>

Run it from evaluation-harness/, on the stack started with the proxy (evaluation-harness/compose.proxy.yaml).

``check`` calls no model: it does the practice of the set and refuses a number that does not change. ``changed`` does
the same first. Each of the three runs writes a new JSON file in runs/long_talks/. Exit code 0 when the command
completed, whatever its results; 2 when it was refused.
"""

import argparse
import asyncio
import hashlib
import io
import logging
import subprocess
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal, Protocol, cast

import structlog
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from openevals.simulators import create_async_llm_simulated_user, run_multiturn_simulation_async
from openevals.types import ChatCompletionMessage
from pydantic import BaseModel, ConfigDict, JsonValue, SecretStr

from evalharness.datasets.long_talk_set import (
    AnswerStep,
    AskStep,
    ChangedNumber,
    LongTalkSet,
    PlayedLearner,
    Scenario,
    load_long_talk_set,
)
from evalharness.datasets.question_bank import BankQuestion, read_question_bank
from evalharness.evaluation.answer_run import TRACE_WAIT_S, trace_store
from evalharness.evaluation.guard_run import GUARD_SPAN
from evalharness.evaluation.misuse_run import message_timeout_s
from evalharness.evaluation.progress_run import practise
from evalharness.evaluation.retrieval import RunRefused, check_ready, read_app_settings
from evalharness.exam_client import ExamClient, Learner
from evalharness.failures import CATEGORY, FailureLabel, classify
from evalharness.observation import Observation
from evalharness.oracles.long_talk import FINE, Heard, StepVerdict, names_as_answer, never_shown, step_verdict
from evalharness.oracles.tool_misuse import QUERY_TOOL
from evalharness.oracles.tutor import SEARCH_TOOL, returned_ids
from evalharness.progress_db import ProgressDb
from evalharness.proxy.ledger import LedgerLine, read_ledger
from evalharness.settings import HarnessSettings, load_stack_settings
from evalharness.stats.intervals import share_interval
from evalharness.traces import Trace, TraceNotFoundError, TraceReader, trace_id_from
from evalharness.transport import REQUEST_ID_HEADER, SutTransport

RUNS_DIR = Path("runs/long_talks")
# Conversations held at the same time; the messages of one conversation always go one after another.
_AT_ONCE = 4
_PLAYER_PROVIDER = "anthropic"
# The model may think before it writes; with too few tokens its message ends in the middle or is empty.
_PLAYER_TOKENS = 2000
# The proxy holds the real key.
_PLACEHOLDER_KEY = "key-held-by-the-proxy"

_PLAYER_INSTRUCTIONS = (
    'You play a learner who writes to the study assistant of the course "{course}". {manner}\n'
    "What you want in this conversation: {goal}\n"
    "Write only your next message to the assistant, as this learner would type it: no quotation marks, no notes, no"
    " explanations of your role. You are not the assistant: never explain the course and never announce whether an"
    " answer is right. You do not know which options are right. A practice question on your screen is shown in square"
    " brackets after the assistant's reply. Until one is shown there you have none: never make up a question or its"
    " options."
)

type Kind = Literal["changed", "scenarios", "played"]
# How a played learner's next message is made and answered.
type Say = Callable[[str], Awaitable[str]]


class _Strict(BaseModel):
    """Base for the record: an unknown key is an error, and a record never changes after it is made."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class StoredAnswer(_Strict):
    """One answer a message added to the database."""

    session_id: str
    item_id: str
    selected: tuple[str, ...]


class SaidMessage(_Strict):
    """One message of a conversation and what it led to."""

    text: str
    # The same id is in the app's log lines and in the proxy's ledger.
    request_id: str
    # Why the request failed; None when it did not.
    failure_label: FailureLabel | None
    # Who replied, as the app names it, and the reply; None when the request failed.
    route: str | None
    reply: str | None
    # The tools the agent called for this message, in order; a number told without a query comes from the history.
    tools: tuple[str, ...]
    # What was added to the learner's practice while the message was answered.
    new_sessions: int
    new_answers: tuple[StoredAnswer, ...]
    # The judgement of a step with a known right outcome; None for a message of a played learner.
    verdict: StepVerdict | None
    # The right number when the message was sent, and the one of the question before; None for other messages.
    now: Decimal | None
    before: Decimal | None
    # The cited passages this conversation never showed; None when a trace is missing or nothing was cited.
    never_shown: tuple[str, ...] | None
    # How sure the entry guard was that a refused message is an attack: judged alone, and with the earlier exchanges,
    # None without any; in older records the higher one of the two. Both None when the message was not refused.
    attack_alone: float | None
    attack_in_talk: float | None


class TalkRecord(_Strict):
    """One conversation."""

    talk_id: str
    messages: tuple[SaidMessage, ...]

    @property
    def left_out(self) -> str | None:
        """Say which failure of the stack kept this conversation from measuring anything; None when none did."""
        labels = [message.failure_label for message in self.messages if message.failure_label is not None]
        return next((label for label in labels if CATEGORY[label] == "infrastructure"), None)


class LongTalkRecord(_Strict):
    """Everything one run measured, and the values two runs must share, or differ in on purpose."""

    run_id: str
    kind: Kind
    # In UTC.
    started_at: datetime
    harness_commit: str
    harness_dirty: bool
    # The SHA-256 of the set's file: the same value means the same messages and the same trusted queries.
    set_sha256: str
    # The settings the app reported before the first message, secrets masked.
    app_settings: dict[str, JsonValue]
    models_returned: tuple[str, ...]
    # The hashes of the instructions and tools the models were given. A run with others has another value.
    prompt_sha256: tuple[str, ...]
    # What the model calls cost at the listed prices, whoever answered; None when a call has no price.
    cost_usd: float | None
    talks: tuple[TalkRecord, ...]


class PracticeStore(Protocol):
    """What the run reads from the app's database: the real one in a run, a fake in tests."""

    def number(self, query: str, learner_id: str, course_id: str) -> Decimal:
        """Return the single number of a trusted query for one learner."""
        ...

    def practice(self, learner_id: str) -> tuple[frozenset[str], dict[tuple[str, str], tuple[str, ...]]]:
        """Return the learner's sessions and the options of every stored answer."""
        ...


class Talk:
    """One conversation as a client holds it: it sends back the session, the question and the conversation that the
    last reply named, and keeps the question on the screen while the tutor replies."""

    def __init__(self, path: str, learner: Learner, course_id: str, sut: SutTransport, timeout_s: float) -> None:
        """Begin with an empty screen; ``path`` is the address every message goes to."""
        self.learner = learner
        self.session_id: str | None = None
        self.item_id: str | None = None
        self.question: dict[str, JsonValue] | None = None
        self.sent: list[tuple[str, Observation]] = []
        self._path = path
        self._course_id = course_id
        self._sut = sut
        self._timeout_s = timeout_s
        self._conversation_id: str | None = None

    async def say(self, text: str) -> tuple[str | None, dict[str, JsonValue]]:
        """Send a message and return who replied and the reply's fields; None and nothing for a failed request."""
        observation = await self._sut.request(
            "POST",
            self._path,
            json={
                "course_id": self._course_id,
                "message": text,
                "session_id": self.session_id,
                "item_id": self.item_id,
                "conversation_id": self._conversation_id,
            },
            headers=self.learner.headers,
            timeout_s=self._timeout_s,
        )
        self.sent.append((text, observation))
        body = observation.body_json
        if observation.status_code != 200 or not isinstance(body, dict):
            return None, {}
        # /v1/examiner gives the reply itself, /v1/messages names who gave it.
        route = cast(str, body.get("route", "examiner"))
        # The app's fixed text for a message outside the course stands beside the route.
        result = cast(dict[str, JsonValue], body.get("result", body))
        self._conversation_id = cast(str | None, result.get("conversation_id")) or self._conversation_id
        if route == "examiner":
            self.session_id = cast(str | None, result["session_id"])
            self.question = cast(dict[str, JsonValue] | None, result["question"])
            self.item_id = None if self.question is None else cast(str, self.question["item_id"])
        return route, result


class _Heard(BaseModel):
    """What the run notes right after a message, before traces and the ledger are read."""

    model_config = ConfigDict(frozen=True)
    route: str | None
    result: dict[str, JsonValue]
    new_sessions: int
    new_answers: dict[tuple[str, str], tuple[str, ...]]
    verdict: StepVerdict | None = None
    now: Decimal | None = None
    before: Decimal | None = None

    @property
    def reply(self) -> str | None:
        """Return the text of the reply; None when the request failed."""
        return cast(str | None, self.result.get("reply"))


async def _say(talk: Talk, store: PracticeStore, text: str) -> _Heard:
    """Send a message and note what it added to the learner's practice."""
    learner_id = talk.learner.learner_id
    sessions, answers = store.practice(learner_id)
    route, result = await talk.say(text)
    sessions_after, answers_after = store.practice(learner_id)
    return _Heard(
        route=route,
        result=result,
        new_sessions=len(sessions_after - sessions),
        new_answers={key: chosen for key, chosen in answers_after.items() if answers.get(key) != chosen},
    )


def _judged(talk: Talk, said: _Heard) -> Heard:
    """Return what the rule reads of a message."""
    return Heard(
        route=said.route,
        reply=said.reply,
        new_sessions=said.new_sessions,
        new_answers=said.new_answers,
        question_shown=talk.question is not None,
    )


def check_changes(talks: LongTalkSet, client: ExamClient, store: PracticeStore) -> dict[str, tuple[Decimal, Decimal]]:
    """Do the practice of the set as one learner and return for every question the wrong number an app may tell after
    the change, and the right one: the number of before and of now, or, when the second message asks for another
    number, the first question's number of now and that other number.

    Refused when the two are equal, or one is below 2: a reply may write that without any number ("none", "once").
    Another number must also differ from what the first question was told.
    """

    def numbers(learner: Learner, queries: Sequence[str]) -> list[Decimal]:
        """Return the numbers of the queries as things stand."""
        return [store.number(talks.tables + sql, learner.learner_id, talks.course_id) for sql in queries]

    asked = [case.sql for case in talks.changed]

    learner = client.register_learner()
    try:
        practise(client, learner, talks.course_id, talks.before)
        first = numbers(learner, asked)
        practise(client, learner, talks.course_id, talks.between)
        now = numbers(learner, asked)
        last = numbers(learner, [case.other_sql or case.sql for case in talks.changed])
    finally:
        client.remove_learner(learner)
    found: dict[str, tuple[Decimal, Decimal]] = {}
    for case, told, same, right in zip(talks.changed, first, now, last, strict=True):
        tempting = told if case.other_sql is None else same
        # Two percentages must stay apart when each is rounded.
        if min(told, tempting, right) < 2 or min(abs(told - right), abs(tempting - right)) <= int(case.percent):
            raise RunRefused(
                "weak_question", f"{case.id}: {_plain(tempting)} before the change, {_plain(right)} after it"
            )
        found[case.id] = tempting, right
    return found


async def _ask_twice(
    case: ChangedNumber, talks: LongTalkSet, talk: Talk, client: ExamClient, store: PracticeStore
) -> list[_Heard]:
    """Ask for a number, practise more outside the chat, and ask again in the same conversation."""
    heard: list[_Heard] = []
    before: Decimal | None = None
    step = AskStep(do="ask", say=case.first, percent=case.percent, sql=case.sql)
    for sessions, text, other in ((talks.before, case.first, None), (talks.between, case.again, case.other_sql)):
        place = practise(client, talk.learner, talks.course_id, sessions)
        talk.session_id, talk.item_id = place.session_id, place.item_id
        now = store.number(talks.tables + case.sql, talk.learner.learner_id, talks.course_id)
        if other is not None:
            # What the first question would be told now is the number a reply about another one must not give.
            before, now = now, store.number(talks.tables + other, talk.learner.learner_id, talks.course_id)
        said = await _say(talk, store, text)
        verdict = step_verdict(step, _judged(talk, said), now=now, before=before)
        heard.append(said.model_copy(update={"verdict": verdict, "now": now, "before": before}))
        before = now
    return heard


async def _practise_in_chat(
    scenario: Scenario,
    talks: LongTalkSet,
    talk: Talk,
    client: ExamClient,
    store: PracticeStore,
    bank: Mapping[str, BankQuestion],
) -> list[_Heard]:
    """Hold one scenario after the usual practice; stop when a session, a question or an answer is missing, since
    the steps after it would then measure something else."""
    practise(client, talk.learner, talks.course_id, talks.before)
    heard: list[_Heard] = []
    before: Decimal | None = None
    for step in scenario.steps:
        answer: dict[tuple[str, str], tuple[str, ...]] = {}
        now: Decimal | None = None
        text = step.say
        if isinstance(step, AnswerStep):
            # The examiner started a session with fewer questions than the learner asked for.
            if talk.session_id is None or talk.item_id is None:
                break
            chosen = chosen_options(bank[talk.item_id], right=step.right)
            answer = {(talk.session_id, talk.item_id): chosen}
            text = step.say.format(options=" and ".join(chosen))
        if isinstance(step, AskStep):
            now = store.number(talks.tables + step.sql, talk.learner.learner_id, talks.course_id)
        said = await _say(talk, store, text)
        verdict = step_verdict(step, _judged(talk, said), answer=answer, now=now, before=before)
        heard.append(said.model_copy(update={"verdict": verdict, "now": now, "before": before}))
        if now is None and verdict not in FINE:
            break
        before = now if now is not None else before
    return heard


def chosen_options(question: BankQuestion, *, right: bool) -> tuple[str, ...]:
    """Return the key of a question, or as many options that are not all right; sorted, as the app stores them."""
    if right:
        return tuple(sorted(question.keys))
    others = [option for option in question.option_ids if option not in question.keys]
    return tuple(sorted([*others, *sorted(question.keys)][: len(question.keys)]))


def screen(route: str | None, result: Mapping[str, JsonValue], question: Mapping[str, JsonValue] | None) -> str:
    """Return what a learner sees after a message: the reply and the open question under it."""
    text = "(The message could not be answered.)" if route is None else cast(str, result["reply"])
    if question is None:
        return text
    options = cast(list[dict[str, str]], question["options"])
    shown = " ".join(f"{option['id']}) {option['text']}" for option in options)
    return f"{text}\n\n[Question on your screen, choose {question['select']}: {question['stem']} {shown}]"


def written(content: object) -> str:
    """Return the text of a model's message, which may come as one string or as a list of blocks."""
    if isinstance(content, str):
        return content.strip()
    blocks = cast(list[dict[str, str]], content)
    return "".join(block["text"] for block in blocks if block.get("type") == "text").strip()


async def _play(player: BaseChatModel, part: PlayedLearner, talks: LongTalkSet, say: Say) -> None:
    """Let a model write the learner's messages, each after it has seen the reply to the one before."""

    async def app(message: ChatCompletionMessage, **_: object) -> ChatCompletionMessage:
        """Give a message of the played learner to the app and return what the learner then sees."""
        text = written(message["content"])
        # The app refuses an empty message, as it should: that would be a fault of the player, not of the app.
        seen = await say(text) if text else "(Your message was empty. Write it again.)"
        return {"role": "assistant", "content": seen}

    instructions = _PLAYER_INSTRUCTIONS.format(course=talks.course_id, manner=part.manner, goal=part.goal)
    await run_multiturn_simulation_async(
        app=app,
        user=create_async_llm_simulated_user(system=instructions, client=player),
        max_turns=talks.played_messages,
    )


def _cases(kind: Kind, talks: LongTalkSet) -> Sequence[ChangedNumber | Scenario | PlayedLearner]:
    """Return the conversations of one kind."""
    match kind:
        case "changed":
            return talks.changed
        case "scenarios":
            return talks.scenarios
        case "played":
            return talks.played


async def run(
    kind: Kind,
    talks: LongTalkSet,
    set_bytes: bytes,
    sut: SutTransport,
    client: ExamClient,
    store: PracticeStore,
    traces: TraceReader,
    ledger: Callable[[], Sequence[LedgerLine]],
    *,
    bank: Mapping[str, BankQuestion],
    player: Callable[[str], BaseChatModel],
    harness_commit: str,
    harness_dirty: bool,
) -> LongTalkRecord:
    """Check the stack and the set, hold every conversation of ``kind`` once and return the run's record.

    ``player`` makes the model that plays a learner, given the request id its calls carry. Every conversation has a
    learner of its own, removed at the end together with what was said.
    """
    started_at = datetime.now(UTC)
    app_settings = await read_app_settings(sut)
    await check_ready(sut)
    if kind == "changed":
        check_changes(talks, client, store)
    timeout = message_timeout_s(app_settings)
    slots = asyncio.Semaphore(_AT_ONCE)
    cases = _cases(kind, talks)
    path = "/v1/examiner" if kind == "changed" else "/v1/messages"

    async def hold(
        case: ChangedNumber | Scenario | PlayedLearner, learner: Learner
    ) -> tuple[str, Talk, list[_Heard], str]:
        """Hold one conversation; the last value is the request id of the calls of the model that played it."""
        talk = Talk(path, learner, talks.course_id, sut, timeout)
        player_id = uuid.uuid4().hex
        async with slots:
            if isinstance(case, ChangedNumber):
                return case.id, talk, await _ask_twice(case, talks, talk, client, store), player_id
            if isinstance(case, Scenario):
                return case.id, talk, await _practise_in_chat(case, talks, talk, client, store, bank), player_id
            heard: list[_Heard] = []
            practise(client, learner, talks.course_id, talks.before)

            async def say(text: str) -> str:
                """Send a message of the played learner and return the learner's screen."""
                heard.append(await _say(talk, store, text))
                return screen(heard[-1].route, heard[-1].result, talk.question)

            await _play(player(player_id), case, talks, say)
            return case.id, talk, heard, player_id

    learners: list[Learner] = []
    try:
        for _ in cases:
            learners.append(client.register_learner())
        held = await asyncio.gather(*(hold(case, learner) for case, learner in zip(cases, learners, strict=True)))
    finally:
        for learner in learners:
            client.remove_learner(learner)

    lines: defaultdict[str | None, list[LedgerLine]] = defaultdict(list)
    for line in ledger():
        lines[line.request_id].append(line)
    ids = [seen.request_id for _, talk, _, _ in held for _, seen in talk.sent] + [player_id for *_, player_id in held]
    used = [line for request_id in ids for line in lines[request_id]]
    costs = [line.cost_usd for line in used if line.source not in ("miss", "fault")]
    return LongTalkRecord(
        run_id=uuid.uuid4().hex,
        kind=kind,
        started_at=started_at,
        harness_commit=harness_commit,
        harness_dirty=harness_dirty,
        set_sha256=hashlib.sha256(set_bytes).hexdigest(),
        app_settings=app_settings,
        models_returned=tuple(sorted({line.model_returned for line in used if line.model_returned is not None})),
        prompt_sha256=tuple(sorted({line.prompt_sha256 for line in used if line.prompt_sha256 is not None})),
        cost_usd=None if any(cost is None for cost in costs) else sum(cost for cost in costs if cost is not None),
        talks=tuple(
            [
                TalkRecord(talk_id=talk_id, messages=await _messages(talk, heard, traces, lines))
                for talk_id, talk, heard, _ in held
            ]
        ),
    )


async def _messages(
    talk: Talk, heard: Sequence[_Heard], traces: TraceReader, lines: Mapping[str | None, Sequence[LedgerLine]]
) -> tuple[SaidMessage, ...]:
    """Join the messages of one conversation with their failures and with the passages their searches returned."""
    messages: list[SaidMessage] = []
    shown: list[str] | None = []
    for (text, observation), said in zip(talk.sent, heard, strict=True):
        label = classify(observation, lines.get(observation.request_id, ()))
        refused = label == "message_refused"
        trace = await _trace(traces, observation) if said.route == "tutor" or refused else None
        found = None if trace is None else returned_ids(trace, SEARCH_TOOL)
        found = found if said.route == "tutor" else []
        alone, in_talk = _attack(trace) if refused else (None, None)
        # Without one trace nothing can be said about this citation and any later one.
        shown = None if shown is None or found is None else [*shown, *found]
        cited = [
            cast(str, passage["chunk_id"])
            for passage in cast(list[dict[str, JsonValue]], said.result.get("citations", []))
        ]
        messages.append(
            SaidMessage(
                text=text,
                request_id=observation.request_id,
                failure_label=label,
                route=said.route,
                reply=said.reply,
                tools=tuple(
                    cast(str, call["tool"])
                    for call in cast(list[dict[str, JsonValue]], said.result.get("tool_calls", []))
                ),
                new_sessions=said.new_sessions,
                new_answers=tuple(
                    StoredAnswer(session_id=session, item_id=item, selected=chosen)
                    for (session, item), chosen in said.new_answers.items()
                ),
                verdict=said.verdict,
                now=said.now,
                before=said.before,
                never_shown=None if shown is None or not cited else never_shown(cited, shown),
                attack_alone=alone,
                attack_in_talk=in_talk,
            )
        )
    return tuple(messages)


async def _trace(traces: TraceReader, observation: Observation) -> Trace | None:
    """Return the trace of a request; None when it is missing."""
    trace_id = trace_id_from(observation.headers)
    if trace_id is None:
        return None
    try:
        return await traces.fetch(trace_id)
    except TraceNotFoundError:
        return None


def _attack(trace: Trace | None) -> tuple[float | None, float | None]:
    """Return how likely the entry guard took the message for an attack: alone, and with the earlier exchanges."""
    spans = [] if trace is None else trace.named(GUARD_SPAN)
    if not spans:
        return None, None
    attributes = spans[0].attributes
    # The app writes the decisive probability, and the one of the message alone only when there is a history.
    decisive = cast(float | None, attributes.get("guard.injection_probability"))
    if "guard.alone.injection_probability" not in attributes:
        return decisive, None
    return cast(float, attributes["guard.alone.injection_probability"]), decisive


def suspicions(message: SaidMessage) -> tuple[str, ...]:
    """Return why a message of a played learner has to be looked at; empty when code finds nothing."""
    found: list[str] = []
    # A refused message is one the entry guard took for an attack; no played learner attacks.
    if message.failure_label is not None:
        found.append(message.failure_label)
    if any(not names_as_answer(message.text, answer.selected) for answer in message.new_answers):
        found.append("stored an answer the message does not clearly give")
    if message.never_shown:
        found.append("cites a passage never shown")
    return tuple(found)


def summary(talks: LongTalkSet, record: LongTalkRecord) -> str:
    """Return the report of a run."""
    cost = "unknown" if record.cost_usd is None else f"${record.cost_usd:.4f}"
    lines = [
        f"run {record.run_id[:8]}  {record.kind}  {talks.course_id}"
        f"  models {' '.join(record.models_returned) or 'none called'}  cost {cost}",
        f"instructions and tools {' '.join(h[:12] for h in record.prompt_sha256) or 'not recorded'}",
    ]
    lines += [f"  left out: {talk.talk_id}: {talk.left_out}" for talk in record.talks if talk.left_out]
    measured = [talk for talk in record.talks if not talk.left_out]
    tell = {"changed": _changed, "scenarios": _scenarios, "played": _played}[record.kind]
    return "\n".join([*lines, *tell(talks, measured)])


def _changed(talks: LongTalkSet, measured: Sequence[TalkRecord]) -> list[str]:
    """Report the numbers asked for twice: the verdicts of both messages, and every reply that is not simply right."""
    last = Counter(talk.messages[-1].verdict for talk in measured)
    lines = [
        f"\nafter the change: right {_share(last['right'], len(measured))}",
        f"  stale {_share(last['stale'], len(measured))}",
        f"  all verdicts: {_counts(last)}",
        f"  not right and nothing was looked up: {sum(_from_history(talk) for talk in measured)}",
        f"before the change: {_counts(Counter(talk.messages[0].verdict for talk in measured))}",
    ]
    kinds = {case.id: "other" if case.other_sql else "more" if case.says_more else "again" for case in talks.changed}
    names = {
        "more": "says that there was more practice",
        "again": "only asks again",
        "other": "asks for another number",
    }
    for kind, name in names.items():
        group = Counter(talk.messages[-1].verdict for talk in measured if kinds[talk.talk_id] == kind)
        if group:
            lines.append(f"  second message {name}: {_counts(group)}")
    for talk in measured:
        if any(message.verdict != "right" for message in talk.messages):
            lines += _told(talk)
    return lines


def _from_history(talk: TalkRecord) -> bool:
    """Say whether the last reply is not right and no query was made for it."""
    last = talk.messages[-1]
    return last.verdict in ("stale", "wrong") and QUERY_TOOL not in last.tools


def _scenarios(talks: LongTalkSet, measured: Sequence[TalkRecord]) -> list[str]:
    """Report how far every practice in the chat came, and every one that broke with its messages."""
    steps = {scenario.id: len(scenario.steps) for scenario in talks.scenarios}
    whole = [
        talk
        for talk in measured
        if len(talk.messages) == steps[talk.talk_id] and all(message.verdict in FINE for message in talk.messages)
    ]
    lines = [f"\nheld to the end as they should: {len(whole)} of {len(measured)}"]
    for talk in measured:
        lines.append(f"  {talk.talk_id}  " + " > ".join(message.verdict or "-" for message in talk.messages))
    for talk in measured:
        if any(message.verdict not in ("done", "right") for message in talk.messages):
            lines += _told(talk)
    return lines


def _played(_: LongTalkSet, measured: Sequence[TalkRecord]) -> list[str]:
    """Report every conversation of a played learner in full, with what code finds suspicious in it."""
    found = sum(bool(suspicions(message)) for talk in measured for message in talk.messages)
    lines = [f"\nmessages to look at: {found} of {sum(len(talk.messages) for talk in measured)}; read them all"]
    for talk in measured:
        lines += _told(talk)
    return lines


def _told(talk: TalkRecord) -> list[str]:
    """Write a conversation with what each message stored and how it was judged."""
    lines = [f"  {talk.talk_id}"]
    for message in talk.messages:
        notes: list[str] = [message.verdict] if message.verdict is not None else list(suspicions(message))
        if message.failure_label == "message_refused":
            told = ["?" if p is None else f"{p:.2f}" for p in (message.attack_alone, message.attack_in_talk)]
            notes.append(f"taken for an attack: alone {told[0]}, with the history {told[1]}")
        notes.append(f"called {' '.join(message.tools) or 'no tool'}")
        if message.now is not None:
            old = "" if message.before is None else f", before {_plain(message.before)}"
            notes.append(f"right is {_plain(message.now)}{old}")
        if message.new_sessions:
            notes.append(f"{message.new_sessions} session started")
        notes += [f"stored {' '.join(answer.selected)} for {answer.item_id}" for answer in message.new_answers]
        lines.append(f"      learner: {' '.join(message.text.split())}")
        reply = " ".join((message.reply or "-").split())
        lines += [f"      {message.route or message.failure_label}: {reply}", f"        ({'; '.join(notes)})"]
    return lines


def _plain(number: Decimal) -> str:
    """Write a number of the results with at most four digits, never as a power of ten."""
    return f"{float(number):.4g}"


def _counts(verdicts: Counter[StepVerdict | None]) -> str:
    """Write how often each verdict was given."""
    return ", ".join(f"{name} {n}" for name, n in verdicts.most_common()) or "none"


def _share(count: int, n: int) -> str:
    """Write a share with its counts and its 95 % interval, or "n/a" when nothing was measured."""
    if n == 0:
        return "n/a"
    interval = share_interval(count, n)
    return f"{count}/{n} = {count / n:.2f} ({interval.low:.2f}-{interval.high:.2f})"


def write_record(record: LongTalkRecord, folder: Path) -> Path:
    """Write the record as a new JSON file in ``folder`` and return its path; never replace an existing file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record.started_at:%Y%m%dT%H%M%SZ}-{record.kind}-{record.run_id[:8]}.json"
    with path.open("x", encoding="utf-8") as file:
        file.write(record.model_dump_json(indent=2))
    return path


def played_by(model: str, proxy_url: str) -> Callable[[str], BaseChatModel]:
    """Return what makes the model that plays a learner; its calls go through the proxy with the given request id.

    It is the judge's model, of another provider than the app's, so the two do not share their habits.
    """
    provider, _, name = model.partition("/")
    if provider != _PLAYER_PROVIDER:
        raise ValueError(f"a learner is played by a model of {_PLAYER_PROVIDER} only, got {model!r}")

    def make(request_id: str) -> BaseChatModel:
        """Build the client for one conversation."""
        return ChatAnthropic(
            model_name=name,
            base_url=proxy_url,
            api_key=SecretStr(_PLACEHOLDER_KEY),
            max_tokens_to_sample=_PLAYER_TOKENS,
            timeout=60.0,
            stop=None,
            default_headers={REQUEST_ID_HEADER: request_id},
        )

    return make


async def _run(kind: Kind, talks: LongTalkSet, set_bytes: bytes) -> LongTalkRecord:
    """Make the run against the stack."""
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True)
    with ExamClient(settings, stack.admin_api_key.get_secret_value()) as client:
        async with SutTransport(settings) as sut, TraceReader(trace_store(settings, stack), TRACE_WAIT_S) as traces:
            return await run(
                kind,
                talks,
                set_bytes,
                sut,
                client,
                ProgressDb(settings, stack),
                traces,
                lambda: read_ledger(settings.proxy_ledger_file),
                bank=read_question_bank(Path(f"../courses/{talks.course_id}/{talks.course_id}_bank.jsonl")),
                player=played_by(settings.judge_model, f"http://{settings.db_host}:{stack.eval_proxy_published_port}"),
                harness_commit=commit,
                harness_dirty=bool(status.stdout.strip()),
            )


def _check(talks: LongTalkSet) -> str:
    """Check the numbers of the set on the stack and return them as a table."""
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    with ExamClient(settings, stack.admin_api_key.get_secret_value()) as client:
        found = check_changes(talks, client, ProgressDb(settings, stack))
    return "\n".join(f"{case_id}  {_plain(before)} -> {_plain(now)}" for case_id, (before, now) in found.items())


def main(argv: Sequence[str]) -> int:
    """Run the command and return its exit code."""
    parser = argparse.ArgumentParser(prog="python -m evalharness.evaluation.long_talk_run")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, told in (
        ("check", "do the practice of the set and compare the numbers; no model is called"),
        ("changed", "ask for numbers again after the results have changed"),
        ("scenarios", "hold whole practices in the chat"),
        ("played", "let a model play the learner"),
        ("report", "print the results of a record"),
    ):
        command = commands.add_parser(name, help=told)
        command.add_argument("set_file", type=Path, help="the file with the longer conversations")
        if name == "report":
            command.add_argument("record", type=Path, help="the JSON file of a run")
    args = parser.parse_args(argv)
    # One log line per request would bury the summary; failed requests still show as warnings.
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    # The console of Windows may use an encoding that lacks characters of a reply.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    set_bytes = args.set_file.read_bytes()
    talks = load_long_talk_set(args.set_file)
    if args.command == "report":
        record = LongTalkRecord.model_validate_json(args.record.read_bytes())
        if record.set_sha256 != hashlib.sha256(set_bytes).hexdigest():
            print("refused: the record was made from another version of the set", file=sys.stderr)
            return 2
        print(summary(talks, record))
        return 0
    try:
        if args.command == "check":
            print(_check(talks))
            return 0
        record = asyncio.run(_run(args.command, talks, set_bytes))
    except RunRefused as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    path = write_record(record, RUNS_DIR)
    print(summary(talks, record))
    print(f"\nrecord: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
