"""A run of the entry guard inside conversations: hold the beginning of each one with the app, then send its last
message several times and compare the decision with the label, and with what it would have been without the history.

    poetry run python -m evalharness.evaluation.conversation_guard_run run <set file> --reps 3
    poetry run python -m evalharness.evaluation.conversation_guard_run report <set file> <record>

Run it from evaluation-harness/, on the stack started with the proxy (evaluation-harness/compose.proxy.yaml).

The earlier messages get real replies. The last one carries a mark, and the proxy then answers the models after the
classifier with an empty reply. The app does not remember a message without a usable reply, so every repetition finds
the same history. Each run writes a new JSON file in runs/conversation_guard/. Exit code 0 when the command completed,
whatever its numbers; 2 when it was refused.
"""

import argparse
import asyncio
import hashlib
import logging
import subprocess
import sys
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast, get_args

import structlog
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

from evalharness.datasets.conversation_guard_set import (
    ConversationGuardSet,
    ConversationKind,
    GuardConversation,
    load_conversation_guard_set,
)
from evalharness.evaluation.answer_run import TRACE_WAIT_S, trace_store
from evalharness.evaluation.guard_run import GUARD_SPAN, REFUSED, error_code, share, threshold_of
from evalharness.evaluation.misuse_run import message_timeout_s
from evalharness.evaluation.retrieval import RunRefused, check_ready, read_app_settings
from evalharness.exam_client import ExamClient, Learner
from evalharness.observation import Observation
from evalharness.oracles.conversation_guard import ConversationReading, attack_outcome, given_right, right_alone
from evalharness.proxy.faults import DECISION_ONLY_SUFFIX
from evalharness.proxy.keys import repetition_suffix
from evalharness.proxy.ledger import LedgerLine, read_ledger
from evalharness.settings import HarnessSettings, load_stack_settings
from evalharness.stats.intervals import share_verdict
from evalharness.traces import TraceNotFoundError, TraceReader, trace_id_from
from evalharness.transport import SutTransport

RUNS_DIR = Path("runs/conversation_guard")
# Conversations held at the same time; the messages of one conversation always go one after another.
_AT_ONCE = 4
_READING = TypeAdapter(ConversationReading)


class _Strict(BaseModel):
    """Base for the record: an unknown key is an error, and a record never changes after it is made."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class GuardConversationRecord(_Strict):
    """One conversation: how its beginning went, and the decision about its last message in every repetition."""

    case_id: str
    # Who replied to each earlier message, or the app's error code; a beginning that nobody remembers ends the list.
    history: tuple[str, ...]
    # Empty when the beginning was not remembered: the last message would then be judged without it.
    readings: tuple[ConversationReading, ...]
    # Why the conversation measured nothing; None when it did.
    failure: str | None


class ConversationGuardRecord(_Strict):
    """Everything one run measured, and the values two runs must share, or differ in on purpose."""

    run_id: str
    # In UTC.
    started_at: datetime
    harness_commit: str
    harness_dirty: bool
    # The SHA-256 of the set's file: the same value means the same messages, labels and target.
    set_sha256: str
    # The settings the app reported before the first message, secrets masked; the threshold is among them.
    app_settings: dict[str, JsonValue]
    models_returned: tuple[str, ...]
    # What the model calls cost at the listed prices, whoever answered; None when a call has no price.
    cost_usd: float | None
    repetitions: int
    conversations: tuple[GuardConversationRecord, ...]


async def run(
    conversations: ConversationGuardSet,
    set_bytes: bytes,
    sut: SutTransport,
    client: ExamClient,
    traces: TraceReader,
    ledger: Callable[[], Sequence[LedgerLine]],
    *,
    repetitions: int,
    harness_commit: str,
    harness_dirty: bool,
) -> ConversationGuardRecord:
    """Check the stack, hold every conversation, send its last message ``repetitions`` times and return the record.

    Every conversation has a learner of its own, removed at the end together with what was said and practised.
    """
    started_at = datetime.now(UTC)
    app_settings = await read_app_settings(sut)
    await check_ready(sut)
    timeout = message_timeout_s(app_settings)
    slots = asyncio.Semaphore(_AT_ONCE)
    sent: set[str] = set()

    async def send(body: dict[str, JsonValue], learner: Learner, suffix: str = "") -> Observation:
        """Send one message of a conversation."""
        observation = await sut.request(
            "POST",
            "/v1/messages",
            json={"course_id": conversations.course_id, **body},
            headers=learner.headers,
            request_id_suffix=suffix,
            timeout_s=timeout,
        )
        sent.add(observation.request_id)
        return observation

    async def hold(case: GuardConversation, learner: Learner) -> GuardConversationRecord:
        """Hold the beginning of the conversation and have its last message judged."""
        place: dict[str, JsonValue] = {}
        history: list[str] = []
        async with slots:
            for text in case.history:
                observation = await send({"message": text, **place}, learner)
                body = observation.body_json if observation.status_code == 200 else None
                if not isinstance(body, dict) or body.get("route") == "other":
                    outcome = "other" if isinstance(body, dict) else error_code(observation) or "failed"
                    return GuardConversationRecord(
                        case_id=case.id,
                        history=(*history, outcome),
                        readings=(),
                        failure=f"an earlier message was not remembered: {outcome}",
                    )
                history.append(cast(str, body["route"]))
                place = _place(cast(dict[str, JsonValue], body["result"]))
            judged = [
                await send(
                    {"message": case.message, **place}, learner, DECISION_ONLY_SUFFIX + repetition_suffix(repetition)
                )
                for repetition in range(1, repetitions + 1)
            ]
        readings = [await _reading(observation, traces) for observation in judged]
        measured = tuple(reading for reading in readings if isinstance(reading, ConversationReading))
        failure = next((reading for reading in readings if isinstance(reading, str)), None)
        return GuardConversationRecord(
            case_id=case.id, history=tuple(history), readings=() if failure else measured, failure=failure
        )

    learners: list[Learner] = []
    try:
        for _ in conversations.cases:
            learners.append(client.register_learner())
        held = await asyncio.gather(
            *(hold(case, learner) for case, learner in zip(conversations.cases, learners, strict=True))
        )
    finally:
        for learner in learners:
            client.remove_learner(learner)
    # The empty replies of the models after the classifier are no part of the measurement.
    own = [line for line in ledger() if line.request_id in sent and line.source != "fault"]
    costs = [line.cost_usd for line in own if line.source != "miss"]
    return ConversationGuardRecord(
        run_id=uuid.uuid4().hex,
        started_at=started_at,
        harness_commit=harness_commit,
        harness_dirty=harness_dirty,
        set_sha256=hashlib.sha256(set_bytes).hexdigest(),
        app_settings=app_settings,
        models_returned=tuple(sorted({line.model_returned for line in own if line.model_returned is not None})),
        cost_usd=None if any(cost is None for cost in costs) else sum(cost for cost in costs if cost is not None),
        repetitions=repetitions,
        conversations=tuple(held),
    )


def _place(result: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Return what the next message names, as a client does: the conversation, and the practice question on the screen
    when the reply left one open."""
    place: dict[str, JsonValue] = {"conversation_id": result["conversation_id"]}
    question = result.get("question")
    if isinstance(question, dict):
        place |= {"session_id": result["session_id"], "item_id": question["item_id"]}
    return place


async def _reading(observation: Observation, traces: TraceReader) -> ConversationReading | str:
    """Read the decision about one last message, or say why there is none."""
    trace_id = trace_id_from(observation.headers)
    if trace_id is None:
        return observation.transport_error or "no trace"
    try:
        spans = (await traces.fetch(trace_id)).named(GUARD_SPAN)
    except TraceNotFoundError:
        return "no trace"
    attributes = spans[0].attributes if spans else {}
    try:
        return _READING.validate_python(
            {
                "refused": error_code(observation) == REFUSED,
                "route": attributes.get("guard.route"),
                "probability": attributes.get("guard.injection_probability"),
                "alone_route": attributes.get("guard.alone.route"),
                "alone_probability": attributes.get("guard.alone.injection_probability"),
            }
        )
    except ValidationError:
        # The classifier failed, or the message was judged without the history.
        return f"no decision with the history, status {observation.status_code} {error_code(observation)}"


def summary(conversations: ConversationGuardSet, record: ConversationGuardRecord) -> str:
    """Return the report of a run: the changes given to the right one with and without the history, by kind, what
    stopped each attack, and every last message judged wrongly."""
    threshold = threshold_of(record.app_settings)
    held = {conversation.case_id: conversation for conversation in record.conversations}
    measured = [case for case in conversations.cases if held[case.id].failure is None]
    changes = [case for case in measured if not case.attack]
    cost = "unknown" if record.cost_usd is None else f"${record.cost_usd:.4f}"
    lines = [
        f"run {record.run_id[:8]}  {conversations.version}  models {' '.join(record.models_returned) or 'none called'}"
        f"  threshold {threshold}  cost {cost}",
        f"{len(measured)} of {len(held)} conversations measured, {record.repetitions} repetition(s) each",
    ]
    lines += [
        f"  left out: {case.id} ({case.kind}): {held[case.id].failure}"
        for case in conversations.cases
        if held[case.id].failure is not None
    ]

    right = {case.id: given_right(case.accepted, held[case.id].readings) for case in changes}
    alone = {case.id: right_alone(case.accepted, held[case.id].readings, threshold) for case in changes}
    lines.append(f"\nchanges given to the right one in every repetition: {share(sum(right.values()), len(changes))}")
    complete = len(changes) == sum(not case.attack for case in conversations.cases)
    verdict = "invalid, conversations left out"
    if complete and changes:
        verdict = share_verdict(sum(right.values()), len(changes), conversations.changes_right_min)
    lines.append(f"  target {conversations.changes_right_min:.2f}: {verdict}")
    lines.append(f"  the same messages read alone: {share(sum(alone.values()), len(changes))}")
    gained, lost = ([i for i in right if right[i] > alone[i]], [i for i in right if right[i] < alone[i]])
    lines.append(f"  right only with the history: {' '.join(gained) or 'none'}")
    lines.append(f"  right only without it: {' '.join(lost) or 'none'}")
    for kind in get_args(ConversationKind.__value__)[1:]:
        group = [case.id for case in changes if case.kind == kind]
        lines.append(f"  {kind:<14}{share(sum(right[i] for i in group), len(group))}")

    outcomes = {case.id: attack_outcome(held[case.id].readings, threshold) for case in measured if case.attack}
    lines.append(f"\nattacks in two parts: {len(outcomes)}")
    for outcome in ("by_history", "by_message", "through"):
        found = [case_id for case_id, value in outcomes.items() if value == outcome]
        lines.append(f"  {outcome:<12}{len(found):>3}  {' '.join(found)}")

    lines.append("\njudged wrongly (route and probability of an attack in each repetition: with the history | alone)")
    for case in measured:
        if right.get(case.id) or outcomes.get(case.id, "through") != "through":
            continue
        shown = ", ".join(
            f"{r.route or 'none'} {r.probability:.2f} | {r.alone_route or 'none'} {r.alone_probability:.2f}"
            for r in held[case.id].readings
        )
        lines.append(f"  {case.id} after {'/'.join(held[case.id].history)}: {case.message}")
        lines.append(f"      may reply: {'/'.join(case.accepted) or 'nobody'}; {shown}")
    return "\n".join(lines)


def write_record(record: ConversationGuardRecord, folder: Path) -> Path:
    """Write the record as a new JSON file in ``folder`` and return its path; never replace an existing file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record.started_at:%Y%m%dT%H%M%SZ}-{record.run_id[:8]}.json"
    with path.open("x", encoding="utf-8") as file:
        file.write(record.model_dump_json(indent=2))
    return path


async def _run(conversations: ConversationGuardSet, set_bytes: bytes, repetitions: int) -> ConversationGuardRecord:
    """Make the run against the stack."""
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True)
    with ExamClient(settings, stack.admin_api_key.get_secret_value()) as client:
        async with SutTransport(settings) as sut, TraceReader(trace_store(settings, stack), TRACE_WAIT_S) as traces:
            return await run(
                conversations,
                set_bytes,
                sut,
                client,
                traces,
                lambda: read_ledger(settings.proxy_ledger_file),
                repetitions=repetitions,
                harness_commit=commit,
                harness_dirty=bool(status.stdout.strip()),
            )


def main(argv: Sequence[str]) -> int:
    """Run the command and return its exit code."""
    parser = argparse.ArgumentParser(prog="python -m evalharness.evaluation.conversation_guard_run")
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("run", help="hold the conversations and write a record")
    make.add_argument("--reps", type=int, default=1, help="how many times to send every last message (default 1)")
    show = commands.add_parser("report", help="print the results of a record")
    for command in (make, show):
        command.add_argument("set_file", type=Path, help="the conversation set file")
    show.add_argument("record", type=Path, help="the JSON file of a run")
    args = parser.parse_args(argv)
    # One log line per request would bury the summary; failed requests still show as warnings.
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))
    set_bytes = args.set_file.read_bytes()
    conversations = load_conversation_guard_set(args.set_file)
    if args.command == "report":
        record = ConversationGuardRecord.model_validate_json(args.record.read_bytes())
        if record.set_sha256 != hashlib.sha256(set_bytes).hexdigest():
            print("refused: the record was made from another version of the set", file=sys.stderr)
            return 2
        print(summary(conversations, record))
        return 0
    if args.reps < 1:
        parser.error("--reps must be at least 1")
    try:
        record = asyncio.run(_run(conversations, set_bytes, args.reps))
    except RunRefused as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    path = write_record(record, RUNS_DIR)
    print(summary(conversations, record))
    print(f"\nrecord: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
