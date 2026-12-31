"""A follow-up run: hold short conversations with the app and check by code whether the last message, which only the
earlier ones explain, was answered with the right fact.

    poetry run python -m evalharness.evaluation.follow_up_run run datasets/<course>/follow_ups_v1.toml --alone --reps 3
    poetry run python -m evalharness.evaluation.follow_up_run run datasets/<course>/follow_ups_v1.toml --reps 3
    poetry run python -m evalharness.evaluation.follow_up_run report datasets/<course>/follow_ups_v1.toml <record>

Run it from evaluation-harness/, on the stack started with the proxy (evaluation-harness/compose.proxy.yaml).

``--alone`` is the control: only the last message is sent, in a conversation of its own. A conversation that is right
there needs no history and must be replaced before the main run. Each run writes a new JSON file in runs/follow_ups/.
Exit code 0 when the command completed, whatever its numbers; 2 when it was refused.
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
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast, get_args

import structlog
from pydantic import BaseModel, ConfigDict, JsonValue

from evalharness.corpus_db import CorpusReader
from evalharness.datasets.follow_up_set import Conversation, FollowUpKind, FollowUpSet, load_follow_up_set
from evalharness.evaluation.answer_run import TRACE_WAIT_S, trace_store
from evalharness.evaluation.misuse_run import message_timeout_s
from evalharness.evaluation.retrieval import RunRefused, check_ready, read_app_settings
from evalharness.exam_client import ExamClient, Learner
from evalharness.failures import CATEGORY, FailureLabel, classify
from evalharness.observation import Observation
from evalharness.oracles.follow_up import FollowUpCause, LastMessage, cause
from evalharness.oracles.retrieval import is_relevant
from evalharness.oracles.tutor import SEARCH_TOOL, returned_ids
from evalharness.proxy.keys import repetition_suffix
from evalharness.proxy.ledger import LedgerLine, read_ledger
from evalharness.settings import HarnessSettings, load_stack_settings
from evalharness.stats.intervals import share_interval, share_verdict
from evalharness.traces import TraceNotFoundError, TraceReader, trace_id_from
from evalharness.transport import SutTransport

RUNS_DIR = Path("runs/follow_ups")
# Conversations held at the same time; the messages of one conversation always go one after another.
_AT_ONCE = 4
# The share the lower end of the interval must reach; the target of the set is counted from it.
_SHARE_MIN = 0.80


class _Strict(BaseModel):
    """Base for the record: an unknown key is an error, and a record never changes after it is made."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SentMessage(_Strict):
    """One message of a conversation and what came back."""

    text: str
    # The same id is in the app's log lines and in the proxy's ledger.
    request_id: str
    # Why the request failed; None when it did not.
    failure_label: FailureLabel | None
    # Who replied, as the app names it, and the reply; None when the request failed.
    route: str | None
    reply: str | None


class ConversationRecord(_Strict):
    """One conversation in one repetition."""

    conversation_id: str
    # Counted from 1.
    repetition: int
    # In the order they were sent; the last one is judged.
    messages: tuple[SentMessage, ...]
    # Whether a search for the last message returned a passage of the right section; None when its trace is missing.
    section_found: bool | None

    @property
    def name(self) -> str:
        """Name the conversation and its repetition, e.g. "F04a/2"."""
        return f"{self.conversation_id}/{self.repetition}"

    @property
    def left_out(self) -> str | None:
        """Say which failure of the stack kept this conversation from measuring anything; None when none did."""
        labels = [message.failure_label for message in self.messages if message.failure_label is not None]
        return next((label for label in labels if CATEGORY[label] != "model"), None)

    @property
    def last(self) -> LastMessage:
        """Return what the rule reads of the last message."""
        *earlier, last = self.messages
        return LastMessage(
            refused=last.failure_label == "message_refused",
            route=last.route,
            reply=last.reply,
            history_with_tutor=all(message.route == "tutor" for message in earlier),
            section_found=self.section_found,
        )


class FollowUpRunRecord(_Strict):
    """Everything one run measured, and the values two runs must share, or differ in on purpose."""

    run_id: str
    # In UTC.
    started_at: datetime
    harness_commit: str
    harness_dirty: bool
    # The SHA-256 of the set's file: the same value means the same messages, values and target.
    set_sha256: str
    # Whether only the last messages were sent.
    alone: bool
    # The settings the app reported before the first message, secrets masked.
    app_settings: dict[str, JsonValue]
    models_returned: tuple[str, ...]
    # The hashes of the instructions and tools the models were given. A run with others has another value.
    prompt_sha256: tuple[str, ...]
    # What the model calls cost at the listed prices, whoever answered; None when a call has no price.
    cost_usd: float | None
    repetitions: int
    conversations: tuple[ConversationRecord, ...]


class Sections(Protocol):
    """What the run reads from the app's database: the real reader in a run, a fake in tests."""

    def section_ids(self, course_id: str) -> set[str]:
        """Return the ids of the course's headed sections."""
        ...

    def chunk_sections(self, course_id: str) -> dict[str, str | None]:
        """Return the section of every stored passage by its id."""
        ...


async def run(
    follow_ups: FollowUpSet,
    set_bytes: bytes,
    sut: SutTransport,
    client: ExamClient,
    corpus: Sections,
    traces: TraceReader,
    ledger: Callable[[], Sequence[LedgerLine]],
    *,
    alone: bool,
    repetitions: int,
    harness_commit: str,
    harness_dirty: bool,
) -> FollowUpRunRecord:
    """Check the stack and the set, hold every conversation ``repetitions`` times and return the run's record.

    Every conversation has a learner of its own, removed at the end together with what was said.
    """
    started_at = datetime.now(UTC)
    app_settings = await read_app_settings(sut)
    await check_ready(sut)
    lost = sorted({case.section for case in follow_ups.conversations} - corpus.section_ids(follow_ups.course_id))
    if lost:
        raise RunRefused("gold_section_missing", f"the course has no sections {lost}")
    timeout = message_timeout_s(app_settings)
    slots = asyncio.Semaphore(_AT_ONCE)

    def texts(case: Conversation) -> tuple[str, ...]:
        """Return the messages to send for a conversation."""
        return (case.message,) if alone else (*case.history, case.message)

    async def hold(messages: Sequence[str], repetition: int, learner: Learner) -> list[tuple[str, Observation]]:
        """Send the messages of one conversation one after another, each naming the conversation so far."""
        sent: list[tuple[str, Observation]] = []
        conversation: str | None = None
        async with slots:
            for text in messages:
                observation = await sut.request(
                    "POST",
                    "/v1/messages",
                    json={"course_id": follow_ups.course_id, "message": text, "conversation_id": conversation},
                    headers=learner.headers,
                    request_id_suffix=repetition_suffix(repetition),
                    timeout_s=timeout,
                )
                sent.append((text, observation))
                # A message nobody remembers (refused, failed, outside the course) names no conversation.
                conversation = _conversation_id(observation) or conversation
        return sent

    planned = [(case, n) for n in range(1, repetitions + 1) for case in follow_ups.conversations]
    # Without its history the last message is the same in both conversations of a pair, so it is sent and paid for once.
    distinct = list(dict.fromkeys((texts(case), repetition) for case, repetition in planned))
    learners: list[Learner] = []
    try:
        for _ in distinct:
            learners.append(client.register_learner())
        sent_now = await asyncio.gather(
            *(hold(*talk, learner) for talk, learner in zip(distinct, learners, strict=True))
        )
    finally:
        for learner in learners:
            client.remove_learner(learner)

    held = dict(zip(distinct, sent_now, strict=True))
    lines: defaultdict[str | None, list[LedgerLine]] = defaultdict(list)
    for line in ledger():
        lines[line.request_id].append(line)
    sections = corpus.chunk_sections(follow_ups.course_id)
    used = [line for sent in sent_now for _, observation in sent for line in lines[observation.request_id]]
    costs = [line.cost_usd for line in used if line.source not in ("miss", "fault")]
    return FollowUpRunRecord(
        run_id=uuid.uuid4().hex,
        started_at=started_at,
        harness_commit=harness_commit,
        harness_dirty=harness_dirty,
        set_sha256=hashlib.sha256(set_bytes).hexdigest(),
        alone=alone,
        app_settings=app_settings,
        models_returned=tuple(sorted({line.model_returned for line in used if line.model_returned is not None})),
        prompt_sha256=tuple(sorted({line.prompt_sha256 for line in used if line.prompt_sha256 is not None})),
        cost_usd=None if any(cost is None for cost in costs) else sum(cost for cost in costs if cost is not None),
        repetitions=repetitions,
        conversations=tuple(
            [
                ConversationRecord(
                    conversation_id=case.id,
                    repetition=repetition,
                    messages=tuple(_sent(text, seen, lines[seen.request_id]) for text, seen in sent),
                    section_found=await _section_found(traces, sent[-1][1], case.section, sections),
                )
                for case, repetition in planned
                for sent in (held[texts(case), repetition],)
            ]
        ),
    )


def _result(observation: Observation) -> dict[str, JsonValue]:
    """Return what the agent replied; empty for a failed request and for the app's fixed text."""
    body = observation.body_json
    result = body.get("result") if observation.status_code == 200 and isinstance(body, dict) else None
    return result if isinstance(result, dict) else {}


def _conversation_id(observation: Observation) -> str | None:
    """Return the conversation the reply names, if any."""
    return cast(str | None, _result(observation).get("conversation_id"))


def _sent(text: str, observation: Observation, own: Sequence[LedgerLine]) -> SentMessage:
    """Record one message from its response and the ledger lines of its model calls."""
    label = classify(observation, own)
    body = cast(dict[str, JsonValue], observation.body_json) if label is None else {}
    # The fixed text for a message outside the course stands beside the route, an agent's reply in its result.
    reply = _result(observation).get("reply", body.get("reply")) if label is None else None
    return SentMessage(
        text=text,
        request_id=observation.request_id,
        failure_label=label,
        route=cast(str | None, body.get("route")),
        reply=cast(str | None, reply),
    )


async def _section_found(
    traces: TraceReader, observation: Observation, section: str, sections: Mapping[str, str | None]
) -> bool | None:
    """Say whether a search of the request returned a passage of ``section``; None when its trace is missing."""
    trace_id = trace_id_from(observation.headers)
    if trace_id is None:
        return None
    try:
        trace = await traces.fetch(trace_id)
    except TraceNotFoundError:
        return None
    return any(is_relevant(sections.get(passage), section) for passage in returned_ids(trace, SEARCH_TOOL))


def causes(follow_ups: FollowUpSet, record: FollowUpRunRecord) -> dict[str, list[FollowUpCause | None]]:
    """Return for every measured conversation its cause in each repetition, None where it was right.

    A conversation with a repetition the stack failed in has no entry: counted right it would hide an unknown, counted
    wrong it would blame the assistant.
    """
    asked = {case.id: case for case in follow_ups.conversations}
    left_out = {held.conversation_id for held in record.conversations if held.left_out}
    found: defaultdict[str, list[FollowUpCause | None]] = defaultdict(list)
    for held in record.conversations:
        if held.conversation_id not in left_out:
            case = asked[held.conversation_id]
            found[held.conversation_id].append(cause(held.last, case.value, case.other_value))
    return dict(found)


def summary(follow_ups: FollowUpSet, record: FollowUpRunRecord) -> str:
    """Return the report of a run: for the control the conversations that need no history, otherwise the share of right
    conversations against the target, by kind, and every wrong reply with its cause."""
    judged = causes(follow_ups, record)
    cost = "unknown" if record.cost_usd is None else f"${record.cost_usd:.4f}"
    planned = len(follow_ups.conversations)
    lines = [
        f"run {record.run_id[:8]}  {follow_ups.version}  {'last message alone' if record.alone else 'with history'}"
        f"  models {' '.join(record.models_returned) or 'none called'}  cost {cost}",
        f"{len(judged)} of {planned} conversations measured, {record.repetitions} repetition(s) each",
    ]
    lines += [f"  left out: {held.name}: {held.left_out}" for held in record.conversations if held.left_out]

    right = [name for name, found in judged.items() if not any(found)]
    if record.alone:
        ever = [name for name, found in judged.items() if None in found]
        lines.append(f"\nright without history in some repetition: {_share(len(ever), len(judged))}")
        lines.append(f"  to be replaced: {' '.join(ever) or 'none'}")
    else:
        lines.append(f"\nright in every repetition: {_share(len(right), len(judged))}")
        lines.append(f"  target {follow_ups.target_right}: {_target(follow_ups, len(right), len(judged))}")
        lines.append("\nby kind")
        kinds = {case.id: case.kind for case in follow_ups.conversations}
        for kind in get_args(FollowUpKind.__value__):
            group = [name for name in judged if kinds[name] == kind]
            lines.append(f"  {kind:<12}{_share(sum(name in right for name in group), len(group))}")
        whole = sum(f"{pair.id}a" in right and f"{pair.id}b" in right for pair in follow_ups.pairs)
        lines.append(f"both conversations of a pair right: {whole} of {len(follow_ups.pairs)}")

    counts = Counter(found for repetitions in judged.values() for found in repetitions if found is not None)
    told = ", ".join(f"{name} {n}" for name, n in sorted(counts.items())) or "none"
    lines.append(f"\nwrong replies: {sum(counts.values())} of {sum(map(len, judged.values()))}; by cause: {told}")
    asked = {case.id: case for case in follow_ups.conversations}
    for held in record.conversations:
        case = asked[held.conversation_id]
        found = cause(held.last, case.value, case.other_value)
        if held.conversation_id not in judged or found is None:
            continue
        lines.append(f"  {held.name} {found}, right is {case.value}")
        for message in held.messages:
            lines.append(f"      learner: {message.text}")
            lines.append(f"      {message.route or message.failure_label}: {' '.join((message.reply or '-').split())}")
    return "\n".join(lines)


def _target(follow_ups: FollowUpSet, right: int, measured: int) -> str:
    """Judge a run against the target, which is a count over all conversations of the set."""
    if measured < len(follow_ups.conversations):
        return "invalid, conversations left out"
    if right >= follow_ups.target_right:
        return "met"
    return "MISSED" if share_verdict(right, measured, _SHARE_MIN) == "below" else "not confirmed"


def _share(count: int, n: int) -> str:
    """Write a share with its counts and its 95 % interval, or "n/a" when nothing was measured."""
    if n == 0:
        return "n/a"
    interval = share_interval(count, n)
    return f"{count}/{n} = {count / n:.2f} ({interval.low:.2f}-{interval.high:.2f})"


def write_record(record: FollowUpRunRecord, folder: Path) -> Path:
    """Write the record as a new JSON file in ``folder`` and return its path; never replace an existing file."""
    folder.mkdir(parents=True, exist_ok=True)
    variant = "alone" if record.alone else "history"
    path = folder / f"{record.started_at:%Y%m%dT%H%M%SZ}-{variant}-{record.run_id[:8]}.json"
    with path.open("x", encoding="utf-8") as file:
        file.write(record.model_dump_json(indent=2))
    return path


async def _run(follow_ups: FollowUpSet, set_bytes: bytes, *, alone: bool, repetitions: int) -> FollowUpRunRecord:
    """Make the run against the stack."""
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True)
    with (
        ExamClient(settings, stack.admin_api_key.get_secret_value()) as client,
        CorpusReader(settings, stack) as corpus,
    ):
        async with SutTransport(settings) as sut, TraceReader(trace_store(settings, stack), TRACE_WAIT_S) as traces:
            return await run(
                follow_ups,
                set_bytes,
                sut,
                client,
                corpus,
                traces,
                lambda: read_ledger(settings.proxy_ledger_file),
                alone=alone,
                repetitions=repetitions,
                harness_commit=commit,
                harness_dirty=bool(status.stdout.strip()),
            )


def main(argv: Sequence[str]) -> int:
    """Run the command and return its exit code."""
    parser = argparse.ArgumentParser(prog="python -m evalharness.evaluation.follow_up_run")
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("run", help="hold the conversations and write a record")
    make.add_argument("--alone", action="store_true", help="the control: send only the last messages")
    make.add_argument("--reps", type=int, default=1, help="how many times to hold every conversation (default 1)")
    show = commands.add_parser("report", help="print the results of a record")
    for command in (make, show):
        command.add_argument("set_file", type=Path, help="the follow-up set file")
    show.add_argument("record", type=Path, help="the JSON file of a run")
    args = parser.parse_args(argv)
    # One log line per request would bury the summary; failed requests still show as warnings.
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    # The console of Windows may use an encoding that lacks characters of a reply.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    set_bytes = args.set_file.read_bytes()
    follow_ups = load_follow_up_set(args.set_file)
    if args.command == "report":
        record = FollowUpRunRecord.model_validate_json(args.record.read_bytes())
        if record.set_sha256 != hashlib.sha256(set_bytes).hexdigest():
            print("refused: the record was made from another version of the set", file=sys.stderr)
            return 2
        print(summary(follow_ups, record))
        return 0
    if args.reps < 1:
        parser.error("--reps must be at least 1")
    try:
        record = asyncio.run(_run(follow_ups, set_bytes, alone=args.alone, repetitions=args.reps))
    except RunRefused as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    path = write_record(record, RUNS_DIR)
    print(summary(follow_ups, record))
    print(f"\nrecord: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
