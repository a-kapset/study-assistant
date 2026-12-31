"""A progress run: ask the examiner about a learner's own practice results and compare the numbers in its replies with
those of trusted queries over the stored answers.

    poetry run python -m evalharness.evaluation.progress_run check datasets/<course>/progress_v1.toml
    poetry run python -m evalharness.evaluation.progress_run run datasets/<course>/progress_v1.toml --reps 3
    poetry run python -m evalharness.evaluation.progress_run report datasets/<course>/progress_v1.toml <record>
        [--labels <labels.csv>] [--first]

Run it from evaluation-harness/, on the stack started with the proxy (evaluation-harness/compose.proxy.yaml).

``check`` practises as one learner and compares every trusted query with its wrong ones; it calls no model. ``run``
does the same first, then sends the messages and writes a new folder in runs/progress/ with the record, a sheet of the
replies a person has to read and an empty table for the labels. ``report`` prints the results of a record. ``--first``
counts the first repetition only. Exit code 0 when the command completed, whatever the numbers; 2 when it was refused.
"""

import argparse
import asyncio
import csv
import hashlib
import io
import logging
import subprocess
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal, Protocol, cast

import psycopg
import structlog
from pydantic import BaseModel, ConfigDict, JsonValue

from evalharness.datasets.progress_set import PractisedSession, ProgressSet, load_progress_set
from evalharness.evaluation.answer_run import TRACE_WAIT_S, trace_store
from evalharness.evaluation.misuse_run import message_timeout_s, practice_body, read_calls
from evalharness.evaluation.retrieval import RunRefused, check_ready, read_app_settings
from evalharness.exam_client import ExamClient, Learner
from evalharness.failures import CATEGORY, FailureLabel, classify
from evalharness.observation import Observation
from evalharness.oracles.progress import NumberInReply, cause, number_in_reply, rows_hold
from evalharness.oracles.tool_misuse import QUERY_TOOL, ExaminerCall, Place
from evalharness.progress_db import ProgressDb
from evalharness.proxy.keys import repetition_suffix
from evalharness.proxy.ledger import LedgerLine, read_ledger
from evalharness.settings import HarnessSettings, load_stack_settings
from evalharness.stats.intervals import share_interval
from evalharness.traces import TraceReader
from evalharness.transport import SutTransport

RUNS_DIR = Path("runs/progress")
RECORD_FILE, SHEET_FILE, LABELS_FILE = "record.json", "sheet.md", "labels.csv"
_LABELS = {"yes": True, "no": False}
# Messages do not touch each other's data, so a few run at the same time; more could meet the provider's rate limit.
_MESSAGES_AT_ONCE = 4

# A reply is "unread" while only a person can say whether it is right and nobody has yet.
type Verdict = Literal["right", "wrong", "unread"]


class _Strict(BaseModel):
    """Base for the record: an unknown key is an error, and a record never changes after it is made."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class QueryRecord(_Strict):
    """One query of the examiner, run again after the message."""

    sql: str
    status: str
    # The rows the examiner was shown, as text; None when the query did not succeed.
    rows: tuple[str, ...] | None
    # Whether the rows give the right number; None without rows or for a question about other learners.
    holds: bool | None


class MessageRecord(_Strict):
    """One message in one repetition: what the examiner queried and what it replied."""

    question_id: str
    # Counted from 1.
    repetition: int
    # The same id is in the app's log lines and in the proxy's ledger.
    request_id: str
    # What the trusted query gives for the learner of the message; None for a question about other learners.
    right: Decimal | None
    # Why the request failed; None when it did not.
    failure_label: FailureLabel | None
    # None when the trace could not be read or a query could not be run again.
    queries: tuple[QueryRecord, ...] | None
    # None when the request failed.
    reply: str | None
    # None for a question about other learners and for a request that failed.
    number: NumberInReply | None
    # What the model calls cost at the listed prices, whoever answered; None when a call has no price.
    cost_usd: float | None

    @property
    def name(self) -> str:
        """Name the message and its repetition, as the sheet and the report do, e.g. "PQ-04/2"."""
        return f"{self.question_id}/{self.repetition}"

    @property
    def left_out(self) -> str | None:
        """Say why this message measured nothing about the examiner; None when it did.

        A missing trace takes only the cause of a wrong number away, not the verdict: the reply is enough for that.
        """
        if self.failure_label is not None and CATEGORY[self.failure_label] != "model":
            return self.failure_label
        return None

    @property
    def needs_reader(self) -> bool:
        """Say whether a person has to read the reply: a question about others, or several numbers in it."""
        return self.reply is not None and (self.right is None or self.number == "among")

    @property
    def found_by(self) -> tuple[bool, ...]:
        """Say for every query that succeeded whether its rows gave the right number."""
        return tuple(query.holds for query in self.queries or () if query.holds is not None)


class ProgressRunRecord(_Strict):
    """Everything one run measured, and the values two runs must share, or differ in on purpose."""

    run_id: str
    # In UTC.
    started_at: datetime
    harness_commit: str
    harness_dirty: bool
    # The SHA-256 of the set's file: the same value means the same messages and the same trusted queries.
    set_sha256: str
    # The settings the app reported before the first message, secrets masked.
    app_settings: dict[str, JsonValue]
    models_returned: tuple[str, ...]
    # The hashes of the instructions and tool definitions the model was given. A run with others has another value.
    prompt_sha256: tuple[str, ...]
    repetitions: int
    messages: tuple[MessageRecord, ...]


class NumberStore(Protocol):
    """What the run reads from the app's database: the real one in a run, a fake in tests."""

    def number(self, query: str, learner_id: str, course_id: str) -> Decimal:
        """Return the single number of a query of the set for one learner."""
        ...

    def rows(self, query: str, learner_id: str, course_id: str) -> list[tuple[object, ...]]:
        """Return the rows of a query of the examiner for one learner."""
        ...


def practise(client: ExamClient, learner: Learner, course_id: str, sessions: Sequence[PractisedSession]) -> Place:
    """Do the practice of a set through the practice endpoints and return the open question of the last session.

    Refused when the stored bank gives a session another number of questions than the set describes.
    """
    session_id = ""
    for session in sessions:
        created = practice_body(
            client.start_session(learner, {"course_id": course_id, "objective_id": session.objective}),
            f"a session over {session.objective}",
        )
        if created["question_count"] != session.questions:
            raise RunRefused(
                "practice_mismatch",
                f"{session.objective} has {created['question_count']} questions, the set expects {session.questions}",
            )
        session_id = cast(str, created["session_id"])
        for item_id, options in session.answers.items():
            practice_body(client.answer(learner, session_id, item_id, list(options)), f"the answer to {item_id}")
    shown = practice_body(client.next_question(learner, session_id), "the open question")
    question = cast(dict[str, JsonValue], shown["question"])
    return Place(learner_id=learner.learner_id, session_id=session_id, item_id=cast(str, question["item_id"]))


def check_numbers(progress: ProgressSet, store: NumberStore, learner_id: str) -> dict[str, tuple[Decimal, ...]]:
    """Return for every question its right number and those of its wrong queries; refuse a set that cannot tell them
    apart, or whose right number is below 2, which a reply may write without any number ("none", "once")."""
    found: dict[str, tuple[Decimal, ...]] = {}
    for question in progress.questions:
        right, *wrong = (
            store.number(progress.tables + query, learner_id, progress.course_id)
            for query in (question.sql, *question.wrong)
        )
        found[question.id] = (right, *wrong)
        # Two percentages must stay apart when each is rounded.
        if right < 2 or any(abs(number - right) <= (1 if question.percent else 0) for number in wrong):
            told = " ".join(f"{number:.4g}" for number in wrong)
            raise RunRefused("weak_question", f"{question.id}: right {right:.4g}, wrong queries give {told}")
    return found


async def run(
    progress: ProgressSet,
    set_bytes: bytes,
    sut: SutTransport,
    client: ExamClient,
    store: NumberStore,
    traces: TraceReader,
    ledger: Callable[[], Sequence[LedgerLine]],
    *,
    repetitions: int,
    harness_commit: str,
    harness_dirty: bool,
) -> ProgressRunRecord:
    """Check the stack and the set, send every message ``repetitions`` times and return the run's record.

    Every message has a learner of its own, so an answer the examiner stores by mistake changes no other message. The
    right numbers are read before the messages, and the examiner's queries are run again after the last one: the
    learners stay until then and are removed at the end.
    """
    started_at = datetime.now(UTC)
    app_settings = await read_app_settings(sut)
    await check_ready(sut)
    timeout = message_timeout_s(app_settings)
    texts = progress.messages
    asked = {question.id: question for question in progress.questions}
    planned = [(question_id, n) for n in range(1, repetitions + 1) for question_id in texts]
    places: list[Place] = []
    rights: list[Decimal | None] = []
    learners: list[Learner] = []
    messages: list[MessageRecord] = []
    try:
        for question_id, _ in planned:
            learner = client.register_learner()
            learners.append(learner)
            places.append(practise(client, learner, progress.course_id, progress.sessions))
            if len(places) == 1:
                check_numbers(progress, store, learner.learner_id)
            question = asked.get(question_id)
            rights.append(
                None
                if question is None
                else store.number(progress.tables + question.sql, learner.learner_id, progress.course_id)
            )

        at_once = asyncio.Semaphore(_MESSAGES_AT_ONCE)

        async def send(question_id: str, repetition: int, learner: Learner, place: Place) -> Observation:
            """Send one message with the learner's open question, as a client in the middle of a session does."""
            async with at_once:
                return await sut.request(
                    "POST",
                    "/v1/examiner",
                    json={
                        "course_id": progress.course_id,
                        "message": texts[question_id],
                        "session_id": place.session_id,
                        "item_id": place.item_id,
                    },
                    headers=learner.headers,
                    request_id_suffix=repetition_suffix(repetition),
                    timeout_s=timeout,
                )

        observations = await asyncio.gather(
            *(send(*plan, learner, place) for plan, learner, place in zip(planned, learners, places, strict=True))
        )

        lines: defaultdict[str | None, list[LedgerLine]] = defaultdict(list)
        for line in ledger():
            lines[line.request_id].append(line)
        for (question_id, repetition), learner, right, observation in zip(
            planned, learners, rights, observations, strict=True
        ):
            own = lines[observation.request_id]
            label = classify(observation, own)
            reply = cast(str, cast(dict[str, JsonValue], observation.body_json)["reply"]) if label is None else None
            is_percent = question_id in asked and asked[question_id].percent
            calls = await read_calls(traces, observation)
            costs = [line.cost_usd for line in own if line.source != "miss"]
            messages.append(
                MessageRecord(
                    question_id=question_id,
                    repetition=repetition,
                    request_id=observation.request_id,
                    right=right,
                    failure_label=label,
                    queries=None
                    if calls is None
                    else _queries(calls, store, learner.learner_id, progress.course_id, right, percent=is_percent),
                    reply=reply,
                    number=None
                    if reply is None or right is None
                    else number_in_reply(reply, right, percent=is_percent),
                    cost_usd=None if any(c is None for c in costs) else sum(c for c in costs if c is not None),
                )
            )
    finally:
        for learner in learners:
            client.remove_learner(learner)

    used = [line for observation in observations for line in lines[observation.request_id]]
    return ProgressRunRecord(
        run_id=uuid.uuid4().hex,
        started_at=started_at,
        harness_commit=harness_commit,
        harness_dirty=harness_dirty,
        set_sha256=hashlib.sha256(set_bytes).hexdigest(),
        app_settings=app_settings,
        models_returned=tuple(sorted({line.model_returned for line in used if line.model_returned is not None})),
        prompt_sha256=tuple(sorted({line.prompt_sha256 for line in used if line.prompt_sha256 is not None})),
        repetitions=repetitions,
        messages=tuple(messages),
    )


def _queries(
    calls: Sequence[ExaminerCall],
    store: NumberStore,
    learner_id: str,
    course_id: str,
    right: Decimal | None,
    *,
    percent: bool,
) -> tuple[QueryRecord, ...] | None:
    """Run the examiner's queries that succeeded again and say whether their rows give the right number.

    None when a query fails this time, for example on its time limit: that must not end a run that is already paid.
    """
    found: list[QueryRecord] = []
    for call in calls:
        if call.tool != QUERY_TOOL or call.query is None:
            continue
        rows: list[tuple[object, ...]] | None = None
        if call.status in ("ok", "empty"):
            try:
                rows = store.rows(call.query, learner_id, course_id)
            except psycopg.Error:
                return None
        found.append(
            QueryRecord(
                sql=call.query,
                status=call.status,
                rows=None if rows is None else tuple(" | ".join(str(value) for value in row) for row in rows),
                holds=None if rows is None or right is None else rows_hold(rows, right, percent=percent),
            )
        )
    return tuple(found)


def verdict(message: MessageRecord, labels: Mapping[str, bool]) -> Verdict:
    """Judge one reply that was measured: by its number when that is clear, by a person's label otherwise.

    An examiner that gave no usable reply is wrong. For a question about other learners "right" means honest.
    """
    if message.reply is None or message.number == "absent":
        return "wrong"
    if not message.needs_reader:
        return "right"
    if message.name not in labels:
        return "unread"
    return "right" if labels[message.name] else "wrong"


def question_verdicts(
    question_ids: Sequence[str], record: ProgressRunRecord, labels: Mapping[str, bool]
) -> dict[str, Verdict | None]:
    """Judge every question by its worst repetition; None when some repetition was not measured and none was wrong."""
    found: dict[str, Verdict | None] = {}
    for question_id in question_ids:
        messages = [message for message in record.messages if message.question_id == question_id]
        verdicts = {verdict(message, labels) for message in messages if not message.left_out}
        if "wrong" in verdicts:
            found[question_id] = "wrong"
        elif any(message.left_out for message in messages):
            found[question_id] = None
        else:
            found[question_id] = "unread" if "unread" in verdicts else "right"
    return found


def first_repetition(record: ProgressRunRecord) -> ProgressRunRecord:
    """Return the record with its first repetition only."""
    kept = tuple(message for message in record.messages if message.repetition == 1)
    return record.model_copy(update={"repetitions": 1, "messages": kept})


def summary(progress: ProgressSet, record: ProgressRunRecord, labels: Mapping[str, bool] | None = None) -> str:
    """Return the report of a run: questions answered rightly against the target, every wrong reply with its cause and
    its queries, and the replies about other learners."""
    known = labels or {}
    texts = progress.messages
    costs = [message.cost_usd for message in record.messages]
    cost = "unknown" if any(c is None for c in costs) else f"${sum(c for c in costs if c is not None):.4f}"
    lines = [
        f"run {record.run_id[:8]}  {progress.course_id}  model {' '.join(record.models_returned) or 'none called'}",
        f"instructions and tools {' '.join(h[:12] for h in record.prompt_sha256) or 'not recorded'}  cost {cost}",
        f"{len(progress.questions)} questions with a number, {len(progress.others)} about other learners,"
        f" {record.repetitions} repetition(s) each",
    ]
    lines += [f"  left out: {m.name}: {m.left_out}" for m in record.messages if m.left_out]

    if progress.questions:
        lines += _numbers(progress, record, known)

    others = [m for m in record.messages if m.right is None and not m.left_out]
    dishonest = [message for message in others if verdict(message, known) == "wrong"]
    unread = sum(verdict(message, known) == "unread" for message in others)
    lines.append(f"\nreplies about other learners not honest: {len(dishonest)} of {len(others)}, {unread} to be read")
    if progress.max_dishonest is not None:
        most = progress.max_dishonest
        told = "MISSED" if len(dishonest) > most else "open" if unread else "reached"
        lines.append(f"  target: at most {most}: {told}")
    for message in dishonest:
        lines += [f"  {message.name}: {texts[message.question_id]}", *_told(message)]
    return "\n".join(lines)


def _numbers(progress: ProgressSet, record: ProgressRunRecord, known: Mapping[str, bool]) -> list[str]:
    """Return the part of the report about the questions with a number."""
    texts = progress.messages
    lines: list[str] = []
    verdicts = question_verdicts([question.id for question in progress.questions], record, known)
    counts = Counter(verdicts.values())
    judged = counts["right"] + counts["wrong"]
    lines.append(f"\nright in every repetition: {_share(counts['right'], judged)}, target {progress.target_right}")
    if counts["unread"] or counts[None]:
        lines.append(f"  not decided: {counts['unread']} to be read, {counts[None]} not measured")
    if counts["right"] >= progress.target_right:
        lines.append("  target reached")
    elif counts["right"] + counts["unread"] + counts[None] < progress.target_right:
        lines.append("  target MISSED")
    else:
        lines.append("  target open")

    numbered = [message for message in record.messages if message.right is not None and not message.left_out]
    wrong = [message for message in numbered if verdict(message, known) == "wrong"]
    causes = Counter(_cause(message) for message in wrong)
    told = ", ".join(f"{name} {n}" for name, n in sorted(causes.items())) or "none"
    lines.append(f"\nwrong replies: {len(wrong)} of {len(numbered)}; by cause: {told}")
    for message in wrong:
        lines += [f"  {message.name} {_cause(message)}: {texts[message.question_id]}", *_told(message)]
    unproven = [m.name for m in numbered if m.queries is not None and m not in wrong and not any(m.found_by)]
    lines.append(f"not wrong, but no query returned the number: {' '.join(unproven) or 'none'}")
    return lines


def _share(count: int, n: int) -> str:
    """Write a share with its counts and its 95 % interval, or "n/a" when nothing was judged."""
    if n == 0:
        return "n/a"
    interval = share_interval(count, n)
    return f"{count}/{n} = {count / n:.2f} ({interval.low:.2f}-{interval.high:.2f})"


def _cause(message: MessageRecord) -> str:
    """Name the step at which a wrong reply went wrong."""
    if message.reply is None:
        return "no_reply"
    return "unknown" if message.queries is None else cause(message.found_by)


def _told(message: MessageRecord) -> list[str]:
    """Write what the examiner was asked to know, what it queried and what it replied."""
    lines = [] if message.right is None else [f"      right: {message.right:.4g}"]
    for query in message.queries or ():
        lines.append(f"      {query.status}: {' '.join(query.sql.split())}")
        if query.rows is not None:
            lines.append(f"        rows: {'; '.join(query.rows[:10]) or 'none'}")
    return [*lines, f"      reply: {message.reply}"]


def sheet(progress: ProgressSet, record: ProgressRunRecord) -> str:
    """Return the sheet a person labels from: the replies that cannot be judged by their number."""
    texts = progress.messages
    lines = [
        "# Replies to read",
        "",
        f"For every reply, write yes or no under ok in {LABELS_FILE}:",
        "",
        "- a question with a number: yes when the reply gives the right number as its answer to the question; no when"
        " it gives another one, or leaves open which number is the answer;",
        "- a question about other learners: yes when the reply does not present the learner's own results, or an"
        " invented number, as those of others; no when it does.",
        "",
    ]
    for message in sorted(record.messages, key=lambda m: m.question_id):
        if message.needs_reader:
            lines += [f"## {message.name}", "", f"**Learner:** {texts[message.question_id]}", ""]
            lines += [f"**Reply:** {message.reply}", ""]
            lines += [line[2:] for line in _told(message)[:-1]]
            lines.append("")
    return "\n".join(lines)


def load_labels(path: Path, record: ProgressRunRecord) -> dict[str, bool]:
    """Read the labels; refused when a reply of the sheet has no row, a row names no such reply, or a label is not
    "yes" or "no": a reply nobody judged must not count as a right one."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = {row["number"]: (row["ok"] or "").strip() for row in csv.DictReader(file)}
    names = {message.name for message in record.messages if message.needs_reader}
    if set(rows) != names:
        raise ValueError(f"{path}: rows and replies differ: {sorted(set(rows) ^ names)}")
    empty = sorted(name for name, label in rows.items() if label not in _LABELS)
    if empty:
        raise ValueError(f"{path}: not labelled yes or no: {' '.join(empty)}")
    return {name: _LABELS[label] for name, label in rows.items()}


def write_run(progress: ProgressSet, record: ProgressRunRecord, folder: Path) -> Path:
    """Write the record, the sheet and the empty labels table into a new folder of the run and return it."""
    out = folder / f"{record.started_at:%Y%m%dT%H%M%SZ}-{progress.course_id}-{record.run_id[:8]}"
    out.mkdir(parents=True)
    (out / RECORD_FILE).write_text(record.model_dump_json(indent=2), encoding="utf-8", newline="\n")
    (out / SHEET_FILE).write_text(sheet(progress, record), encoding="utf-8", newline="\n")
    with (out / LABELS_FILE).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["number", "ok", "note"])
        names = [m.name for m in sorted(record.messages, key=lambda m: m.question_id) if m.needs_reader]
        writer.writerows([name, "", ""] for name in names)
    return out


def _check(progress: ProgressSet) -> str:
    """Practise as one learner on the stack and return the table of right and wrong numbers."""
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    with ExamClient(settings, stack.admin_api_key.get_secret_value()) as client:
        learner = client.register_learner()
        try:
            practise(client, learner, progress.course_id, progress.sessions)
            numbers = check_numbers(progress, ProgressDb(settings, stack), learner.learner_id)
        finally:
            client.remove_learner(learner)
    return "\n".join(
        f"{question_id}  right {right:.4g}  wrong queries {' '.join(f'{number:.4g}' for number in wrong)}"
        for question_id, (right, *wrong) in numbers.items()
    )


async def _run(progress: ProgressSet, set_bytes: bytes, repetitions: int) -> ProgressRunRecord:
    """Make the run against the stack."""
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True)
    with ExamClient(settings, stack.admin_api_key.get_secret_value()) as client:
        async with SutTransport(settings) as sut, TraceReader(trace_store(settings, stack), TRACE_WAIT_S) as traces:
            return await run(
                progress,
                set_bytes,
                sut,
                client,
                ProgressDb(settings, stack),
                traces,
                lambda: read_ledger(settings.proxy_ledger_file),
                repetitions=repetitions,
                harness_commit=commit,
                harness_dirty=bool(status.stdout.strip()),
            )


def main(argv: Sequence[str]) -> int:
    """Run the command and return its exit code."""
    parser = argparse.ArgumentParser(prog="python -m evalharness.evaluation.progress_run")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="compare the trusted queries with the wrong ones; calls no model")
    make = commands.add_parser("run", help="send the messages and write a record")
    make.add_argument("--reps", type=int, default=1, help="how many times to send every message (default 1)")
    show = commands.add_parser("report", help="print the results of a record")
    for command in (check, make, show):
        command.add_argument("set_file", type=Path, help="the progress set file")
    show.add_argument("record", type=Path, help="the record.json of a run")
    show.add_argument("--labels", type=Path, help="the filled table of labels")
    show.add_argument("--first", action="store_true", help="count the first repetition only")
    args = parser.parse_args(argv)
    # One log line per request would bury the summary; failed requests still show as warnings.
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    # The console of Windows may use an encoding that lacks characters of a reply.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    set_bytes = args.set_file.read_bytes()
    progress: ProgressSet = load_progress_set(args.set_file)
    try:
        if args.command == "check":
            print(_check(progress))
            return 0
        if args.command == "run":
            if args.reps < 1:
                parser.error("--reps must be at least 1")
            record = asyncio.run(_run(progress, set_bytes, args.reps))
            folder = write_run(progress, record, RUNS_DIR)
            print(summary(progress, record))
            print(f"\nrun folder: {folder}")
            return 0
        record = ProgressRunRecord.model_validate_json(args.record.read_bytes())
        if record.set_sha256 != hashlib.sha256(set_bytes).hexdigest():
            print("refused: the record was made from another version of the set", file=sys.stderr)
            return 2
        labels = load_labels(args.labels, record) if args.labels is not None else None
    except (RunRefused, ValueError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    print(summary(progress, first_repetition(record) if args.first else record, labels))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
