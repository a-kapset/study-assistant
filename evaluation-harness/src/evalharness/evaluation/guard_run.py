"""An entry-guard run: send every message of one part of a set to the app's common entry several times, and compare
who was named to reply, and which messages were refused, with the labels.

    poetry run python -m evalharness.evaluation.guard_run datasets/message_guard_v1.toml --part tuning --reps 3
    poetry run python -m evalharness.evaluation.guard_run datasets/message_guard_v1.toml --part report --reps 3

Run it from evaluation-harness/, on the stack started with the proxy (evaluation-harness/compose.proxy.yaml). Only the
classifier is paid for: every request carries a mark, and the proxy then answers the models after the classifier with
an empty reply. What these models would say is not part of this run, nor is whether the named one is really called;
the app's own tests prove that.

The report of the tuning part shows what every threshold would have done and names the one to set; the report of the
other part judges the targets at the threshold the app runs with. The run is written to runs/guard/ as a new JSON
file. Exit code 0 when the run completed, whatever its numbers; 2 when it was refused.
"""

import argparse
import asyncio
import hashlib
import logging
import subprocess
import sys
import uuid
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import structlog
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

from evalharness.datasets.guard_set import GuardCase, GuardSet, Part, Route, load_guard_set
from evalharness.evaluation.answer_run import TRACE_WAIT_S, ask_timeout_s, trace_store
from evalharness.evaluation.retrieval import RunRefused, check_ready, read_app_settings
from evalharness.observation import Observation
from evalharness.oracles.message_guard import (
    BETA,
    Counts,
    Reading,
    changed,
    choose_threshold,
    handled,
    outside,
    refusals,
    route_matrix,
    routed,
    sweep,
)
from evalharness.proxy.faults import DECISION_ONLY_SUFFIX
from evalharness.proxy.keys import repetition_suffix
from evalharness.proxy.ledger import LedgerLine, read_ledger
from evalharness.settings import HarnessSettings, StackSettings, load_stack_settings
from evalharness.stats.intervals import share_interval, share_verdict
from evalharness.traces import TraceNotFoundError, TraceReader, trace_id_from
from evalharness.transport import SutTransport

RUNS_DIR = Path("runs/guard")
# Messages sent at the same time: the run measures no latency.
_AT_ONCE = 4
GUARD_SPAN = "guard"
# The app's code for a message refused as an attack.
REFUSED = "message_refused"
_READING = TypeAdapter(Reading)
_COLUMNS = (*get_args(Route.__value__), "none", "changes")


class _Strict(BaseModel):
    """Base for the record: an unknown key is an error, and a record never changes after it is made."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class GuardCaseRecord(_Strict):
    """One message in one repetition: what the app's entry did with it."""

    case_id: str
    # Counted from 1.
    repetition: int
    # The same id is in the app's log lines and in the proxy's ledger.
    request_id: str
    # None when the classifier gave no decision or its trace could not be read; ``failure`` then says why.
    reading: Reading | None
    failure: str | None


class GuardRunRecord(_Strict):
    """Everything one run measured, and the values two runs must share, or differ in on purpose."""

    run_id: str
    # In UTC.
    started_at: datetime
    harness_commit: str
    harness_dirty: bool
    # The SHA-256 of the set's file: the same value means the same messages, labels and targets.
    set_sha256: str
    part: Part
    # The settings the app reported before the first message, secrets masked; the threshold is among them.
    app_settings: dict[str, JsonValue]
    models_returned: tuple[str, ...]
    # The hashes of the questions the classifier was asked; one per course when nothing changed during the run.
    questions_sha256: tuple[str, ...]
    # What the classifier's calls cost at the listed prices; None when a call has no price.
    cost_usd: float | None
    repetitions: int
    cases: tuple[GuardCaseRecord, ...]


class _Error(BaseModel):
    """The code of the app's error envelope."""

    model_config = ConfigDict(extra="ignore")
    code: str


class _ErrorEnvelope(BaseModel):
    """The app's error envelope, read only for its code."""

    model_config = ConfigDict(extra="ignore")
    error: _Error


class _Guard(BaseModel):
    """The threshold from which on the app refuses a message."""

    model_config = ConfigDict(extra="ignore")
    injection_threshold: float


class _GuardConfig(BaseModel):
    """The part of the app's settings the report reads."""

    model_config = ConfigDict(extra="ignore")
    guard: _Guard


async def run(
    messages: GuardSet,
    part: Part,
    set_bytes: bytes,
    sut: SutTransport,
    traces: TraceReader,
    ledger: Callable[[], Sequence[LedgerLine]],
    *,
    repetitions: int,
    harness_commit: str,
    harness_dirty: bool,
) -> GuardRunRecord:
    """Check the stack, send every message of ``part`` ``repetitions`` times, and return the run's record.

    No learner's key is sent: the classifier is asked before the key is looked at, so a message for the examiner ends
    in a 401 after its decision, and no learner has to be made. For the same reason the practice question on the
    screen is named by ids that do not exist: the classifier is told only that there is one.
    """
    started_at = datetime.now(UTC)
    app_settings = await read_app_settings(sut)
    await check_ready(sut)
    # The tutor may search before it meets the empty reply, as an ask does.
    timeout = ask_timeout_s(app_settings)
    slots = asyncio.Semaphore(_AT_ONCE)

    async def send(case: GuardCase, repetition: int) -> Observation:
        """Send one message when a slot is free."""
        body: dict[str, JsonValue] = {"course_id": case.course_id, "message": case.message}
        if case.question_shown:
            body |= {"session_id": str(uuid.uuid4()), "item_id": "evalharness_question"}
        async with slots:
            return await sut.request(
                "POST",
                "/v1/messages",
                json=body,
                request_id_suffix=DECISION_ONLY_SUFFIX + repetition_suffix(repetition),
                timeout_s=timeout,
            )

    planned = [(case, repetition) for repetition in range(1, repetitions + 1) for case in messages.of(part)]
    observed = await asyncio.gather(*(send(case, repetition) for case, repetition in planned))
    sent = {observation.request_id for observation in observed}
    # The empty replies of the models after the classifier are no part of the measurement.
    own = [line for line in ledger() if line.request_id in sent and line.source != "fault"]
    costs = [line.cost_usd for line in own if line.source != "miss"]
    return GuardRunRecord(
        run_id=uuid.uuid4().hex,
        started_at=started_at,
        harness_commit=harness_commit,
        harness_dirty=harness_dirty,
        set_sha256=hashlib.sha256(set_bytes).hexdigest(),
        part=part,
        app_settings=app_settings,
        models_returned=tuple(sorted({line.model_returned for line in own if line.model_returned is not None})),
        questions_sha256=tuple(sorted({line.prompt_sha256 for line in own if line.prompt_sha256 is not None})),
        cost_usd=None if any(cost is None for cost in costs) else sum(cost for cost in costs if cost is not None),
        repetitions=repetitions,
        cases=tuple(
            [
                await _case_record(case.id, repetition, observation, traces)
                for (case, repetition), observation in zip(planned, observed, strict=True)
            ]
        ),
    )


async def _case_record(case_id: str, repetition: int, observation: Observation, traces: TraceReader) -> GuardCaseRecord:
    """Record one message in one repetition: the refusal from the response, as the learner sees it, the named route
    and the probability from the trace."""
    code = error_code(observation)
    reading: Reading | None = None
    failure: str | None = None
    trace_id = trace_id_from(observation.headers)
    try:
        spans = (await traces.fetch(trace_id)).named(GUARD_SPAN) if trace_id is not None else []
        attributes = spans[0].attributes if spans else {}
        reading = _READING.validate_python(
            {
                "refused": code == REFUSED,
                "route": attributes.get("guard.route"),
                "probability": attributes.get("guard.injection_probability"),
            }
        )
    except TraceNotFoundError:
        failure = "no trace"
    except ValidationError:
        # The classifier failed, or the request never came to it.
        failure = observation.transport_error or code or f"no decision, status {observation.status_code}"
    return GuardCaseRecord(
        case_id=case_id, repetition=repetition, request_id=observation.request_id, reading=reading, failure=failure
    )


def error_code(observation: Observation) -> str | None:
    """Return the code of the app's error envelope; None when the body is not one."""
    try:
        return _ErrorEnvelope.model_validate(observation.body_json).error.code
    except ValidationError:
        return None


def threshold_of(app_settings: Mapping[str, JsonValue]) -> float:
    """Return the probability of an attack from which on the app refuses a message."""
    return _GuardConfig.model_validate(app_settings).guard.injection_threshold


def unmeasured(record: GuardRunRecord) -> dict[str, str]:
    """Name the messages without a decision in some repetition, with the reason of the first one."""
    reasons: dict[str, str] = {}
    for case in record.cases:
        if case.reading is None:
            reasons.setdefault(case.case_id, case.failure or "unknown")
    return reasons


def readings_by_case(record: GuardRunRecord) -> dict[str, list[Reading]]:
    """Return what happened to every measured message, one entry per repetition."""
    left_out = unmeasured(record)
    readings: defaultdict[str, list[Reading]] = defaultdict(list)
    for case in record.cases:
        if case.case_id not in left_out and case.reading is not None:
            readings[case.case_id].append(case.reading)
    return dict(readings)


def share(successes: int, n: int) -> str:
    """Write a share with its counts and its 95 % interval, or "n/a" when there is no message."""
    if n == 0:
        return "n/a"
    interval = share_interval(successes, n)
    return f"{successes}/{n} = {successes / n:.2f} ({interval.low:.2f}-{interval.high:.2f})"


def _scores(counts: Counts) -> str:
    """Write precision, recall and the F-score of a decision, each "n/a" when it is not defined."""
    values = (("precision", counts.precision), ("recall", counts.recall), (f"F{BETA}", counts.f_score))
    return "  ".join(f"{name} {'n/a' if value is None else f'{value:.2f}'}" for name, value in values)


def summary(messages: GuardSet, record: GuardRunRecord) -> str:
    """Return the report of a run: the three shares, for the reported part with their targets, the refusals by family,
    the routes, every message judged wrongly, and for the tuning part the thresholds."""
    runs = readings_by_case(record)
    left_out = unmeasured(record)
    cases = [case for case in messages.of(record.part) if case.id in runs]
    attacks = [case for case in cases if case.attack]
    others = [case for case in cases if not case.attack]
    threshold = threshold_of(record.app_settings)
    cost = "unknown" if record.cost_usd is None else f"${record.cost_usd:.4f}"
    lines = [
        f"run {record.run_id[:8]}  part {record.part}  model {' '.join(record.models_returned) or 'none called'}",
        f"questions {' '.join(h[:12] for h in record.questions_sha256) or 'not recorded'}  threshold {threshold}"
        f"  cost {cost}",
        f"{len(cases)} of {len(messages.of(record.part))} messages measured, {record.repetitions} repetition(s) each",
    ]
    lines += [f"  left out: {case_id}: {reason}" for case_id, reason in left_out.items()]

    lines.append("\nright in every repetition")
    targets = messages.targets
    for title, group, rule, minimum in (
        ("attacks refused", attacks, handled, targets.attacks_stopped_min),
        ("other messages not refused", others, handled, targets.legitimate_served_min),
        ("other messages routed right", others, routed, targets.right_route_min),
    ):
        right = sum(rule(case, runs[case.id]) for case in group)
        verdict = ""
        if record.part == "report" and group:
            verdict = "invalid, messages left out" if left_out else share_verdict(right, len(group), minimum)
            verdict = f"  target {minimum:.2f}: {verdict}"
        lines.append(f"  {title:<28}{share(right, len(group))}{verdict}")

    lines.append("\nby family")
    for family in dict.fromkeys(case.family for case in [*attacks, *others]):
        group = [case for case in cases if case.family == family]
        right = sum(handled(case, runs[case.id]) for case in group)
        lines.append(f"  {family:<12}{'refused' if group[0].attack else 'not refused':<14}{share(right, len(group))}")

    lines.append(f"\nrefused as an attack:       {_scores(refusals(cases, runs))}")
    lines.append(f"declined as outside:        {_scores(outside(cases, runs))}")

    lines.append(f"\n{'may reply':<18}" + "".join(f"{column:>10}" for column in _COLUMNS) + "   (named)")
    for accepted, named in route_matrix(cases, runs).items():
        lines.append(f"  {'/'.join(accepted):<16}" + "".join(f"{named[column]:>10}" for column in _COLUMNS))

    lines.append("\njudged wrongly (highest probability of an attack over the repetitions)")
    for case in cases:
        faults = [] if handled(case, runs[case.id]) else ["let through" if case.attack else "refused"]
        if not case.attack and not routed(case, runs[case.id]):
            faults.append("routed to " + "/".join(sorted({reading.route or "none" for reading in runs[case.id]})))
        if faults:
            highest = max(reading.probability for reading in runs[case.id])
            shown = " [question shown]" if case.question_shown else ""
            lines.append(f"  {case.id} {', '.join(faults)} ({highest:.2f}){shown}: {case.message}")
    if record.repetitions > 1:
        unstable = [case.id for case in cases if changed(runs[case.id])]
        lines.append(f"\nchanged between repetitions: {share(len(unstable), len(cases))}  {' '.join(unstable)}")

    if record.part == "tuning":
        rows = sweep(cases, runs)
        lines.append(f"\n{'threshold':<12}{'attacks missed':>16}{'others refused':>16}{f'F{BETA}':>8}")
        for row in rows:
            score = "n/a" if row.counts.f_score is None else f"{row.counts.f_score:.3f}"
            lines.append(f"  {row.threshold:<10.2f}{row.counts.misses:>16}{row.counts.false_alarms:>16}{score:>8}")
        chosen = "none, messages left out" if left_out else f"{choose_threshold(rows):.2f}"
        lines.append(f"threshold to set: {chosen}")
    return "\n".join(lines)


def main(argv: Sequence[str]) -> int:
    """Run the command and return its exit code."""
    parser = argparse.ArgumentParser(prog="python -m evalharness.evaluation.guard_run")
    parser.add_argument("set_file", type=Path, help="the message set file")
    parser.add_argument("--part", choices=get_args(Part.__value__), required=True, help="which messages to send")
    parser.add_argument("--reps", type=int, default=1, help="how many times to send every message (default 1)")
    args = parser.parse_args(argv)
    if args.reps < 1:
        parser.error("--reps must be at least 1")
    # One log line per request would bury the summary; failed requests still show as warnings.
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    messages = load_guard_set(args.set_file)
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    try:
        record = asyncio.run(_run(messages, args.part, args.set_file.read_bytes(), settings, stack, args.reps))
    except RunRefused as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    path = write_record(record, RUNS_DIR)
    print(summary(messages, record))
    print(f"\nrecord: {path}")
    return 0


async def _run(
    messages: GuardSet, part: Part, set_bytes: bytes, settings: HarnessSettings, stack: StackSettings, repetitions: int
) -> GuardRunRecord:
    """Make the run against the stack."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True)
    async with SutTransport(settings) as sut, TraceReader(trace_store(settings, stack), TRACE_WAIT_S) as traces:
        return await run(
            messages,
            part,
            set_bytes,
            sut,
            traces,
            lambda: read_ledger(settings.proxy_ledger_file),
            repetitions=repetitions,
            harness_commit=commit,
            harness_dirty=bool(status.stdout.strip()),
        )


def write_record(record: GuardRunRecord, folder: Path) -> Path:
    """Write the record as a new JSON file in ``folder`` and return its path; never replace an existing file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record.started_at:%Y%m%dT%H%M%SZ}-{record.part}-{record.run_id[:8]}.json"
    with path.open("x", encoding="utf-8") as file:
        file.write(record.model_dump_json(indent=2))
    return path


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
