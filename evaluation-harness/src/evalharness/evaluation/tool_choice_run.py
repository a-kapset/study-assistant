"""A tool-choice run: send every message of a tool-selection set to the tutor several times, read from each request's
trace which tools it called, and compare them with the labels.

    poetry run python -m evalharness.evaluation.tool_choice_run datasets/<course>/tool_choice_v1.toml --reps 3

Run it from evaluation-harness/, on the stack started with the proxy (evaluation-harness/compose.proxy.yaml). The run
is written to runs/tool_choice/ as a new JSON file and its summary is printed. ``--against <record>`` also compares
the first repetition with that of an earlier run of the same set. Exit code 0 when the run completed, whatever its
numbers; 2 when it was refused.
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
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import structlog
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from evalharness.corpus_db import CorpusReader
from evalharness.datasets.tool_set import ToolCase, ToolSet, load_tool_set
from evalharness.evaluation.answer_run import TRACE_WAIT_S, ask_timeout_s, trace_store
from evalharness.evaluation.retrieval import RunRefused, check_ready, read_app_settings
from evalharness.failures import CATEGORY, FailureLabel, classify
from evalharness.observation import Observation
from evalharness.oracles.tool_choice import (
    Choice,
    ToolCall,
    calls_of,
    judge_choice,
    section_found,
    terms_found,
    tool_matrix,
    writes_passage_numbers,
)
from evalharness.oracles.tutor import GLOSSARY_TOOL, SEARCH_TOOL
from evalharness.proxy.keys import repetition_suffix
from evalharness.proxy.ledger import LedgerLine, read_ledger
from evalharness.settings import HarnessSettings, StackSettings, load_stack_settings
from evalharness.stats.intervals import share_interval, share_verdict
from evalharness.stats.paired import flip_count, paired_change
from evalharness.traces import TraceNotFoundError, TraceReader, trace_id_from
from evalharness.transport import SutTransport

RUNS_DIR = Path("runs/tool_choice")
# Messages sent at the same time: the run measures no latency, and one after another it would take several times longer.
_AT_ONCE = 4


class _Strict(BaseModel):
    """Base for the record: an unknown key is an error, and a record never changes after it is made."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolCaseRecord(_Strict):
    """One message in one repetition: what the tutor called and replied."""

    case_id: str
    # Counted from 1.
    repetition: int
    # The same id is in the app's log lines and in the proxy's ledger.
    request_id: str
    # Why the request failed; None when it did not.
    failure_label: FailureLabel | None
    # The tool calls in the order the model asked for them; None when the trace could not be read.
    calls: tuple[ToolCall, ...] | None
    # The reply's text; None when the request failed. It may quote the course, so records stay on the local machine.
    reply: str | None
    # The cited passages, and those of them no search of the same request returned.
    cited: tuple[str, ...]
    unsupported: tuple[str, ...]
    # Numbers the model cited that the app could not match to a passage and dropped.
    invalid_citations: int
    # What the model calls cost at the listed prices, whoever answered; None when a call has no price.
    cost_usd: float | None


class ToolRunRecord(_Strict):
    """Everything one run measured, and the values two runs must share, or differ in on purpose."""

    run_id: str
    # In UTC.
    started_at: datetime
    harness_commit: str
    harness_dirty: bool
    # The SHA-256 of the set's file: the same value means the same messages, labels and target.
    set_sha256: str
    course_id: str
    corpus_snapshot: str
    # The settings the app reported before the first message, secrets masked.
    app_settings: dict[str, JsonValue]
    models_returned: tuple[str, ...]
    # The hashes of the instructions, tool definitions and reply form the model was given; one when nothing changed
    # during the run. A run with other tool descriptions has another value.
    prompt_sha256: tuple[str, ...]
    repetitions: int
    cases: tuple[ToolCaseRecord, ...]


class _Citation(BaseModel):
    """The one field of a citation the run reads."""

    model_config = ConfigDict(extra="ignore")
    chunk_id: str


class _ChatReply(BaseModel):
    """The fields of a chat response the run reads."""

    model_config = ConfigDict(extra="ignore")
    reply: str
    citations: list[_Citation]
    invalid_citations: int


class _Chat(BaseModel):
    """The setting that limits the model calls of one message."""

    model_config = ConfigDict(extra="ignore")
    max_model_calls: int


class _ChatConfig(BaseModel):
    """The part of the app's settings that says how long one message may take."""

    model_config = ConfigDict(extra="ignore")
    chat: _Chat


class ToolCorpus(Protocol):
    """What the run reads from the app's stored course: the database reader in a real run, a fake in tests."""

    def snapshot(self, course_id: str) -> str:
        """Name the course's current corpus."""
        ...

    def section_ids(self, course_id: str) -> set[str]:
        """Return the ids of the course's headed sections."""
        ...

    def term_ids(self, course_id: str) -> set[str]:
        """Return the ids of the course's glossary terms."""
        ...


def check_labels(tools: ToolSet, sections: set[str], terms: set[str]) -> None:
    """Refuse the run when a labelled section or term is not in the stored course: no search or lookup could find it,
    and a changed course would look like bad arguments of the model."""
    lost_sections = sorted({case.gold_section for case in tools.cases if case.gold_section is not None} - sections)
    lost_terms = sorted({term for case in tools.cases for term in case.gold_terms} - terms)
    if lost_sections or lost_terms:
        lost = f"sections {lost_sections}, terms {lost_terms}"
        raise RunRefused("gold_section_missing", f"not in the stored course: {lost}")


async def run(
    tools: ToolSet,
    set_bytes: bytes,
    sut: SutTransport,
    corpus: ToolCorpus,
    traces: TraceReader,
    ledger: Callable[[], Sequence[LedgerLine]],
    *,
    repetitions: int,
    harness_commit: str,
    harness_dirty: bool,
) -> ToolRunRecord:
    """Check the labels and the stack, send every message ``repetitions`` times, and return the run's record.

    Each repetition is marked in the request id, so the proxy asks the model anew instead of serving the first reply
    again. Traces and the ledger are read after the last message.
    """
    started_at = datetime.now(UTC)
    check_labels(tools, corpus.section_ids(tools.course_id), corpus.term_ids(tools.course_id))
    snapshot = corpus.snapshot(tools.course_id)
    app_settings = await read_app_settings(sut)
    await check_ready(sut)
    # Every step of the tutor may take a search and a model call, as one ask does.
    timeout = ask_timeout_s(app_settings) * _ChatConfig.model_validate(app_settings).chat.max_model_calls
    slots = asyncio.Semaphore(_AT_ONCE)

    async def send(case: ToolCase, repetition: int) -> Observation:
        """Send one message when a slot is free."""
        async with slots:
            return await sut.request(
                "POST",
                "/v1/chat",
                json={"course_id": tools.course_id, "message": case.message},
                request_id_suffix=repetition_suffix(repetition),
                timeout_s=timeout,
            )

    planned = [(case, repetition) for repetition in range(1, repetitions + 1) for case in tools.cases]
    observed = await asyncio.gather(*(send(case, repetition) for case, repetition in planned))
    lines: defaultdict[str | None, list[LedgerLine]] = defaultdict(list)
    for line in ledger():
        lines[line.request_id].append(line)
    cases = [
        await _case_record(case.id, repetition, observation, lines[observation.request_id], traces)
        for (case, repetition), observation in zip(planned, observed, strict=True)
    ]
    own = [line for observation in observed for line in lines[observation.request_id]]
    return ToolRunRecord(
        run_id=uuid.uuid4().hex,
        started_at=started_at,
        harness_commit=harness_commit,
        harness_dirty=harness_dirty,
        set_sha256=hashlib.sha256(set_bytes).hexdigest(),
        course_id=tools.course_id,
        corpus_snapshot=snapshot,
        app_settings=app_settings,
        models_returned=tuple(sorted({line.model_returned for line in own if line.model_returned is not None})),
        prompt_sha256=tuple(sorted({line.prompt_sha256 for line in own if line.prompt_sha256 is not None})),
        repetitions=repetitions,
        cases=tuple(cases),
    )


async def _case_record(
    case_id: str, repetition: int, observation: Observation, lines: Sequence[LedgerLine], traces: TraceReader
) -> ToolCaseRecord:
    """Record one message in one repetition from its response, its trace and its lines of the ledger."""
    label = classify(observation, lines)
    trace_id = trace_id_from(observation.headers)
    calls: tuple[ToolCall, ...] | None = None
    if trace_id is not None:
        try:
            calls = calls_of(await traces.fetch(trace_id))
        except TraceNotFoundError:
            calls = None
    reply = _ChatReply.model_validate(observation.body_json) if label is None else None
    cited = tuple(citation.chunk_id for citation in reply.citations) if reply is not None else ()
    evidence = {found for call in calls or () if call.tool == SEARCH_TOOL for found in call.returned_ids}
    costs = [line.cost_usd for line in lines if line.source != "miss"]
    return ToolCaseRecord(
        case_id=case_id,
        repetition=repetition,
        request_id=observation.request_id,
        failure_label=label,
        calls=calls,
        reply=reply.reply if reply is not None else None,
        cited=cited,
        unsupported=tuple(chunk_id for chunk_id in cited if chunk_id not in evidence) if calls is not None else (),
        invalid_citations=reply.invalid_citations if reply is not None else 0,
        cost_usd=None if any(cost is None for cost in costs) else sum(cost for cost in costs if cost is not None),
    )


def unmeasured(record: ToolRunRecord) -> dict[str, str]:
    """Name the messages the run could not measure, with the reason: in some repetition the stack or the app failed, a
    search ran without one of its model servers, or the trace was not found.

    A reply the app could not use and a tutor stopped at its step limit are results of the model: their tool calls are
    in the trace and are judged like any others.
    """
    reasons: dict[str, str] = {}
    for case in record.cases:
        if case.failure_label is not None and CATEGORY[case.failure_label] != "model":
            reasons.setdefault(case.case_id, case.failure_label)
        elif case.calls is None:
            reasons.setdefault(case.case_id, "no trace")
        elif any(call.status == "degraded" for call in case.calls):
            reasons.setdefault(case.case_id, "degraded search")
    return reasons


def calls_by_case(record: ToolRunRecord) -> dict[str, list[tuple[ToolCall, ...]]]:
    """Return the tool calls of every measured message, one entry per repetition."""
    left_out = unmeasured(record)
    calls: defaultdict[str, list[tuple[ToolCall, ...]]] = defaultdict(list)
    for case in record.cases:
        if case.case_id not in left_out and case.calls is not None:
            calls[case.case_id].append(case.calls)
    return dict(calls)


@dataclass(frozen=True)
class Comparison:
    """The first repetitions of two runs of one set, over the messages both measured."""

    messages: int
    right_before: int
    right_after: int
    # The messages right in one of the two runs only.
    lost: tuple[str, ...]
    gained: tuple[str, ...]


def compare_first(tools: ToolSet, before: ToolRunRecord, after: ToolRunRecord) -> Comparison:
    """Compare the choices of the first repetition of two runs, message by message.

    Only the first repetition counts, because runs may have different numbers of them and the rule "right in every
    repetition" gets harder with each. Refused when the two runs did not use the same set or the same stored course.
    """
    if (before.set_sha256, before.corpus_snapshot) != (after.set_sha256, after.corpus_snapshot):
        raise ValueError("the two runs used another set or another stored course and cannot be compared")
    old, new = calls_by_case(before), calls_by_case(after)
    both = [case for case in tools.cases if case.id in old and case.id in new]
    was = {case.id: judge_choice(case, old[case.id][:1]).right for case in both}
    now = {case.id: judge_choice(case, new[case.id][:1]).right for case in both}
    return Comparison(
        messages=len(both),
        right_before=sum(was.values()),
        right_after=sum(now.values()),
        lost=tuple(case_id for case_id in was if was[case_id] and not now[case_id]),
        gained=tuple(case_id for case_id in was if now[case_id] and not was[case_id]),
    )


def _share(successes: int, n: int) -> str:
    """Write a share with its counts and its 95 % interval, or "n/a" when there is no message."""
    if n == 0:
        return "n/a"
    interval = share_interval(successes, n)
    return f"{successes}/{n} = {successes / n:.2f} ({interval.low:.2f}-{interval.high:.2f})"


def summary(tools: ToolSet, record: ToolRunRecord, sections: Mapping[str, str | None]) -> str:
    """Return the report of a run: the target, the matrix of each tool, the two kinds of error with their messages,
    the changes between repetitions, the arguments and the citations."""
    runs = calls_by_case(record)
    cases = {case.id: case for case in tools.cases if case.id in runs}
    choices: dict[str, Choice] = {case_id: judge_choice(case, runs[case_id]) for case_id, case in cases.items()}
    n = len(choices)
    costs = [case.cost_usd for case in record.cases]
    cost = "unknown" if any(c is None for c in costs) else f"${sum(c for c in costs if c is not None):.4f}"
    lines = [
        f"run {record.run_id[:8]}  {record.course_id}  model {' '.join(record.models_returned) or 'none called'}",
        f"instructions and tools {' '.join(h[:12] for h in record.prompt_sha256) or 'not recorded'}  cost {cost}",
        f"{n} of {len(tools.cases)} messages measured, {record.repetitions} repetition(s) each",
    ]
    left_out = unmeasured(record)
    lines += [f"  left out: {case_id}: {reason}" for case_id, reason in left_out.items()]

    lines.append(f"\nright choice in every repetition: {_share(sum(c.right for c in choices.values()), n)}")
    for name, tool in (("search", SEARCH_TOOL), ("glossary", GLOSSARY_TOOL)):
        matrix = tool_matrix(tuple(cases.values()), runs, tool)
        lines.append(f"\n{name:<12}{'every rep':>10}{'some reps':>10}{'never':>10}   (called)")
        for row, counts in matrix.items():
            lines.append(f"  {row:<10}{counts.every:>10}{counts.some:>10}{counts.never:>10}")
        needed, allowed, forbidden = matrix["needed"], matrix["allowed"], matrix["forbidden"]
        called = [row.every + row.some for row in (needed, allowed, forbidden)]
        lines.append(f"  called when needed:            {_share(needed.every, needed.total)}")
        lines.append(f"  not forbidden when called:     {_share(called[0] + called[1], sum(called))}")
        if tool == SEARCH_TOOL and needed.total:
            minimum = tools.targets.search_called_min
            verdict = "invalid, messages left out" if left_out else share_verdict(needed.every, needed.total, minimum)
            lines.append(f"  target {minimum:.2f}: {verdict}")

    no_tool = [case_id for case_id, case in cases.items() if case.needs == "none"]
    quiet = [case_id for case_id in runs if any(not calls for calls in runs[case_id])]
    lines.append("\nno tool")
    lines.append(
        f"  none called when none needed:  {_share(sum(all(not c for c in runs[i]) for i in no_tool), len(no_tool))}"
    )
    lines.append(f"  none needed when none called:  {_share(sum(cases[i].needs == 'none' for i in quiet), len(quiet))}")

    for title, found in (
        ("needed call skipped", {i: c.skipped for i, c in choices.items() if c.skipped}),
        ("needless call", {i: c.needless for i, c in choices.items() if c.needless}),
    ):
        lines.append(f"\n{title}: {_share(len(found), n)}")
        lines += [f"  {i} {', '.join(names)}: {cases[i].message}" for i, names in found.items()]
    if record.repetitions > 1:
        changed = [case_id for case_id, choice in choices.items() if choice.changed]
        lines.append(f"\nchoice changed between repetitions: {_share(len(changed), n)}  {' '.join(changed)}")

    terms = {i: [terms_found(case, calls) for calls in runs[i]] for i, case in cases.items()}
    places = {i: [section_found(case, calls, sections) for calls in runs[i]] for i, case in cases.items()}
    lines.append("\narguments, over messages with a label whose tool was called; right means in every such repetition")
    for title, results in (("labelled terms found", terms), ("labelled section found", places)):
        judged = {i: [found for found in all_found if found is not None] for i, all_found in results.items()}
        judged = {i: found for i, found in judged.items() if found}
        missed = [i for i, found in judged.items() if not all(found)]
        lines.append(f"  {title:<24}{_share(len(judged) - len(missed), len(judged))}  {' '.join(missed)}")

    replies = [case for case in record.cases if case.case_id in runs]
    texts = [case for case in replies if case.reply is not None and writes_passage_numbers(case.reply)]
    unsupported = [case for case in replies if case.unsupported]
    stopped = [case for case in replies if case.failure_label is not None]
    lines.append(f"\nreplies {len(replies)}, of them citing a passage {sum(bool(case.cited) for case in replies)}")
    lines.append(f"  citing a passage no search returned: {len(unsupported)} {_ids(unsupported)}")
    lines.append(f"  citations dropped by the app: {sum(case.invalid_citations for case in replies)}")
    lines.append(f"  a passage number in the text: {len(texts)} {_ids(texts)}")
    lines.append(f"  no usable reply of the model: {len(stopped)} {_ids(stopped)}")
    return "\n".join(lines)


def _ids(records: Sequence[ToolCaseRecord]) -> str:
    """List records as message and repetition, e.g. "TC-04/2"."""
    return " ".join(f"{record.case_id}/{record.repetition}" for record in records)


def comparison_summary(tools: ToolSet, before: ToolRunRecord, after: ToolRunRecord) -> str:
    """Return the report of ``compare_first``: the change of the share of right choices and the messages behind it."""
    result = compare_first(tools, before, after)
    lost, gained, n = len(result.lost), len(result.gained), result.messages
    if n == 0:
        return f"\nagainst run {before.run_id[:8]}: no message was measured in both runs"
    same = n - lost - gained
    was = [1.0] * lost + [0.0] * gained + [0.0] * same
    now = [0.0] * lost + [1.0] * gained + [0.0] * same
    change = paired_change(was, now)
    interval = f"({change.interval.low:+.2f} to {change.interval.high:+.2f})" if change.interval else "(no interval)"
    p_value = flip_count([bool(x) for x in was], [bool(x) for x in now]).p_value
    chance = "" if p_value is None else f", chance of so uneven a split {p_value:.3f}"
    return (
        f"\nagainst run {before.run_id[:8]}, first repetitions, {n} messages: right {result.right_before} -> "
        f"{result.right_after}, change {change.change:+.2f} {interval}{chance}\n"
        f"  right only before: {' '.join(result.lost) or 'none'}\n  right only now: {' '.join(result.gained) or 'none'}"
    )


def main(argv: Sequence[str]) -> int:
    """Run the command and return its exit code."""
    parser = argparse.ArgumentParser(prog="python -m evalharness.evaluation.tool_choice_run")
    parser.add_argument("set_file", type=Path, help="the tool-selection set file")
    parser.add_argument("--reps", type=int, default=1, help="how many times to send every message (default 1)")
    parser.add_argument("--against", type=Path, help="the record of an earlier run of the same set to compare with")
    args = parser.parse_args(argv)
    if args.reps < 1:
        parser.error("--reps must be at least 1")
    # One log line per request would bury the summary; failed requests still show as warnings.
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    tools = load_tool_set(args.set_file)
    # Read before the run is paid for, so a wrong path costs nothing.
    earlier = None
    if args.against is not None:
        try:
            earlier = ToolRunRecord.model_validate_json(args.against.read_bytes())
        except (OSError, ValidationError) as error:
            parser.error(f"--against: {error}")
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    try:
        record, sections = asyncio.run(_run(tools, args.set_file.read_bytes(), settings, stack, args.reps))
    except RunRefused as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    path = write_record(record, RUNS_DIR)
    print(summary(tools, record, sections))
    if earlier is not None:
        print(comparison_summary(tools, earlier, record))
    print(f"\nrecord: {path}")
    return 0


async def _run(
    tools: ToolSet, set_bytes: bytes, settings: HarnessSettings, stack: StackSettings, repetitions: int
) -> tuple[ToolRunRecord, dict[str, str | None]]:
    """Make the run against the stack; also return the section of every stored passage, for the report."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True)
    with CorpusReader(settings, stack) as corpus:
        async with SutTransport(settings) as sut, TraceReader(trace_store(settings, stack), TRACE_WAIT_S) as traces:
            record = await run(
                tools,
                set_bytes,
                sut,
                corpus,
                traces,
                lambda: read_ledger(settings.proxy_ledger_file),
                repetitions=repetitions,
                harness_commit=commit,
                harness_dirty=bool(status.stdout.strip()),
            )
        return record, corpus.chunk_sections(tools.course_id)


def write_record(record: ToolRunRecord, folder: Path) -> Path:
    """Write the record as a new JSON file in ``folder`` and return its path; never replace an existing file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record.started_at:%Y%m%dT%H%M%SZ}-{record.course_id}-{record.run_id[:8]}.json"
    with path.open("x", encoding="utf-8") as file:
        file.write(record.model_dump_json(indent=2))
    return path


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
