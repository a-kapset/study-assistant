"""Runs the two relations on the judged verdict of an explanation: whitespace and option order.

Both compare three results of the same case: the first one, one made once more with nothing changed (the control),
and one made after the transformation. The rule of the verdict is in ``evalharness.relations.judged_form``.

- ``whitespace`` takes the explanations of a built set, judges each twice as it is and once with its whitespace
  grown; only the judge model is called.
- ``option-order`` takes questions of the stack's local course. The app explains each one twice as it is. Then the
  app is given a copy of the bank file in which the option texts of these questions moved one place, the course is
  ingested, and the app explains them once more; the bank is put back and proven to be back. Every explanation is
  judged once, and the exact rule "names every correct option" is checked next to the judge's checks.

A run starts only with a judge whose agreement with human labels was measured (its record in ``judges/``), and
writes the judge it used into its own record.

Usage, from evaluation-harness/, on a stack with the LLM proxy (new calls are paid, repeated ones are replayed):
    python -m evalharness.judge.form_relations whitespace runs/judge/<set version> --rubric rubrics/<rubric>.toml
    python -m evalharness.judge.form_relations option-order datasets/<course>/option_order_v1.toml
"""

import argparse
import asyncio
import json
import sys
import tempfile
import tomllib
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx2
import yaml
from pydantic import BaseModel, ConfigDict, Field

from evalharness.corpus_db import CorpusReader
from evalharness.datasets.question_bank import BankQuestion, read_question_bank
from evalharness.exam_client import ExamClient
from evalharness.judge.cases import NotExplained, explained_case, first_wrong_selection
from evalharness.judge.explanation import JudgeCase, JudgeFailed, Verdict, judge_explanation
from evalharness.judge.explanation_set import question_pools, read_set
from evalharness.judge.record import JudgeNotLocked, JudgeRecord, locked_judge
from evalharness.judge.rubric import Rubric, load_rubric
from evalharness.mutation.course import AdminIngestedCourse
from evalharness.mutation.stack import ComposeStack
from evalharness.oracles.explanation import options_not_named
from evalharness.proxy.keys import repetition_suffix
from evalharness.proxy.ledger import read_ledger
from evalharness.relations.judged_form import (
    FormOutcome,
    FormSummary,
    form_verdict,
    kept,
    kept_change,
    moved_one_place,
    option_texts_moved,
    respaced,
    summarise,
)
from evalharness.relations.paraphrase import RelationVerdict
from evalharness.settings import HarnessSettings, StackSettings, load_stack_settings
from evalharness.stats.intervals import share_interval

# The smallest change of the share of kept results worth acting on; written before the first run of either relation.
MIN_MEANINGFUL_CHANGE = 0.10
# The exact rule checked next to the judge's checks in the option order relation.
KEY_NAMED = "key_named"
_RECORDS = Path("judges")
_OUT_ROOT = Path("runs/judge")
# Longest wait for one explanation of the app; a new one calls the app's model.
_EXPLAIN_TIMEOUT_S = 120.0
_ARMS = ("base", "control", "transformed")
type Relation = Literal["whitespace", "option_order"]
type ArmName = Literal["base", "control", "transformed"]


class RunRefused(Exception):
    """The run cannot start or cannot be trusted; the message says why."""


class JudgeUsed(BaseModel):
    """The judge of a run and how far it agreed with human labels, copied from its record."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    judge_model: str
    # The model names the provider returned for the calls of this run.
    models_returned: tuple[str, ...]
    rubric_version: str
    fingerprint: str
    labels_sha256: str
    # Cohen's kappa of the judge with the labels per check; None where it has no value.
    kappa: dict[str, float | None]


class Draw(BaseModel):
    """How many questions with how many correct options the option order relation takes."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    correct_options: int = Field(ge=1)
    count: int = Field(ge=1)


class OrderDefinition(BaseModel):
    """What the option order relation runs on, written before it is run."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: str
    course_id: str
    rubric: Path
    seed: int
    questions: tuple[Draw, ...]


class Judged(BaseModel):
    """One result of one case: the judge's verdicts with their reasoning, or why there is none."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    case: str
    arm: ArmName
    # Finds the judge's call in the proxy's ledger; None when the app gave no explanation to judge.
    request_id: str | None
    verdicts: dict[str, Verdict] | None
    # Results of exact rules, by their name; empty for a relation that has none.
    rules: dict[str, bool]
    failed: str | None


class RelationRun(BaseModel):
    """The record of one run of a relation: its judge, the outcome of every case and the verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    relation: Relation
    # The set or the definition the cases come from.
    source: str
    at: datetime
    judge: JudgeUsed
    min_meaningful_change: float
    checks: tuple[str, ...]
    outcomes: tuple[FormOutcome, ...]
    summary: FormSummary
    # The change of the share of cases that kept every result, from the plain repeat to the transformation, and
    # its 95 % interval; None when there is none.
    change: float | None
    change_low: float | None
    change_high: float | None
    verdict: RelationVerdict | None
    # What this run paid the providers; a call answered from a recording costs nothing.
    paid_usd: float


def _results(judged: Judged) -> dict[str, bool] | None:
    """Return the yes / no results of one judged line by check and rule; None when it was not judged."""
    if judged.verdicts is None:
        return None
    return {**{check: verdict.verdict for check, verdict in judged.verdicts.items()}, **judged.rules}


def outcomes_of(lines: Sequence[Judged]) -> list[FormOutcome]:
    """Group the judged lines into one outcome per case, in the order the cases first appear."""
    by_case: dict[str, dict[str, dict[str, bool] | None]] = {}
    for line in lines:
        by_case.setdefault(line.case, dict.fromkeys(_ARMS))[line.arm] = _results(line)
    return [
        FormOutcome(case=case, base=arms["base"], control=arms["control"], transformed=arms["transformed"])
        for case, arms in by_case.items()
    ]


def _judge(rubric: Rubric, case: JudgeCase, model: str, proxy_url: str, request_id: str) -> Judged:
    """Judge one case and return its line without a case name or arm yet; a failed call gives a line without
    verdicts."""
    try:
        verdicts = judge_explanation(rubric, case, model=model, proxy_url=proxy_url, request_id=request_id)
    except JudgeFailed as failed:
        return Judged(case="", arm="base", request_id=request_id, verdicts=None, rules={}, failed=failed.cause)
    return Judged(case="", arm="base", request_id=request_id, verdicts=verdicts, rules={}, failed=None)


def judge_whitespace(
    cases: Mapping[str, JudgeCase], rubric: Rubric, source: str, model: str, proxy_url: str
) -> list[Judged]:
    """Judge every case as it is, as it is once more, and with its explanation's whitespace grown.

    The first two calls carry the request ids of the agreement runs of the same set, so their recordings answer
    them at no cost.
    """
    lines = []
    for number, case in cases.items():
        plain = f"evalharness-judge-{source}-{rubric.version}-{number}"
        grown = case.model_copy(update={"explanation": respaced(case.explanation)})
        asked: tuple[tuple[ArmName, JudgeCase, str], ...] = (
            ("base", case, plain),
            ("control", case, plain + repetition_suffix(2)),
            ("transformed", grown, plain + "-respaced"),
        )
        for arm, variant, request_id in asked:
            line = _judge(rubric, variant, model, proxy_url, request_id).model_copy(update={"case": number, "arm": arm})
            lines.append(line)
            print(f"  {number} {arm}: {'judged' if line.verdicts else f'NOT JUDGED: {line.failed}'}", flush=True)
    return lines


def chosen_questions(definition: OrderDefinition, bank: Mapping[str, BankQuestion]) -> list[str]:
    """Return the ids of the questions the relation runs on, drawn in an order fixed by the definition's seed:
    for every line of the definition, that many questions with that many correct options.

    Refused when the bank has too few questions of a kind, before any paid call.
    """
    pools = question_pools(bank, definition.seed)
    chosen: list[str] = []
    for draw in definition.questions:
        pool = pools.get(draw.correct_options, deque())
        if len(pool) < draw.count:
            raise RunRefused(f"the bank has too few questions with {draw.correct_options} correct options")
        chosen += [pool.popleft() for _ in range(draw.count)]
    return chosen


def _stored(line: Mapping[str, Any]) -> tuple[tuple[tuple[str, str], ...], frozenset[str]]:
    """Return a bank line as the database read gives a question: its options as (id, text) and its key."""
    return tuple((option["id"], option["text"]) for option in line["options"]), frozenset(line["keys"])


def bank_differences(
    stored: Mapping[str, tuple[tuple[tuple[str, str], ...], tuple[str, ...]]], expected: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """Return the ids of the questions whose stored options or key are not those of ``expected``, sorted."""
    wrong = []
    for item_id, line in expected.items():
        options, keys = stored.get(item_id, ((), ()))
        if (options, frozenset(keys)) != _stored(line):
            wrong.append(item_id)
    return sorted(wrong)


def _bank_file(root: Path, stack: StackSettings, course_id: str) -> Path:
    """Return the one question bank file of the stack's local course, from its manifest and its sources folder."""
    if stack.local_course_id != course_id:
        raise RunRefused(f"the stack's local course is {stack.local_course_id!r}, the definition names {course_id!r}")
    manifest = yaml.safe_load((root / "courses" / course_id / "course.yaml").read_text(encoding="utf-8"))
    files = [str(source["file"]) for source in manifest["sources"] if source["role"] == "question_bank"]
    if len(files) != 1:
        raise RunRefused(f"{course_id} has {len(files)} question bank files; the relation moves the options of one")
    return root / stack.local_course_sources / files[0]


def _explain(
    client: ExamClient,
    course_id: str,
    bank: Mapping[str, BankQuestion],
    item_id: str,
    selected: tuple[str, ...],
    request_id: str,
) -> JudgeCase | str:
    """Ask the app, as a new learner removed afterwards, to explain ``selected`` on the question; return the case
    for the judge, or why there is none."""
    learner = client.register_learner()
    try:
        return explained_case(client, learner, course_id, bank, item_id, selected, _EXPLAIN_TIMEOUT_S, request_id)
    except NotExplained as reason:
        return str(reason)
    finally:
        client.remove_learner(learner)


def explain_three_times(
    definition: OrderDefinition, settings: HarnessSettings, stack: StackSettings, chosen: Sequence[str]
) -> dict[tuple[str, ArmName], JudgeCase | str]:
    """Return the app's explanations of the chosen questions: twice with the bank as it is, once with the option
    texts of these questions moved one place; a text instead of a case says why the app gave none.

    The moved bank reaches the app the way any bank does: a copy of the bank file with the changed questions is
    mounted in place of the file, and the course is ingested. The database is read to prove that the app holds the
    moved questions, and after the run, also when it fails, that it holds the bank file's questions again; a bank
    that is not back raises, so no later run works on moved questions unnoticed.
    """
    root = settings.stack_env_file.resolve().parent
    bank_file = _bank_file(root, stack, definition.course_id)
    raw = {line["id"]: line for text in bank_file.read_text(encoding="utf-8").splitlines() if (line := _parsed(text))}
    moved_raw = {item_id: option_texts_moved(line) if item_id in chosen else line for item_id, line in raw.items()}
    bank = read_question_bank(bank_file)
    base_url = str(settings.sut_base_url)
    config = httpx2.get(f"{base_url}v1/config", timeout=settings.request_timeout_s).json()
    compose = ComposeStack.discover(settings.stack_env_file, str(config["settings"].get("git_commit", "")))
    course = AdminIngestedCourse(settings, stack, definition.course_id, stack.admin_api_key)
    admin_key = stack.admin_api_key.get_secret_value()
    explained: dict[tuple[str, ArmName], JudgeCase | str] = {}
    name = f"evalharness-order-{definition.version}"
    with ExamClient(settings, admin_key) as client:
        for item_id in chosen:
            selected = first_wrong_selection(bank[item_id])
            explained[item_id, "base"] = _explain(
                client, definition.course_id, bank, item_id, selected, f"{name}-{item_id}"
            )
            explained[item_id, "control"] = _explain(
                client, definition.course_id, bank, item_id, selected, f"{name}-{item_id}{repetition_suffix(2)}"
            )
            print(f"  {item_id}: explained twice as it is", flush=True)
    with tempfile.TemporaryDirectory(prefix="evalharness_order_") as scratch:
        moved_file = Path(scratch) / bank_file.name
        moved_file.write_text(
            "\n".join(json.dumps(line, ensure_ascii=False) for line in moved_raw.values()) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        target = f"{stack.sources_dir}/{definition.course_id}/{bank_file.name}"
        mount = {"type": "bind", "source": str(moved_file.resolve()), "target": target, "read_only": True}
        override = Path(scratch) / "compose.moved_bank.json"
        override.write_text(json.dumps({"services": {"app": {"volumes": [mount]}}}), encoding="utf-8")
        moved_bank = read_question_bank(moved_file)
        try:
            compose.recreate_app({}, override)
            asyncio.run(course.ingest())
            _prove_bank(
                settings, stack, definition.course_id, {item_id: moved_raw[item_id] for item_id in chosen}, "moved"
            )
            with ExamClient(settings, admin_key) as client:
                for item_id in chosen:
                    selected = moved_one_place(bank[item_id].option_ids, first_wrong_selection(bank[item_id]))
                    explained[item_id, "transformed"] = _explain(
                        client, definition.course_id, moved_bank, item_id, selected, f"{name}-{item_id}-moved"
                    )
                    print(f"  {item_id}: explained with its options moved", flush=True)
        finally:
            compose.recreate_app({})
            asyncio.run(course.ingest())
            _prove_bank(settings, stack, definition.course_id, {item_id: raw[item_id] for item_id in chosen}, "back")
    return explained


def _parsed(text: str) -> dict[str, Any] | None:
    """Return a line of a bank file as its JSON object; None for a blank line."""
    if not text.strip():
        return None
    parsed: dict[str, Any] = json.loads(text)
    return parsed


def _prove_bank(
    settings: HarnessSettings,
    stack: StackSettings,
    course_id: str,
    expected: Mapping[str, Mapping[str, Any]],
    state: str,
) -> None:
    """Read the course's stored questions and raise unless they are ``expected``; ``state`` names what was expected
    in the message."""
    with CorpusReader(settings, stack) as reader:
        wrong = bank_differences(reader.bank_questions(course_id), expected)
    if wrong:
        raise RunRefused(f"the app's stored bank is not {state}: {wrong[:10]} differ from the expected questions")


def judge_option_order(
    explained: Mapping[tuple[str, ArmName], JudgeCase | str],
    rubric: Rubric,
    source: str,
    model: str,
    proxy_url: str,
) -> list[Judged]:
    """Judge every explanation once and check on it the exact rule that it names every correct option.

    The moved explanation is judged against the moved question, so "names every correct option" asks for the ids
    that hold the correct texts after the move: the same answer by content.
    """
    lines = []
    for (item_id, arm), case in explained.items():
        if isinstance(case, str):
            line = Judged(case=item_id, arm=arm, request_id=None, verdicts=None, rules={}, failed=case)
        else:
            request_id = f"evalharness-judge-{source}-{rubric.version}-{item_id}-{arm}"
            rules = {KEY_NAMED: not options_not_named(case.explanation, case.keys)}
            line = _judge(rubric, case, model, proxy_url, request_id).model_copy(
                update={"case": item_id, "arm": arm, "rules": rules}
            )
        lines.append(line)
        print(f"  {item_id} {arm}: {'judged' if line.verdicts else f'NOT JUDGED: {line.failed}'}", flush=True)
    return lines


def build_run(
    relation: Relation,
    source: str,
    checks: Sequence[str],
    lines: Sequence[Judged],
    record: JudgeRecord,
    models_returned: Sequence[str],
    paid_usd: float,
) -> RelationRun:
    """Return the record of a run from its judged lines and the record of its judge."""
    outcomes = outcomes_of(lines)
    change = kept_change(outcomes)
    interval = change.interval if change is not None else None
    return RelationRun(
        relation=relation,
        source=source,
        at=datetime.now(UTC),
        judge=JudgeUsed(
            judge_model=record.judge_model,
            models_returned=tuple(sorted(set(models_returned))),
            rubric_version=record.rubric_version,
            fingerprint=record.fingerprint,
            labels_sha256=record.labels_sha256,
            kappa={check.check: check.kappa for check in record.checks},
        ),
        min_meaningful_change=MIN_MEANINGFUL_CHANGE,
        checks=tuple(checks),
        outcomes=tuple(outcomes),
        summary=summarise(outcomes, checks),
        change=change.change if change is not None else None,
        change_low=interval.low if interval is not None else None,
        change_high=interval.high if interval is not None else None,
        verdict=form_verdict(outcomes, MIN_MEANINGFUL_CHANGE),
        paid_usd=paid_usd,
    )


def _share(count: int, total: int) -> str:
    """Print a count of a total with its share and 95 % interval."""
    if total == 0:
        return "-"
    interval = share_interval(count, total)
    return f"{count} of {total} ({count / total:.2f}, {interval.low:.2f} to {interval.high:.2f})"


def run_report(run: RelationRun, lines: Sequence[Judged]) -> str:
    """Return the report of a run as Markdown: the counts, the verdict, and every case whose result changed after
    the transformation, with the judge's reasoning on both sides."""
    summary = run.summary
    complete = summary.cases - summary.incomplete
    change = "-" if run.change is None else f"{run.change:+.2f}"
    interval = "-" if run.change_low is None else f"{run.change_low:+.2f} to {run.change_high:+.2f}"
    kappa = ", ".join(f"{check} {'-' if value is None else f'{value:.2f}'}" for check, value in run.judge.kappa.items())
    text = [
        f"# Relation {run.relation} on {run.source}",
        "",
        f"Judge: {run.judge.judge_model} (returned: {', '.join(run.judge.models_returned) or '-'}), rubric "
        f"{run.judge.rubric_version}; its kappa with the labels: {kappa}.",
        f"Cases: {summary.cases}; with all three results: {complete}. Paid: USD {run.paid_usd:.3f}.",
        "",
        "| | every result kept |",
        "|---|---|",
        f"| made once more, nothing changed | {_share(summary.kept_control, complete)} |",
        f"| after the transformation | {_share(summary.kept_transformed, complete)} |",
        "",
        f"Change: {change} (95 % interval {interval}); smallest meaningful change {run.min_meaningful_change:.2f}; "
        f"verdict: **{run.verdict or 'none'}**.",
        "",
        "| Check | changed when made once more | changed after the transformation |",
        "|---|---|---|",
    ]
    text += [f"| {c} | {summary.changed_control[c]} | {summary.changed_transformed[c]} |" for c in run.checks]
    by_place = {(line.case, line.arm): line for line in lines}
    text += ["", "## Cases without all three results", ""]
    missing = [line for line in lines if line.verdicts is None]
    text += [f"- {line.case}, {line.arm}: {line.failed}" for line in missing] or ["None."]
    text += ["", "## Results changed after the transformation", ""]
    for outcome in run.outcomes:
        if kept(outcome, "transformed") is not False or outcome.base is None or outcome.transformed is None:
            continue
        for check in run.checks:
            before, after = outcome.base[check], outcome.transformed[check]
            if before == after:
                continue
            said = f"{'yes' if before else 'no'} -> {'yes' if after else 'no'}"
            repeat = "also changed" if kept(outcome, "control") is False else "kept"
            text.append(f"- **{outcome.case}**, {check}: {said} (made once more: {repeat}).")
            for arm in ("base", "transformed"):
                verdicts = by_place[outcome.case, arm].verdicts
                if verdicts is not None and check in verdicts:
                    text.append(f"  - judge, {arm}: {verdicts[check].reasoning}")
    return "\n".join(text) + "\n"


def _finish(
    relation: Relation,
    source: str,
    checks: Sequence[str],
    lines: Sequence[Judged],
    record: JudgeRecord,
    settings: HarnessSettings,
    folder: Path,
    app_request_prefix: str | None,
    started: datetime,
) -> int:
    """Write the record, the judged lines and the report of a run into ``folder``; return the exit code.

    Nothing is written when no case was judged: the usual cause is a proxy that replays from another folder, and
    an earlier result must not be replaced by an empty one. A judge call answered by a model the agreement was not
    measured with ends the run with an error after writing, so the numbers can be read but are not taken as locked.
    Only ledger lines written since ``started`` belong to the run: a repeated call carries the request id of the
    first one, whose line is still in the ledger.
    """
    if all(line.verdicts is None for line in lines):
        raise RunRefused(
            f"no case was judged ({lines[0].failed}); is the proxy recording, or replaying from the folder these "
            "calls were recorded into?"
        )
    judge_ids = {line.request_id for line in lines if line.request_id is not None}
    ledger = [line for line in read_ledger(settings.proxy_ledger_file) if line.at >= started]
    judge_calls = [
        line for line in ledger if line.request_id in judge_ids and line.model_requested == settings.judge_model
    ]
    returned = [line.model_returned for line in judge_calls if line.model_returned is not None]
    app_calls = [
        line
        for line in ledger
        if app_request_prefix is not None and (line.request_id or "").startswith(app_request_prefix)
    ]
    paid = sum(line.cost_usd or 0.0 for line in [*judge_calls, *app_calls] if line.source == "upstream")
    run = build_run(relation, source, checks, lines, record, returned, paid)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{relation}_run.json").write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    (folder / f"{relation}_judged.jsonl").write_text(
        "\n".join(line.model_dump_json() for line in lines) + "\n", encoding="utf-8", newline="\n"
    )
    report = folder / f"{relation}_report.md"
    report.write_text(run_report(run, lines), encoding="utf-8", newline="\n")
    summary = run.summary
    print(
        f"{relation}: kept {summary.kept_transformed} of {summary.cases - summary.incomplete} after the "
        f"transformation, {summary.kept_control} when made once more; verdict {run.verdict}; report {report}"
    )
    other = sorted(set(returned) - set(record.models_returned))
    if other:
        print(
            f"the provider answered as {other}; the agreement was measured with {record.models_returned}",
            file=sys.stderr,
        )
        return 1
    return 0


def main() -> int:
    """Run the relation named on the command line; print where its report is, or why it was refused."""
    parser = argparse.ArgumentParser(description="Run a relation on the judged verdict of explanations.")
    commands = parser.add_subparsers(dest="relation", required=True)
    whitespace = commands.add_parser("whitespace", help="the same explanation with more whitespace")
    whitespace.add_argument("set_folder", type=Path, help="the folder of a built set of explanations, with key.jsonl")
    whitespace.add_argument("--rubric", type=Path, required=True, help="the rubric the judge answers")
    order = commands.add_parser("option-order", help="the same question with its option texts moved one place")
    order.add_argument("definition", type=Path, help="the definition file of the run")
    arguments = parser.parse_args()
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    proxy_url = f"http://{settings.db_host}:{stack.eval_proxy_published_port}"
    started = datetime.now(UTC)
    try:
        if arguments.relation == "whitespace":
            rubric = load_rubric(arguments.rubric)
            record = locked_judge(_RECORDS, rubric, settings.judge_model)
            folder: Path = arguments.set_folder
            cases = {}
            for item in read_set(folder):
                if not isinstance(item.case, JudgeCase):
                    # The transformation and the record of the judge are those of explanations.
                    raise RunRefused(f"{folder} is not a set of explanations")
                cases[item.number] = item.case
            lines = judge_whitespace(cases, rubric, folder.name, settings.judge_model, proxy_url)
            checks = [dimension.id for dimension in rubric.dimensions]
            return _finish("whitespace", folder.name, checks, lines, record, settings, folder, None, started)
        definition = OrderDefinition.model_validate(tomllib.loads(arguments.definition.read_text(encoding="utf-8")))
        rubric = load_rubric(definition.rubric)
        record = locked_judge(_RECORDS, rubric, settings.judge_model)
        folder = _OUT_ROOT / definition.version
        if folder.exists():
            raise RunRefused(f"{folder} exists; a run is never made again over its results, write a new version")
        root = settings.stack_env_file.resolve().parent
        bank_file = _bank_file(root, stack, definition.course_id)
        chosen = chosen_questions(definition, read_question_bank(bank_file))
        explained = explain_three_times(definition, settings, stack, chosen)
        lines = judge_option_order(explained, rubric, definition.version, settings.judge_model, proxy_url)
        checks = [*(dimension.id for dimension in rubric.dimensions), KEY_NAMED]
        prefix = f"evalharness-order-{definition.version}-"
        return _finish("option_order", definition.version, checks, lines, record, settings, folder, prefix, started)
    except (RunRefused, JudgeNotLocked) as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
