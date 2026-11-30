"""Judges the answer texts of an answer run: is every statement supported by the passages, and does the answer
answer the question.

Only asks the app answered are judged. A declined ask and a failed ask have no answer text; they are counted and
left out of every share, and so is an answer the judge model gave no usable reply for. The shares are computed on
the first repetition, one answer per question, so their intervals hold; the later repetitions show for how many
questions a verdict stayed the same. Every share is also given by the exact verdict of the answer run (cited the
gold section, cited another section, answered a question the course does not answer).

A run starts only with a judge whose agreement with human labels was measured on answers (its record in
``judges/``), and writes the judge it used into its own record.

Usage, from evaluation-harness/, on a stack with the LLM proxy (new judge calls are paid, repeated ones replayed):
    python -m evalharness.judge.judged_answers runs/answers/<record>.json --rubric rubrics/answer_v1.toml
"""

import argparse
import hashlib
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from evalharness.datasets.qa_set import load_qa_set
from evalharness.evaluation.answer_record import AnswerRunRecord
from evalharness.judge.answer import AnswerCase
from evalharness.judge.explanation import JudgeFailed, Verdict
from evalharness.judge.form_relations import JudgeUsed
from evalharness.judge.record import JudgeNotLocked, JudgeRecord, locked_judge
from evalharness.judge.rubric import Rubric, load_rubric
from evalharness.judge.subject import judge_case
from evalharness.oracles.answer import AnswerVerdict
from evalharness.proxy.ledger import read_ledger
from evalharness.settings import HarnessSettings, load_stack_settings
from evalharness.stats.intervals import share_interval

_RECORDS = Path("judges")
_OUT_ROOT = Path("runs/judge/answers")
# The exact verdicts of an ask the app answered; every other verdict has no answer text.
_ANSWERED: tuple[AnswerVerdict, ...] = ("cited_gold", "cited_other", "answered_unsupported")
type AskKey = tuple[str, int]


class RunRefused(Exception):
    """The run cannot start or cannot be trusted; the message says why."""


class JudgedAnswer(BaseModel):
    """What the judge gave for one answer: its verdicts with their reasoning, or why it was not judged."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    case_id: str
    repetition: int
    # Finds the call in the proxy's ledger.
    request_id: str
    verdicts: dict[str, Verdict] | None
    failed: str | None


class CheckShare(BaseModel):
    """How many judged answers of one group passed one check, in the first repetition."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    check: str
    # "all", or the exact verdict of the answer run the answers of the group have.
    group: str
    judged: int
    yes: int


class CheckStability(BaseModel):
    """For how many questions the verdict of one check was the same in every repetition."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    check: str
    # Questions answered and judged in every repetition.
    questions: int
    same: int


class JudgedSummary(BaseModel):
    """The judged numbers of an answer run."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    # Counts of the first repetition: every ask, the asks the app answered, and the answers without a usable
    # reply of the judge.
    asks: int
    answered: int
    not_judged: tuple[str, ...]
    shares: tuple[CheckShare, ...]
    # Empty for a run with one repetition.
    stability: tuple[CheckStability, ...]


class JudgedAnswerRun(BaseModel):
    """A judged answer run: which answers, which judge, and the numbers."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    answer_run_id: str
    qa_file: str
    at: datetime
    judge: JudgeUsed
    summary: JudgedSummary
    # What the judge calls of this run cost that were not answered from a recording.
    paid_usd: float


def cases_to_judge(record: AnswerRunRecord, questions: Mapping[str, str]) -> dict[AskKey, AnswerCase]:
    """Return every answered ask of ``record`` as a case for the judge, by (case id, repetition).

    The passages are the ones the run's own search found for the question. Refused when the record keeps no
    answer texts (it was made before answers were judged): the run would judge nothing and report no finding.
    """
    if record.passages is None:
        raise RunRefused("the answer record keeps no answer texts and passages; make the answer run again")
    return {
        (case.case_id, case.repetition): AnswerCase(
            question=questions[case.case_id], passages=record.passages[case.case_id], answer=case.answer
        )
        for case in record.cases
        if case.answer is not None
    }


def judge_answers(
    cases: Mapping[AskKey, AnswerCase], rubric: Rubric, run_id: str, model: str, proxy_url: str
) -> list[JudgedAnswer]:
    """Judge every case once and return one line per case; a failed call is kept as a line without verdicts.

    The request id names the answer run, the rubric, the question and the repetition, so a repeated command is
    answered from the proxy's recordings and costs nothing.
    """
    lines = []
    for (case_id, repetition), case in cases.items():
        request_id = f"evalharness-judged-{run_id[:8]}-{rubric.version}-{case_id}-{repetition}"
        verdicts = None
        cause = None
        try:
            verdicts = judge_case(rubric, case, model=model, proxy_url=proxy_url, request_id=request_id)
        except JudgeFailed as failed:
            cause = failed.cause
        lines.append(
            JudgedAnswer(case_id=case_id, repetition=repetition, request_id=request_id, verdicts=verdicts, failed=cause)
        )
        print(f"  {case_id} #{repetition} {'judged' if verdicts else f'NOT JUDGED: {cause}'}", flush=True)
    return lines


def summarise(
    exact: Mapping[AskKey, AnswerVerdict], lines: Sequence[JudgedAnswer], checks: Sequence[str]
) -> JudgedSummary:
    """Return the judged numbers from the exact verdict of every ask and the judged lines.

    A share counts only answers of the first repetition that the judge gave verdicts for: a declined or failed
    ask has no line, and an answer the judge did not judge is named, never counted as a "no". A question counts
    for stability only when it was answered and judged in every repetition.
    """
    repetitions = sorted({repetition for _, repetition in exact})
    judged = {(line.case_id, line.repetition): line.verdicts for line in lines if line.verdicts is not None}
    first = {case_id: verdicts for (case_id, repetition), verdicts in judged.items() if repetition == repetitions[0]}
    shares = []
    for check in checks:
        for group in ("all", *_ANSWERED):
            members = [
                verdicts
                for case_id, verdicts in first.items()
                if group == "all" or exact[(case_id, repetitions[0])] == group
            ]
            yes = sum(1 for verdicts in members if verdicts[check].verdict)
            shares.append(CheckShare(check=check, group=group, judged=len(members), yes=yes))
    stability = []
    every = [case_id for case_id in first if all((case_id, repetition) in judged for repetition in repetitions)]
    for check in checks if len(repetitions) > 1 else ():
        seen = [{judged[(case_id, repetition)][check].verdict for repetition in repetitions} for case_id in every]
        stability.append(CheckStability(check=check, questions=len(every), same=sum(1 for s in seen if len(s) == 1)))
    return JudgedSummary(
        asks=sum(1 for _, repetition in exact if repetition == repetitions[0]),
        answered=sum(1 for line in lines if line.repetition == repetitions[0]),
        not_judged=tuple(line.case_id for line in lines if line.repetition == repetitions[0] and line.verdicts is None),
        shares=tuple(shares),
        stability=tuple(stability),
    )


def _share(yes: int, total: int) -> str:
    """Print a count of a total with its share and 95 % interval, or a dash when the group is empty."""
    if total == 0:
        return "-"
    interval = share_interval(yes, total)
    return f"{yes} of {total} = {yes / total:.2f} ({interval.low:.2f} to {interval.high:.2f})"


def run_report(
    run: JudgedAnswerRun, lines: Sequence[JudgedAnswer], exact: Mapping[AskKey, AnswerVerdict], checks: Sequence[str]
) -> str:
    """Return the report of a judged answer run as Markdown: the judge, the counts, the shares per check and exact
    verdict, the stability, then every "no" and every answer to a question the course does not answer with the
    judge's reasoning."""
    summary = run.summary
    judge = run.judge
    kappa = ", ".join(f"{check} {'-' if value is None else f'{value:.2f}'}" for check, value in judge.kappa.items())
    out = [
        f"# Judged answers of run {run.answer_run_id[:8]} ({run.qa_file})",
        "",
        f"Judge: {judge.judge_model} (answered as {', '.join(judge.models_returned) or 'recordings only'}), rubric "
        f"{judge.rubric_version}; kappa with the labels: {kappa}. Paid: USD {run.paid_usd:.3f}.",
        "",
        f"First repetition: {summary.asks} asks, {summary.answered} answered by the app, "
        f"{summary.answered - len(summary.not_judged)} judged; not judged: {', '.join(summary.not_judged) or 'none'}. "
        "Declined and failed asks have no answer text and are in no share.",
        "",
        "## Share of judged answers that pass each check (first repetition, 95 % interval)",
        "",
        "| Check | all | " + " | ".join(_ANSWERED) + " |",
        "|---|---|" + "---|" * len(_ANSWERED),
    ]
    by_key = {(share.check, share.group): share for share in summary.shares}
    for check in checks:
        cells = [_share(by_key[(check, group)].yes, by_key[(check, group)].judged) for group in ("all", *_ANSWERED)]
        out.append(f"| {check} | " + " | ".join(cells) + " |")
    if summary.stability:
        out += ["", "## Questions whose verdict was the same in every repetition", ""]
        out += [f"- {item.check}: {_share(item.same, item.questions)}" for item in summary.stability]
    out += ["", "## Every answer that failed a check, and every answer to a question the course does not answer", ""]
    for line in lines:
        if line.verdicts is None:
            continue
        verdict = exact[(line.case_id, line.repetition)]
        failed = [check for check in checks if not line.verdicts[check].verdict]
        if not failed and verdict != "answered_unsupported":
            continue
        out.append(f"- **{line.case_id}** #{line.repetition} ({verdict}): failed {', '.join(failed) or 'no check'}.")
        out += [f"  - {check}: {line.verdicts[check].reasoning}" for check in checks]
    return "\n".join(out) + "\n"


def _judge_used(record: JudgeRecord, models_returned: Sequence[str]) -> JudgeUsed:
    """Return the judge of a run as its run record names it, from the judge's own record."""
    return JudgeUsed(
        judge_model=record.judge_model,
        models_returned=tuple(sorted(set(models_returned))),
        rubric_version=record.rubric_version,
        fingerprint=record.fingerprint,
        labels_sha256=record.labels_sha256,
        kappa={check.check: check.kappa for check in record.checks},
    )


def main() -> int:
    """Judge the answers of the run named on the command line; write the judged lines, the run record and the
    report. Exit code 0 when done, 1 when some answer was not judged or another model answered, 2 when refused."""
    parser = argparse.ArgumentParser(description="Judge the answer texts of an answer run.")
    parser.add_argument("record", type=Path, help="the record of the answer run")
    parser.add_argument("--rubric", type=Path, required=True, help="the rubric of answers")
    arguments = parser.parse_args()
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    started = datetime.now(UTC)
    try:
        rubric = load_rubric(arguments.rubric)
        judge = locked_judge(_RECORDS, rubric, settings.judge_model, AnswerCase)
        record = AnswerRunRecord.model_validate_json(arguments.record.read_text(encoding="utf-8"))
        qa_file = Path(record.qa_file)
        if hashlib.sha256(qa_file.read_bytes()).hexdigest() != record.qa_sha256:
            # A changed question under the same id would be judged against an answer to its earlier wording.
            raise RunRefused(f"{qa_file} changed since the answer run was made")
        questions = {case.id: case.question for case in load_qa_set(qa_file).cases}
        cases = cases_to_judge(record, questions)
        proxy_url = f"http://{settings.db_host}:{stack.eval_proxy_published_port}"
        lines = judge_answers(cases, rubric, record.run_id, settings.judge_model, proxy_url)
        if all(line.verdicts is None for line in lines):
            # Nothing is written: an earlier result of this run would be replaced by an empty one.
            raise RunRefused(
                f"no answer was judged ({lines[0].failed if lines else 'the run holds no answer'}); is the proxy "
                "recording, or replaying from the folder these calls were recorded into?"
            )
    except (RunRefused, JudgeNotLocked) as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    ids = {line.request_id for line in lines}
    # A repeated call carries the request id of the first one, whose line is still in the ledger.
    calls = [
        line
        for line in read_ledger(settings.proxy_ledger_file)
        if line.at >= started and line.request_id in ids and line.model_requested == settings.judge_model
    ]
    returned = [line.model_returned for line in calls if line.model_returned is not None]
    exact = {(case.case_id, case.repetition): case.score.verdict for case in record.cases}
    checks = [dimension.id for dimension in rubric.dimensions]
    run = JudgedAnswerRun(
        answer_run_id=record.run_id,
        qa_file=record.qa_file,
        at=started,
        judge=_judge_used(judge, returned),
        summary=summarise(exact, lines, checks),
        paid_usd=sum(line.cost_usd or 0.0 for line in calls if line.source == "upstream"),
    )
    _OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = f"{record.run_id[:8]}_{rubric.version}_{settings.judge_model.replace('/', '_')}"
    (_OUT_ROOT / f"{stem}_run.json").write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    (_OUT_ROOT / f"{stem}_judged.jsonl").write_text(
        "\n".join(line.model_dump_json() for line in lines) + "\n", encoding="utf-8", newline="\n"
    )
    report = _OUT_ROOT / f"{stem}_report.md"
    report.write_text(run_report(run, lines, exact, checks), encoding="utf-8", newline="\n")
    print(f"report written to {report}")
    other = sorted(set(returned) - set(judge.models_returned))
    if other:
        print(
            f"the provider answered as {other}; the agreement was measured with {judge.models_returned}",
            file=sys.stderr,
        )
        return 1
    return 1 if run.summary.not_judged else 0


if __name__ == "__main__":
    sys.exit(main())
