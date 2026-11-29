"""The judge record: which judge gave a set of verdicts, and how far it agreed with the reference labels.

A judged number means something only together with the judge that produced it: its model, the rubric, the exact
message it is sent, and the agreement measured for that combination. The record keeps these together, so a later
judged run can name its judge and two runs with different judges are not compared. It holds numbers and names only,
no course text, so it can be committed.
"""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from evalharness.judge.agreement import JudgedLine, Labels
from evalharness.judge.explanation import JudgeCase, judge_messages, reply_schema
from evalharness.judge.explanation_set import SetCase
from evalharness.judge.rubric import Rubric
from evalharness.stats.agreement import confusion, kappa_estimate, same_in_every_run

# A fixed case: the fingerprint must depend on how a case is written into the message, not on any real case.
_PROBE = JudgeCase(
    stem="stem",
    options={"a": "first", "b": "second"},
    keys=("a",),
    selected=("b",),
    passages=("one", "two"),
    explanation="explanation",
)


class CheckAgreement(BaseModel):
    """The agreement of the judge with the labels on one check of the rubric, on the first run."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    check: str
    n: int
    label_no: int
    judge_no: int
    both_no: int
    # The labels say "no", the judge "yes".
    missed: int
    # The judge says "no", the labels "yes".
    false_alarm: int
    # None when kappa has no value: every label of both raters is the same.
    kappa: float | None
    # None when there is no interval: kappa has no value, or the two never differ.
    kappa_low: float | None
    kappa_high: float | None
    # In how many of the cases judged in every run the verdict was the same in every run; None for a single run.
    same_in_every_run: int | None
    judged_in_every_run: int


class JudgeRecord(BaseModel):
    """A judge and its measured agreement with the reference labels of one part of a labelled set."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    judge_model: str
    # The model names the provider returned for these calls; more than one means the model changed during the run.
    models_returned: tuple[str, ...]
    rubric_version: str
    # Changes when the rubric's text or the way a case is written into the judge's message changes.
    fingerprint: str
    set_version: str
    part: str
    labels_sha256: str
    cases: int
    not_judged: tuple[str, ...]
    runs: int
    checks: tuple[CheckAgreement, ...]


def judge_fingerprint(rubric: Rubric) -> str:
    """Return the hash of everything the judge is sent for a fixed case: both messages and the reply shape."""
    sent = [judge_messages(rubric, _PROBE), reply_schema(rubric)]
    return hashlib.sha256(json.dumps(sent, sort_keys=True).encode("utf-8")).hexdigest()


def build_record(
    rubric: Rubric,
    cases: Sequence[SetCase],
    labels: Labels,
    judged: Sequence[JudgedLine],
    *,
    judge_model: str,
    models_returned: Sequence[str],
    set_version: str,
    part: str,
    labels_file: Path,
) -> JudgeRecord:
    """Return the record of ``judged`` against ``labels`` for ``cases``.

    As in the agreement report, a case counts in the agreement numbers only when its first run was judged, and in
    the stability numbers only when every run was.
    """
    runs = sorted({line.run for line in judged})
    by_run = {
        run: {line.number: line.verdicts for line in judged if line.run == run and line.verdicts is not None}
        for run in runs
    }
    first = by_run[runs[0]]
    judged_first = [item for item in cases if item.number in first]
    stable_cases = [item for item in cases if all(item.number in by_run[run] for run in runs)]
    checks = []
    for dimension in rubric.dimensions:
        reference = [labels[item.number][dimension.id] for item in judged_first]
        verdicts = [first[item.number][dimension.id].verdict for item in judged_first]
        counts = confusion(reference, verdicts)
        estimate = kappa_estimate(reference, verdicts)
        interval = estimate.interval if estimate is not None else None
        per_run = [[by_run[run][item.number][dimension.id].verdict for item in stable_cases] for run in runs]
        checks.append(
            CheckAgreement(
                check=dimension.id,
                n=counts.n,
                label_no=counts.both_no + counts.missed,
                judge_no=counts.both_no + counts.false_alarm,
                both_no=counts.both_no,
                missed=counts.missed,
                false_alarm=counts.false_alarm,
                kappa=estimate.kappa if estimate is not None else None,
                kappa_low=interval.low if interval is not None else None,
                kappa_high=interval.high if interval is not None else None,
                same_in_every_run=same_in_every_run(per_run) if len(runs) > 1 else None,
                judged_in_every_run=len(stable_cases),
            )
        )
    return JudgeRecord(
        judge_model=judge_model,
        models_returned=tuple(sorted(set(models_returned))),
        rubric_version=rubric.version,
        fingerprint=judge_fingerprint(rubric),
        set_version=set_version,
        part=part,
        labels_sha256=hashlib.sha256(labels_file.read_bytes()).hexdigest(),
        cases=len(cases),
        not_judged=tuple(item.number for item in cases if item.number not in first),
        runs=len(runs),
        checks=tuple(checks),
    )


class JudgeNotLocked(Exception):
    """A judged run may not start: no agreement was measured for this judge, or the judge changed since."""


def locked_judge(records: Path, rubric: Rubric, judge_model: str) -> JudgeRecord:
    """Return the record of the judge a run is about to use, read from the folder ``records``.

    Refused when the folder has no record of this rubric and model, so no verdict is read from a judge nobody
    checked; and when the record's fingerprint is not the fingerprint of the rubric and message as they are now,
    so the agreement of an earlier wording is never taken for the agreement of this one.
    """
    file = records / f"{rubric.version}__{judge_model.replace('/', '_')}.json"
    if not file.is_file():
        raise JudgeNotLocked(f"{file} is missing: measure the agreement of {judge_model} with {rubric.version} first")
    record = JudgeRecord.model_validate_json(file.read_text(encoding="utf-8"))
    if record.judge_model != judge_model or record.rubric_version != rubric.version:
        raise JudgeNotLocked(f"{file} is the record of {record.judge_model} with {record.rubric_version}")
    if record.fingerprint != judge_fingerprint(rubric):
        raise JudgeNotLocked(
            f"{file}: the rubric or the judge's message changed since the agreement was measured; measure it again"
        )
    return record
