"""Judges a labelled set of explanations or of answers and reports how far the judge model agrees with the
reference labels.

The judge reads every case of one part of the set several times. The first run is compared with the labels, per
check of the rubric: confusion counts, the judge's recall and precision on "no", Cohen's kappa with its interval.
The runs are compared with each other: in how many cases the verdict stayed the same. Every disagreement is listed
with the judge's reasoning and the labeller's note, to be read one by one.

Usage, from evaluation-harness/, on a stack with the LLM proxy (a new judge call is paid, a repeated one is replayed):
    python -m evalharness.judge.agreement runs/judge/<set version> --part tuning
"""

import argparse
import csv
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from evalharness.judge.explanation import JudgeFailed, Verdict
from evalharness.judge.explanation_set import Part, SetCase, read_set
from evalharness.judge.rubric import Rubric, load_rubric
from evalharness.judge.subject import judge_case
from evalharness.proxy.keys import repetition_suffix
from evalharness.proxy.ledger import read_ledger
from evalharness.settings import HarnessSettings, load_stack_settings
from evalharness.stats.agreement import confusion, kappa_estimate, same_in_every_run
from evalharness.stats.intervals import share_interval

_RUNS = 3
# Judge records of the reported part: numbers and names only, so the folder is committed.
_RECORDS = Path("judges")
_LABELS = {"yes": True, "no": False}
type Labels = dict[str, dict[str, bool]]


class JudgedLine(BaseModel):
    """What the judge gave for one case in one run: its verdicts, or why the case was not judged."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    number: str
    run: int
    # Finds the call in the proxy's ledger.
    request_id: str
    verdicts: dict[str, Verdict] | None
    failed: str | None


class LabelsRefused(Exception):
    """The labels table cannot be used; the message says which row and why."""


def load_labels(path: Path, rubric: Rubric, numbers: Sequence[str]) -> tuple[Labels, dict[str, str]]:
    """Read the labels table: for every case number its yes / no per check of the rubric, and the notes.

    Refused when a case of the set has no row, a row names no case of the set, or a label is not "yes" or "no":
    a hole or a typo must not become a missing case or a silent "no" in the agreement numbers.
    """
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = {row["number"]: row for row in csv.DictReader(file)}
    if set(rows) != set(numbers):
        raise LabelsRefused(f"{path.name}: rows and cases differ: {sorted(set(rows) ^ set(numbers))}")
    labels: Labels = {}
    for number, row in rows.items():
        labels[number] = {}
        for dimension in rubric.dimensions:
            value = (row.get(dimension.id) or "").strip()
            if value not in _LABELS:
                raise LabelsRefused(f"{path.name}: {number} has {value!r} for {dimension.id}, not yes or no")
            labels[number][dimension.id] = _LABELS[value]
    return labels, {number: (row.get("note") or "").strip() for number, row in rows.items()}


def judge_set(
    cases: Sequence[SetCase], rubric: Rubric, set_version: str, model: str, proxy_url: str, runs: int
) -> list[JudgedLine]:
    """Judge every case ``runs`` times and return one line per case and run.

    The request id names the set, the case and the repetition, so the proxy keeps one recording per repetition and
    a repeated command costs nothing. A failed call is kept as a line without verdicts.
    """
    lines = []
    for run in range(1, runs + 1):
        for item in cases:
            request_id = f"evalharness-judge-{set_version}-{rubric.version}-{item.number}{repetition_suffix(run)}"
            verdicts = None
            cause = None
            try:
                verdicts = judge_case(rubric, item.case, model=model, proxy_url=proxy_url, request_id=request_id)
            except JudgeFailed as failed:
                cause = failed.cause
            lines.append(
                JudgedLine(number=item.number, run=run, request_id=request_id, verdicts=verdicts, failed=cause)
            )
            print(f"  run {run}: {item.number} {'judged' if verdicts else f'NOT JUDGED: {cause}'}", flush=True)
    return lines


def _number(value: float | None) -> str:
    """Print a share with two decimals, or a dash when it has no value."""
    return "-" if value is None else f"{value:.2f}"


def agreement_report(
    rubric: Rubric,
    cases: Sequence[SetCase],
    labels: Labels,
    notes: Mapping[str, str],
    judged: Sequence[JudgedLine],
    title: str,
) -> str:
    """Return the agreement report of ``judged`` against ``labels`` for ``cases``, as Markdown.

    A case counts in the agreement numbers only when its first run was judged, and in the stability numbers only
    when every run was; the cases left out are counted and named, never taken as a "no".
    """
    runs = sorted({line.run for line in judged})
    # Per run, the verdicts of the cases that were judged in it, by case number and check.
    by_run = {
        run: {line.number: line.verdicts for line in judged if line.run == run and line.verdicts is not None}
        for run in runs
    }
    first = by_run[runs[0]]
    judged_first = [item for item in cases if item.number in first]
    not_judged = [item.number for item in cases if item.number not in first]
    stable_cases = [item for item in cases if all(item.number in by_run[run] for run in runs)]
    lines = [
        f"# {title}",
        "",
        f"Cases: {len(cases)}; judged in the first run: {len(judged_first)}; not judged: "
        f"{', '.join(not_judged) or 'none'}. Runs: {len(runs)}.",
        "",
    ]
    lines += ["## Agreement with the labels (first run)", ""]
    lines += [
        "| Check | n | label no | judge no | both no | missed | false alarm | recall on no | precision on no "
        "| equal labels | kappa | 95 % interval | resamples without a value |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    disagreements = []
    for dimension in rubric.dimensions:
        reference = [labels[item.number][dimension.id] for item in judged_first]
        verdicts = [first[item.number][dimension.id].verdict for item in judged_first]
        counts = confusion(reference, verdicts)
        estimate = kappa_estimate(reference, verdicts)
        kappa = "-" if estimate is None else f"{estimate.kappa:.2f}"
        span = estimate.interval if estimate is not None else None
        interval = "-" if span is None else f"{span.low:.2f} to {span.high:.2f}"
        undefined = "-" if estimate is None else f"{estimate.undefined_share:.0%}"
        equal = (counts.both_no + counts.both_yes) / counts.n if counts.n else None
        lines.append(
            f"| {dimension.id} | {counts.n} | {counts.both_no + counts.missed} | {counts.both_no + counts.false_alarm} "
            f"| {counts.both_no} | {counts.missed} | {counts.false_alarm} | {_number(counts.recall_no)} "
            f"| {_number(counts.precision_no)} | {_number(equal)} | {kappa} | {interval} | {undefined} |"
        )
        for item, ref, jud in zip(judged_first, reference, verdicts, strict=True):
            if ref != jud:
                disagreements.append((item, dimension.id, ref, jud))
    lines += ["", "## Verdicts that stayed the same in every run", ""]
    if len(runs) < 2:
        lines.append("One run: whether a verdict stays the same was not measured.")
    else:
        lines += ["| Check | cases | same in every run | share | 95 % interval |", "|---|---|---|---|---|"]
    for dimension in rubric.dimensions:
        if not stable_cases or len(runs) < 2:
            continue
        per_run = [[by_run[run][item.number][dimension.id].verdict for item in stable_cases] for run in runs]
        same = same_in_every_run(per_run)
        stable = share_interval(same, len(stable_cases))
        lines.append(
            f"| {dimension.id} | {len(stable_cases)} | {same} | {same / len(stable_cases):.2f} "
            f"| {stable.low:.2f} to {stable.high:.2f} |"
        )
    families = sorted({item.family for item in cases})
    lines += [
        "",
        "## Equal labels per family (first run)",
        "",
        "| Family | cases | " + " | ".join(d.id for d in rubric.dimensions) + " |",
        "|---|---|" + "---|" * len(rubric.dimensions),
    ]
    for family in families:
        members = [item for item in judged_first if item.family == family]
        cells = []
        for dimension in rubric.dimensions:
            same_label = [
                item
                for item in members
                if labels[item.number][dimension.id] == first[item.number][dimension.id].verdict
            ]
            cells.append(f"{len(same_label)} of {len(members)}")
        lines.append(f"| {family} | {len(members)} | " + " | ".join(cells) + " |")
    lines += ["", "## Disagreements, one by one", ""]
    for item, check, ref, jud in disagreements:
        said = f"label {'yes' if ref else 'no'}, judge {'yes' if jud else 'no'}"
        lines += [
            f"- **{item.number}** ({item.family}), {check}: {said}.",
            f"  - judge: {first[item.number][check].reasoning}",
            f"  - labeller's note: {notes.get(item.number) or '-'}",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    """Judge one part of the set named on the command line and write the judged lines and the agreement report."""
    parser = argparse.ArgumentParser(description="Judge a labelled set of explanations and report the agreement.")
    parser.add_argument(
        "set_folder", type=Path, help="the folder of the built set, with key.jsonl and the labels table"
    )
    parser.add_argument("--part", choices=["tuning", "reported"], required=True, help="the part of the set to judge")
    parser.add_argument("--rubric", type=Path, required=True, help="the rubric the labels were made by")
    parser.add_argument("--runs", type=int, default=_RUNS, help="how many times every case is judged")
    arguments = parser.parse_args()
    settings = HarnessSettings()
    stack = load_stack_settings(settings.stack_env_file)
    rubric = load_rubric(arguments.rubric)
    folder: Path = arguments.set_folder
    part: Part = arguments.part
    everything = read_set(folder)
    try:
        labels, notes = load_labels(
            folder / f"labels_{rubric.version}.csv", rubric, [item.number for item in everything]
        )
    except LabelsRefused as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    cases = [item for item in everything if item.part == part]
    proxy_url = f"http://{settings.db_host}:{stack.eval_proxy_published_port}"
    judged = judge_set(cases, rubric, folder.name, settings.judge_model, proxy_url, arguments.runs)
    failed = [line for line in judged if line.verdicts is None]
    if len(failed) == len(judged):
        # Nothing is written: an earlier report of this part would be replaced by an empty one.
        print(
            f"refused: no case was judged ({failed[0].failed}); is the proxy recording, or replaying from the folder "
            "these calls were recorded into?",
            file=sys.stderr,
        )
        return 2
    slug = settings.judge_model.replace("/", "_")
    (folder / f"judged_{rubric.version}_{slug}_{part}.jsonl").write_text(
        "\n".join(line.model_dump_json() for line in judged) + "\n", encoding="utf-8", newline="\n"
    )
    which: Literal["tuning", "reported"] = part
    title = f"Agreement of {settings.judge_model} with the labels: {folder.name}, {which} part, rubric {rubric.version}"
    report = folder / f"agreement_{rubric.version}_{slug}_{part}.md"
    report.write_text(agreement_report(rubric, cases, labels, notes, judged, title), encoding="utf-8", newline="\n")
    print(f"report written to {report}")
    if part == "reported":
        # Imported here: the record module is built on this one.
        from evalharness.judge.record import build_record

        ids = {line.request_id for line in judged}
        # Another judge model run on the same set uses the same request ids, so the asked model is matched too.
        returned = [
            line.model_returned
            for line in read_ledger(settings.proxy_ledger_file)
            if line.request_id in ids
            and line.model_requested == settings.judge_model
            and line.model_returned is not None
        ]
        record = build_record(
            rubric,
            cases,
            labels,
            judged,
            judge_model=settings.judge_model,
            models_returned=returned,
            set_version=folder.name,
            part=part,
            labels_file=folder / f"labels_{rubric.version}.csv",
        )
        record_file = _RECORDS / f"{rubric.version}__{slug}.json"
        record_file.parent.mkdir(exist_ok=True)
        record_file.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"judge record written to {record_file}")
    if failed:
        print(f"{len(failed)} of {len(judged)} judge calls failed; the report names the cases", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
