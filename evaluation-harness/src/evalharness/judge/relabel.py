"""A second labelling of a few cases of a labelled set, and how far it agrees with the first one.

The judge model is compared with human labels, so the labels are taken as the truth. A person does not label the
same case the same way every time, least of all a borderline one. Labelling some cases again, blind, shows how far
the labels agree with themselves: where they do, a disagreement of the judge is the judge's; where they do not,
the judge cannot be expected to agree with them better than they agree with themselves.

``draw`` picks cases per family by a seed, shuffles them and gives them new numbers, so the sheet shows neither the
family of a case nor the number it had at the first labelling. ``compare`` reads the filled table and reports, per
check of the rubric, in how many cases both labellings agree.

Usage, from evaluation-harness/:
    python -m evalharness.judge.relabel draw runs/judge/<set> --rubric rubrics/<rubric>.toml --seed 1 real=3 planted=2
    python -m evalharness.judge.relabel compare runs/judge/<set> --rubric rubrics/<rubric>.toml
"""

import argparse
import csv
import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from evalharness.judge.agreement import Labels, LabelsRefused, load_labels
from evalharness.judge.explanation_set import SetCase, SetRefused, labelling_sheet, read_set
from evalharness.judge.rubric import Rubric, load_rubric
from evalharness.stats.agreement import confusion, kappa_estimate
from evalharness.stats.intervals import share_interval

_FOLDER = "relabel"


class Redrawn(BaseModel):
    """A case of the second labelling: its new number and the case it is."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    # The number on the second sheet.
    number: str
    # The number the case had at the first labelling, and its family: kept in the key file only.
    first_number: str
    family: str


def draw(cases: Sequence[SetCase], counts: Mapping[str, int], seed: int) -> list[tuple[Redrawn, SetCase]]:
    """Pick ``counts[family]`` cases of every named family by ``seed`` and return them shuffled under new numbers
    R01, R02, ..., each with the case as the sheet shows it.

    Refused when a family has fewer cases than asked: the second labelling would be smaller than written.
    """
    rng = random.Random(seed)
    chosen: list[SetCase] = []
    for family, count in counts.items():
        members = sorted((item for item in cases if item.family == family), key=lambda item: item.number)
        if len(members) < count:
            raise SetRefused(f"the set holds {len(members)} cases of {family!r}, {count} were asked for")
        chosen += rng.sample(members, count)
    rng.shuffle(chosen)
    return [
        (
            Redrawn(number=f"R{index:02d}", first_number=item.number, family=item.family),
            item.model_copy(update={"number": f"R{index:02d}"}),
        )
        for index, item in enumerate(chosen, start=1)
    ]


def write_second_sheet(folder: Path, rubric: Rubric, drawn: Sequence[tuple[Redrawn, SetCase]]) -> Path:
    """Write the sheet, the empty labels table and the key file of a second labelling into a new folder inside the
    set's folder, and return it. Refused when it exists: its labels would be lost."""
    out = folder / _FOLDER
    if out.exists():
        raise SetRefused(f"{out} exists; its labels would be lost")
    out.mkdir()
    cases = [case for _, case in drawn]
    (out / f"sheet_{rubric.version}.md").write_text(labelling_sheet(rubric, cases), encoding="utf-8", newline="\n")
    with (out / f"labels_{rubric.version}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["number", *(dimension.id for dimension in rubric.dimensions), "note"])
        writer.writerows([case.number] for case in cases)
    key = {item.number: {"first_number": item.first_number, "family": item.family} for item, _ in drawn}
    (out / "key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out


def self_agreement_report(
    rubric: Rubric, first: Labels, second: Labels, first_number: Mapping[str, str], notes: Mapping[str, str]
) -> str:
    """Return the report of the second labelling against the first one, as Markdown.

    ``first_number`` maps every number of the second sheet to the number its case had at the first labelling; a
    case is compared with itself through it, never by its place in a table. Per check: in how many cases both
    labellings agree, with the interval of that share, the "no" of each labelling, and Cohen's kappa; then every
    case labelled differently, with the note of the second labelling.
    """
    numbers = sorted(first_number)
    lines = [
        f"# Second labelling against the first one, rubric {rubric.version}",
        "",
        f"Cases labelled twice: {len(numbers)}.",
        "",
        "| Check | n | same label | share | 95 % interval | first no | second no | both no | kappa | 95 % interval |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    differing = []
    for dimension in rubric.dimensions:
        before = [first[first_number[number]][dimension.id] for number in numbers]
        after = [second[number][dimension.id] for number in numbers]
        counts = confusion(before, after)
        same = counts.both_no + counts.both_yes
        share = share_interval(same, counts.n)
        estimate = kappa_estimate(before, after)
        kappa = "-" if estimate is None else f"{estimate.kappa:.2f}"
        span = estimate.interval if estimate is not None else None
        lines.append(
            f"| {dimension.id} | {counts.n} | {same} | {same / counts.n:.2f} | {share.low:.2f} to {share.high:.2f} "
            f"| {counts.both_no + counts.missed} | {counts.both_no + counts.false_alarm} | {counts.both_no} | {kappa} "
            f"| {'-' if span is None else f'{span.low:.2f} to {span.high:.2f}'} |"
        )
        differing += [
            (number, dimension.id, was, now)
            for number, was, now in zip(numbers, before, after, strict=True)
            if was != now
        ]
    whole = sum(
        all(first[first_number[number]][d.id] == second[number][d.id] for d in rubric.dimensions) for number in numbers
    )
    lines += ["", f"Cases with the same label on every check: {whole} of {len(numbers)}.", ""]
    lines += ["## Cases labelled differently", ""]
    for number, check, was, now in differing:
        said = f"first {'yes' if was else 'no'}, second {'yes' if now else 'no'}"
        lines.append(f"- **{number}** (first labelled as {first_number[number]}), {check}: {said}.")
        lines.append(f"  - note of the second labelling: {notes.get(number) or '-'}")
    return "\n".join(lines) + "\n"


def _counts(pairs: Sequence[str]) -> dict[str, int]:
    """Read "family=count" arguments into a mapping, in the order given."""
    counts = {}
    for pair in pairs:
        family, _, count = pair.partition("=")
        counts[family] = int(count)
    return counts


def main() -> int:
    """Draw a second labelling, or compare a filled one with the first; print where the result is, or why the
    command was refused."""
    parser = argparse.ArgumentParser(description="Label some cases of a set again and compare the two labellings.")
    parser.add_argument("command", choices=["draw", "compare"])
    parser.add_argument("set_folder", type=Path, help="the folder of the built set with its first labels")
    parser.add_argument("--rubric", type=Path, required=True, help="the rubric both labellings answer")
    parser.add_argument("--seed", type=int, help="draw: chooses the cases and their order")
    parser.add_argument("families", nargs="*", help="draw: family=count for every family to take cases from")
    arguments = parser.parse_args()
    rubric = load_rubric(arguments.rubric)
    folder: Path = arguments.set_folder
    cases = read_set(folder)
    try:
        if arguments.command == "draw":
            if arguments.seed is None or not arguments.families:
                parser.error("draw needs --seed and at least one family=count")
            out = write_second_sheet(folder, rubric, draw(cases, _counts(arguments.families), arguments.seed))
            print(f"label from {out / f'sheet_{rubric.version}.md'} into {out / f'labels_{rubric.version}.csv'}")
            return 0
        out = folder / _FOLDER
        key = json.loads((out / "key.json").read_text(encoding="utf-8"))
        first_number = {number: entry["first_number"] for number, entry in key.items()}
        first, _ = load_labels(folder / f"labels_{rubric.version}.csv", rubric, [item.number for item in cases])
        second, notes = load_labels(out / f"labels_{rubric.version}.csv", rubric, list(first_number))
    except (SetRefused, LabelsRefused) as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    report = out / f"self_agreement_{rubric.version}.md"
    report.write_text(self_agreement_report(rubric, first, second, first_number, notes), encoding="utf-8", newline="\n")
    print(f"report written to {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
