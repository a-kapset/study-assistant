"""Builds the set of explanations the judge model is checked on, and the sheet a human labels it from.

The set is composed on purpose (its definition file names the groups): explanations of the app as it is, and
explanations of the app with one defect planted in its code. A defect is a patch, applied the way the mutant runs
apply one: on a copy of the commit the app's image was built from, mounted over the image, with the app restored
afterwards. The labelling sheet shows the cases in a shuffled order under plain numbers, so the person who labels
cannot tell a planted explanation from a real one; which number belongs to which group stays in the key file.

Usage, from evaluation-harness/, on a stack whose LLM proxy records:
    python -m evalharness.judge.explanation_set datasets/<course>/explanation_set_v1.toml
"""

import argparse
import csv
import random
import sys
import tempfile
import tomllib
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import httpx2
import yaml
from pydantic import BaseModel, ConfigDict, Field

from evalharness.datasets.question_bank import BankQuestion, read_question_bank
from evalharness.exam_client import ExamClient
from evalharness.judge.cases import NotExplained, explained_case, first_wrong_selection
from evalharness.judge.explanation import JudgeCase
from evalharness.judge.rubric import Rubric, load_rubric
from evalharness.mutation.source import PreparedPatch, prepare_patch
from evalharness.mutation.stack import ComposeStack
from evalharness.settings import HarnessSettings, load_stack_settings

# Longest wait for one explanation of the app; a new one calls the app's model.
_EXPLAIN_TIMEOUT_S = 120.0
_OUT_ROOT = Path("runs/judge")
type Part = Literal["tuning", "reported"]


class Group(BaseModel):
    """A group of the set: how many explanations, of questions with how many correct options, from which app."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    family: str
    # The defect planted in the app's code for this group; None for the app as it is.
    patch: Path | None = None
    correct_options: int = Field(ge=1)
    count: int = Field(ge=1)


class SetDefinition(BaseModel):
    """What a set is made of, written before it is built."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: str
    course_id: str
    rubric: Path
    seed: int
    groups: tuple[Group, ...]


class SetCase(BaseModel):
    """One explanation of the set with its place in it: the line of the key file."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    # The name the labelling sheet shows; it says nothing about the group.
    number: str
    family: str
    item_id: str
    # "tuning": the judge's message may be improved on it. "reported": agreement is reported on it alone.
    part: Part
    case: JudgeCase


class SetRefused(Exception):
    """The set cannot be built; the message says why."""


def question_pools(bank: Mapping[str, BankQuestion], seed: int) -> dict[int, deque[str]]:
    """Return the ids of the bank's questions by their number of correct options, each list in an order fixed by
    ``seed``.

    Every group draws its questions from the front of its list, so a question is used once in the whole set, and
    a question the app could not explain is replaced by the next one.
    """
    pools: dict[int, list[str]] = {}
    for item_id in sorted(bank):
        pools.setdefault(len(bank[item_id].keys), []).append(item_id)
    rng = random.Random(seed)
    for ids in pools.values():
        rng.shuffle(ids)
    return {count: deque(ids) for count, ids in pools.items()}


def blind_cases(built: Sequence[tuple[str, str, JudgeCase]], seed: int) -> list[SetCase]:
    """Return the built (family, question id, case) triples as the set: shuffled, numbered, split into two parts.

    The order and so the numbers depend on ``seed`` alone, not on the order the groups were built in. Within each
    family the cases go to the reported and the tuning part in turn, so both parts hold every family; a family of
    an odd size gives its extra case to the reported part.
    """
    order = list(built)
    random.Random(seed).shuffle(order)
    seen: dict[str, int] = {}
    cases = []
    for index, (family, item_id, case) in enumerate(order, start=1):
        position = seen.get(family, 0)
        seen[family] = position + 1
        part: Part = "reported" if position % 2 == 0 else "tuning"
        cases.append(SetCase(number=f"E{index:02d}", family=family, item_id=item_id, part=part, case=case))
    return cases


def labelling_sheet(rubric: Rubric, cases: Sequence[SetCase]) -> str:
    """Return the sheet a human labels from: the rubric's checks, then every case under its number.

    A case shows what the judge model is shown and nothing else: no family, no question id, no part.
    """
    lines = [f"# Labelling sheet, rubric {rubric.version}", ""]
    lines += [f"Answer every check for every explanation with yes or no in labels_{rubric.version}.csv.", ""]
    for dimension in rubric.dimensions:
        lines += [f"**{dimension.id}** - {dimension.question}", f"- yes: {dimension.yes}", f"- no: {dimension.no}", ""]
    for item in cases:
        case = item.case
        lines += [f"## {item.number}", "", f"**Question.** {case.stem}", ""]
        lines += [f"- {option_id}) {text}" for option_id, text in case.options.items()]
        lines += ["", f"**Correct options:** {', '.join(case.keys)}"]
        lines += [f"**The learner chose:** {', '.join(case.selected)}", "", "**Passages shown to the assistant**", ""]
        for number, passage in enumerate(case.passages, start=1):
            lines += [f"> [{number}] " + passage.replace("\n", "\n> "), ""]
        lines += ["**Explanation**", "", case.explanation, ""]
    return "\n".join(lines)


def write_set(folder: Path, rubric: Rubric, cases: Sequence[SetCase]) -> None:
    """Write the key file, the labelling sheet and the empty labels table into the new folder ``folder``."""
    folder.mkdir(parents=True)
    key_lines = [item.model_dump_json() for item in cases]
    (folder / "key.jsonl").write_text("\n".join(key_lines) + "\n", encoding="utf-8", newline="\n")
    write_labelling_files(folder, rubric, cases)


def read_set(folder: Path) -> list[SetCase]:
    """Read the cases of a built set from its key file, in the order of the labelling sheet."""
    lines = (folder / "key.jsonl").read_text(encoding="utf-8").splitlines()
    return [SetCase.model_validate_json(line) for line in lines]


def write_labelling_files(folder: Path, rubric: Rubric, cases: Sequence[SetCase]) -> tuple[Path, Path]:
    """Write the labelling sheet and the empty labels table of ``rubric`` into ``folder`` and return their paths.

    Both files carry the rubric's version in their names: labels answer the checks of one version of the rubric,
    so a new version gets its own sheet and its own table next to the old ones. Refused when the table of this
    version exists, so labels are never overwritten by an empty table.
    """
    sheet = folder / f"sheet_{rubric.version}.md"
    table = folder / f"labels_{rubric.version}.csv"
    if table.exists():
        raise SetRefused(f"{table} exists; its labels would be lost")
    sheet.write_text(labelling_sheet(rubric, cases), encoding="utf-8", newline="\n")
    with table.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["number", *(dimension.id for dimension in rubric.dimensions), "note"])
        writer.writerows([item.number] for item in cases)
    return sheet, table


def _bank_of(settings: HarnessSettings, course_id: str) -> dict[str, BankQuestion]:
    """Read the question bank of the stack's local course from its sources folder."""
    stack = load_stack_settings(settings.stack_env_file)
    if stack.local_course_id != course_id:
        raise SetRefused(f"the stack's local course is {stack.local_course_id!r}, the set is of {course_id!r}")
    root = settings.stack_env_file.resolve().parent
    manifest = yaml.safe_load((root / "courses" / course_id / "course.yaml").read_text(encoding="utf-8"))
    bank: dict[str, BankQuestion] = {}
    for source in manifest["sources"]:
        if source["role"] == "question_bank":
            bank.update(read_question_bank(root / stack.local_course_sources / source["file"]))
    return bank


def _build_group(
    group: Group, pool: deque[str], client: ExamClient, course_id: str, bank: Mapping[str, BankQuestion]
) -> list[tuple[str, str, JudgeCase]]:
    """Ask the running app for the group's explanations, one new learner per question, removed afterwards.

    A question the app does not explain (it declines, or fails) is skipped and said so; the next question of the
    pool takes its place. A pool that runs out stops the build: the set would be smaller than written.
    """
    built: list[tuple[str, str, JudgeCase]] = []
    while len(built) < group.count:
        if not pool:
            raise SetRefused(f"no question with {group.correct_options} correct options is left for {group.family}")
        item_id = pool.popleft()
        learner = client.register_learner()
        try:
            selected = first_wrong_selection(bank[item_id])
            case = explained_case(client, learner, course_id, bank, item_id, selected, _EXPLAIN_TIMEOUT_S)
        except NotExplained as skipped:
            print(f"  {group.family}: {item_id} skipped: {skipped}", flush=True)
            continue
        finally:
            client.remove_learner(learner)
        built.append((group.family, item_id, case))
        print(f"  {group.family}: {item_id} explained ({len(built)} of {group.count})", flush=True)
    return built


def _plant(stack: ComposeStack, prepared: PreparedPatch | None) -> None:
    """Start the app again with the patch's files mounted, or as it is, and prove which code it runs.

    The proof is the hash of every patched file read inside the app's container: the changed one after a patch
    is planted, the original one after the app is restored.
    """
    stack.recreate_app({}, prepared.override if prepared is not None else None)
    if prepared is None:
        return
    for file in prepared.files:
        running = stack.file_sha256(file.container_path)
        if running != file.patched_sha256:
            raise SetRefused(f"the app does not run the patched {file.container_path}: {running}")


def build(definition_file: Path, settings: HarnessSettings) -> Path:
    """Build the set ``definition_file`` describes on the running stack and return its folder.

    Refused when the folder of this version exists: its labels belong to the explanations already in it. The app
    is restored to its own code after every planted group, also when the build fails.
    """
    definition = SetDefinition.model_validate(tomllib.loads(definition_file.read_text(encoding="utf-8")))
    folder = _OUT_ROOT / definition.version
    if folder.exists():
        raise SetRefused(f"{folder} exists; a set with labels is never built again, write a new version")
    rubric = load_rubric(definition.rubric)
    bank = _bank_of(settings, definition.course_id)
    pools = question_pools(bank, definition.seed)
    base_url = str(settings.sut_base_url)
    config = httpx2.get(f"{base_url}v1/config", timeout=settings.request_timeout_s).json()
    stack = ComposeStack.discover(settings.stack_env_file, str(config["settings"].get("git_commit", "")))
    repo = settings.stack_env_file.resolve().parent
    admin_key = load_stack_settings(settings.stack_env_file).admin_api_key.get_secret_value()
    built: list[tuple[str, str, JudgeCase]] = []
    with tempfile.TemporaryDirectory(prefix="evalharness_set_") as scratch:
        for number, group in enumerate(definition.groups):
            print(f"{group.family} ({group.correct_options} correct, {group.count} explanations)", flush=True)
            prepared = None
            if group.patch is not None:
                prepared = prepare_patch(group.patch, stack.git_commit, repo, Path(scratch) / str(number))
            pool = pools.get(group.correct_options, deque())
            try:
                _plant(stack, prepared)
                with ExamClient(settings, admin_key) as client:
                    built += _build_group(group, pool, client, definition.course_id, bank)
            finally:
                if prepared is not None:
                    stack.recreate_app({})
    write_set(folder, rubric, blind_cases(built, definition.seed))
    return folder


def main() -> int:
    """Build the set named on the command line; print where it is, or why it was refused."""
    parser = argparse.ArgumentParser(description="Build the set of explanations the judge model is checked on.")
    parser.add_argument("definition", type=Path, nargs="?", help="the set's definition file, to build the set")
    parser.add_argument(
        "--relabel", type=Path, metavar="SET_FOLDER", help="a built set to write new labelling files for"
    )
    parser.add_argument("--rubric", type=Path, help="with --relabel: the new version of the rubric")
    arguments = parser.parse_args()
    try:
        if arguments.relabel is not None:
            if arguments.rubric is None:
                parser.error("--relabel needs --rubric")
            sheet, table = write_labelling_files(
                arguments.relabel, load_rubric(arguments.rubric), read_set(arguments.relabel)
            )
            print(f"label from {sheet} into {table}")
            return 0
        if arguments.definition is None:
            parser.error("name a definition file, or use --relabel")
        folder = build(arguments.definition, HarnessSettings())
    except SetRefused as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    print(f"set written to {folder}: label from the sheet into the labels table; key.jsonl holds the groups")
    return 0


if __name__ == "__main__":
    sys.exit(main())
