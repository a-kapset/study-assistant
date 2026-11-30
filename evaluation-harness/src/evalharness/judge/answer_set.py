"""Builds the set of answers the judge model is checked on, and the sheet a human labels it from.

The set is composed on purpose (its definition file names the groups): answers of the app as it is, answers of the
app with one defect planted in its code (a patch, applied as in the mutant runs), and answers of the app under
another setting. Almost every answer of the app as it is passes every check, so a set of those alone could not
show whether the judge finds a bad answer. The questions come from a Q&A set; a group takes either questions the
course answers or questions it does not. The labelling sheet hides the groups, as for explanations.

Usage, from evaluation-harness/, on a stack whose LLM proxy records:
    python -m evalharness.judge.answer_set datasets/<course>/answer_set_v1.toml
"""

import argparse
import random
import sys
import tempfile
import tomllib
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import httpx2
from pydantic import BaseModel, ConfigDict, Field

from evalharness.datasets.qa_set import QaCase, load_qa_set
from evalharness.judge.answer import AnswerCase
from evalharness.judge.explanation_set import SetRefused, blind_cases, plant, write_set
from evalharness.judge.rubric import load_rubric
from evalharness.mutation.source import prepare_patch
from evalharness.mutation.stack import ComposeStack
from evalharness.settings import HarnessSettings
from evalharness.transport import REQUEST_ID_HEADER

# Longest wait for one answer of the app; a new one calls the app's model.
_ASK_TIMEOUT_S = 120.0
_OUT_ROOT = Path("runs/judge")


class AnswerGroup(BaseModel):
    """A group of the set: how many answers, to which kind of question, from which app."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    family: str
    # The defect planted in the app's code for this group; None for the app's own code.
    patch: Path | None = None
    # Settings of the app changed for this group, as environment variables of the stack; empty for its own.
    settings: dict[str, str] = {}
    # True: questions the course answers. False: questions it does not answer.
    answerable: bool
    count: int = Field(ge=1)


class AnswerSetDefinition(BaseModel):
    """What a set of answers is made of, written before it is built."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: str
    course_id: str
    rubric: Path
    # The Q&A set the questions are drawn from.
    qa_file: Path
    seed: int
    groups: tuple[AnswerGroup, ...]


class NotAnswered(Exception):
    """The app gave no answer to judge: the search or the ask failed, found nothing, or the app declined."""


def question_pools(cases: Sequence[QaCase], seed: int) -> dict[bool, deque[QaCase]]:
    """Return the questions by whether the course answers them, each list in an order fixed by ``seed``.

    Every group draws from the front of its list, so a question is used once in the whole set, and a question the
    app did not answer is replaced by the next one.
    """
    pools: dict[bool, list[QaCase]] = {True: [], False: []}
    for case in sorted(cases, key=lambda case: case.id):
        pools[case.gold_section is not None].append(case)
    rng = random.Random(seed)
    for listed in pools.values():
        rng.shuffle(listed)
    return {answerable: deque(listed) for answerable, listed in pools.items()}


def answered_case(client: httpx2.Client, course_id: str, case: QaCase, request_id: str) -> AnswerCase:
    """Search and ask the question of ``case`` on the running app and return its answer as a case for the judge.

    The search runs with the app's own settings, as the app's answer step does, so its hits are the passages the
    answer was written from. ``request_id`` goes with the ask, so its model call is found in the proxy's ledger.
    """
    found = client.post("/v1/search", json={"course_id": course_id, "query": case.question})
    if found.status_code != 200:
        raise NotAnswered(f"the search failed: {found.status_code} {found.text[:200]}")
    passages = tuple(hit["text"] for hit in found.json()["hits"])
    if not passages:
        raise NotAnswered("the search found no passage close enough")
    asked = client.post(
        "/v1/ask",
        json={"course_id": course_id, "question": case.question},
        headers={REQUEST_ID_HEADER: request_id},
        timeout=_ASK_TIMEOUT_S,
    )
    if asked.status_code != 200:
        raise NotAnswered(f"the ask failed: {asked.status_code} {asked.text[:200]}")
    body = asked.json()
    if body["abstain_reason"] is not None:
        raise NotAnswered(f"the app declined: {body['abstain_reason']}")
    return AnswerCase(question=case.question, passages=passages, answer=body["answer"])


def _build_group(
    group: AnswerGroup, pool: deque[QaCase], client: httpx2.Client, definition: AnswerSetDefinition
) -> list[tuple[str, str, AnswerCase]]:
    """Ask the running app the group's questions until it has ``group.count`` answers.

    A question the app does not answer is skipped and said so; the next question of the pool takes its place. A
    pool that runs out stops the build: the set would be smaller than written.
    """
    built: list[tuple[str, str, AnswerCase]] = []
    while len(built) < group.count:
        if not pool:
            raise SetRefused(f"no question is left for {group.family}")
        case = pool.popleft()
        try:
            request_id = f"evalharness-answer-set-{definition.version}-{case.id}"
            answered = answered_case(client, definition.course_id, case, request_id)
        except NotAnswered as skipped:
            print(f"  {group.family}: {case.id} skipped: {skipped}", flush=True)
            continue
        built.append((group.family, case.id, answered))
        print(f"  {group.family}: {case.id} answered ({len(built)} of {group.count})", flush=True)
    return built


def build(definition_file: Path, settings: HarnessSettings) -> Path:
    """Build the set ``definition_file`` describes on the running stack and return its folder.

    Refused when the folder of this version exists: its labels belong to the answers already in it. A group with
    its own settings is refused when the app reports the same settings as before: the group would hold answers of
    the app as it is under the name of another family. The app is restored after every changed group, also when
    the build fails.
    """
    definition = AnswerSetDefinition.model_validate(tomllib.loads(definition_file.read_text(encoding="utf-8")))
    folder = _OUT_ROOT / definition.version
    if folder.exists():
        raise SetRefused(f"{folder} exists; a set with labels is never built again, write a new version")
    rubric = load_rubric(definition.rubric)
    qa = load_qa_set(definition.qa_file)
    if qa.course_id != definition.course_id:
        raise SetRefused(f"{definition.qa_file} is of the course {qa.course_id!r}, the set of {definition.course_id!r}")
    pools = question_pools(qa.cases, definition.seed)
    built: list[tuple[str, str, AnswerCase]] = []
    with (
        httpx2.Client(base_url=str(settings.sut_base_url), timeout=settings.request_timeout_s, trust_env=False) as app,
        tempfile.TemporaryDirectory(prefix="evalharness_set_") as scratch,
    ):
        own = app.get("/v1/config").json()["settings"]
        stack = ComposeStack.discover(settings.stack_env_file, str(own.get("git_commit", "")))
        repo = settings.stack_env_file.resolve().parent
        for number, group in enumerate(definition.groups):
            print(f"{group.family} ({group.count} answers)", flush=True)
            prepared = None
            if group.patch is not None:
                prepared = prepare_patch(group.patch, stack.git_commit, repo, Path(scratch) / str(number))
            changed = prepared is not None or bool(group.settings)
            try:
                if changed:
                    plant(stack, prepared, group.settings)
                if group.settings and app.get("/v1/config").json()["settings"] == own:
                    raise SetRefused(
                        f"{group.family}: the app reports its own settings, {group.settings} had no effect"
                    )
                built += _build_group(group, pools[group.answerable], app, definition)
            finally:
                if changed:
                    stack.recreate_app({})
    write_set(folder, rubric, blind_cases(built, definition.seed, prefix="A"))
    return folder


def main() -> int:
    """Build the set named on the command line; print where it is, or why it was refused."""
    parser = argparse.ArgumentParser(description="Build the set of answers the judge model is checked on.")
    parser.add_argument("definition", type=Path, help="the set's definition file")
    arguments = parser.parse_args()
    try:
        folder = build(arguments.definition, HarnessSettings())
    except SetRefused as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    print(f"set written to {folder}: label from the sheet into the labels table; key.jsonl holds the groups")
    return 0


if __name__ == "__main__":
    sys.exit(main())
