"""Tests of the runs of the relations on a judged verdict: what the judge is asked, what is compared, and when a
run refuses to write."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from evalharness.datasets.question_bank import BankQuestion
from evalharness.judge import form_relations
from evalharness.judge.explanation import JudgeCase, JudgeFailed, Verdict
from evalharness.judge.form_relations import (
    KEY_NAMED,
    Draw,
    Judged,
    OrderDefinition,
    RunRefused,
    bank_differences,
    chosen_questions,
    judge_option_order,
    judge_whitespace,
    outcomes_of,
)
from evalharness.judge.record import CheckAgreement, JudgeRecord
from evalharness.judge.rubric import Dimension, Rubric
from evalharness.proxy.ledger import LedgerLine
from evalharness.settings import HarnessSettings

RUBRIC = Rubric(
    version="test_v1",
    instructions="Check the explanation.",
    dimensions=(Dimension(id="first", question="Is the first thing right?", yes="It is.", no="It is not."),),
)
CASE = JudgeCase(
    stem="Which lamp?", options={"a": "Red", "b": "Mercury"}, keys=("b",), selected=("a",), passages=("P",),
    explanation="Option b is right.\nOption a is not.",
)  # fmt: skip
RECORD = JudgeRecord(
    judge_model="anthropic/judge", models_returned=("judge-1",), rubric_version="test_v1", fingerprint="f" * 64,
    set_version="set_v1", part="reported", labels_sha256="a" * 64, cases=5, not_judged=(), runs=1,
    checks=(
        CheckAgreement(
            check="first", n=5, label_no=2, judge_no=2, both_no=2, missed=0, false_alarm=0, kappa=1.0,
            kappa_low=None, kappa_high=None, same_in_every_run=None, judged_in_every_run=5,
        ),
    ),
)  # fmt: skip


class _Judge:
    """Stands in for the judge model: remembers every call and answers yes, or fails for chosen request ids."""

    def __init__(self, failing: tuple[str, ...] = ()) -> None:
        """Keep the request ids whose calls fail."""
        self.calls: list[tuple[str, JudgeCase]] = []
        self._failing = failing

    def __call__(
        self, rubric: Rubric, case: JudgeCase, *, model: str, proxy_url: str, request_id: str
    ) -> dict[str, Verdict]:
        """Remember the call; answer yes to the one check, or raise the judge's own failure."""
        self.calls.append((request_id, case))
        if request_id in self._failing:
            raise JudgeFailed(request_id, "RateLimitError")
        return {"first": Verdict(reasoning="because", verdict=True)}


def _line(case: str, arm: str, verdict: bool | None, request_id: str | None = None) -> Judged:
    """Build one judged line: a verdict on the one check, or a failed call when ``verdict`` is None."""
    verdicts = None if verdict is None else {"first": Verdict(reasoning="because", verdict=verdict)}
    failed = "RateLimitError" if verdict is None else None
    return Judged(
        case=case, arm=arm,  # type: ignore[arg-type]
        request_id=request_id or f"id-{case}-{arm}", verdicts=verdicts, rules={}, failed=failed,
    )  # fmt: skip


STARTED = datetime(2026, 11, 29, 12, tzinfo=UTC)


def _ledger(path: Path, lines: list[tuple[str, str, str]], day: int = 29) -> Path:
    """Add paid judge calls given as (request id, model asked, model returned) to a ledger, made at 13:00 of
    ``day`` in November 2026: on the 29th after the start of the run under test, on the 28th before it."""
    written = [
        LedgerLine(
            at=datetime(2026, 11, day, 13, tzinfo=UTC), request_id=request_id, key="k", source="upstream", status=200,
            model_requested=asked, model_returned=returned, input_tokens=1, cached_tokens=0, output_tokens=1,
            reasoning_tokens=0, latency_ms=1.0, cost_usd=0.25, error=None,
        ).model_dump_json()
        for request_id, asked, returned in lines
    ]  # fmt: skip
    with path.open("a", encoding="utf-8") as file:
        file.writelines(line + "\n" for line in written)
    return path


@pytest.mark.covers("US-022", "AC-7")
def test_the_whitespace_run_judges_each_case_as_it_is_twice_and_once_respaced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs the whitespace relation on one case with a stand-in for the judge model that remembers its calls.

    What it checks: three calls; the first two get the explanation unchanged, under the plain request id of the
    agreement run and under the same id marked as the second repetition; the third gets other text with the same
    words.
    What it tells: a pass means the control is a second answer of the judge of its own, and the first two calls
    are answered by the recordings of the agreement runs. A failure points to the request ids or to which text
    goes to which call.
    Why it is worth having: without the repetition mark the proxy replays the first answer as the control, the
    control never changes, and every plain variation of the judge is then counted against the relation.
    """
    judge = _Judge()
    monkeypatch.setattr(form_relations, "judge_explanation", judge)

    lines = judge_whitespace({"E01": CASE}, RUBRIC, "set_v1", "anthropic/judge", "http://proxy")

    ids = [request_id for request_id, _ in judge.calls]
    assert ids[:2] == ["evalharness-judge-set_v1-test_v1-E01", "evalharness-judge-set_v1-test_v1-E01.rep2"], (
        f"the first two calls do not reuse the agreement runs' ids: {ids}"
    )
    texts = [case.explanation for _, case in judge.calls]
    assert texts[0] == texts[1] == CASE.explanation, "the base or the control was not judged as it is"
    assert texts[2] != CASE.explanation and texts[2].split() == CASE.explanation.split(), (
        f"the third call did not get the same words with other whitespace: {texts[2]!r}"
    )
    assert [line.arm for line in lines] == ["base", "control", "transformed"], "the lines name the wrong results"


@pytest.mark.covers("US-022", "AC-2", "AC-7")
def test_an_explanation_the_app_did_not_give_is_not_judged_and_the_key_rule_reads_the_moved_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Judges one question of the option order run: explained as it is, not explained in the repeat (the app
    declined), and explained after the move, where the correct text sits under "a" and the explanation says so.

    What it checks: the judge is called twice, never for the missing explanation, whose line carries the app's
    reason; the rule "names every correct option" is yes for the first explanation by the key b and yes for the
    moved one by the key a; the outcome of the question has no control result.
    What it tells: a pass means a declined explanation is an incomplete case, and the moved explanation is checked
    against the moved key: the same answer by content. A failure points to how the explanations reach the judge
    and the exact rule.
    Why it is worth having: checked against the old key, every correct moved explanation would fail the rule and
    the relation would always look violated.
    """
    judge = _Judge()
    monkeypatch.setattr(form_relations, "judge_explanation", judge)
    moved = CASE.model_copy(
        update={"options": {"a": "Mercury", "b": "Red"}, "keys": ("a",), "selected": ("b",), "explanation": "Option a."}
    )
    explained: dict[tuple[str, form_relations.ArmName], JudgeCase | str] = {
        ("Q-1", "base"): CASE,
        ("Q-1", "control"): "the explanation of Q-1 declines: no_evidence",
        ("Q-1", "transformed"): moved,
    }

    lines = judge_option_order(explained, RUBRIC, "order_v1", "anthropic/judge", "http://proxy")

    assert len(judge.calls) == 2, f"the judge was called {len(judge.calls)} times for two explanations"
    assert lines[1].verdicts is None and "declines" in (lines[1].failed or ""), f"the missing one: {lines[1]}"
    rules = [line.rules.get(KEY_NAMED) for line in lines]
    assert rules == [True, None, True], f"the key rule did not follow the key of each explanation: {rules}"
    [outcome] = outcomes_of(lines)
    assert outcome.control is None and outcome.transformed == {"first": True, KEY_NAMED: True}, f"{outcome}"


@pytest.mark.covers("US-022", "AC-7")
def test_the_stored_bank_is_compared_by_option_texts_in_their_order_and_by_the_key() -> None:
    """Compares the stored questions of a course with four expected bank lines: one stored as expected (its key in
    another order), one with two option texts swapped, one missing, one with the right options under another key.

    What it checks: the swapped one, the missing one and the one with the other key are named, the first is not.
    What it tells: a pass means the run's proof "the app holds the moved bank" and "the bank is back" fails when
    one question is in the other state. A failure points to the comparison.
    Why it is worth having: if the proof passed on an unmoved bank, the run would compare the app with itself and
    report that the relation holds; if it passed on a bank not put back, later runs would use moved questions.
    """
    two = [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}]
    expected = {
        "Q-1": {"options": [*two, {"id": "c", "text": "C"}], "keys": ["a", "c"]},
        "Q-2": {"options": two, "keys": ["a"]},
        "Q-3": {"options": two, "keys": ["b"]},
        "Q-4": {"options": two, "keys": ["b"]},
    }  # fmt: skip
    stored = {
        "Q-1": ((("a", "A"), ("b", "B"), ("c", "C")), ("c", "a")),
        "Q-2": ((("a", "B"), ("b", "A")), ("a",)),
        "Q-4": ((("a", "A"), ("b", "B")), ("a",)),
    }

    assert bank_differences(stored, expected) == ["Q-2", "Q-3", "Q-4"], "the comparison names the wrong questions"


@pytest.mark.covers("US-022", "AC-7")
def test_the_questions_are_drawn_by_their_number_of_correct_options() -> None:
    """Draws from a bank of three questions with one correct option and two with two: two of the first kind and one
    of the second; then asks for three of the second kind.

    What it checks: the first two drawn questions have one correct option, the third has two, and none is drawn
    twice; asking for more than the bank has is refused.
    What it tells: a pass means the run is made on the mix of questions its definition file names, and a bank too
    small for it stops the run before any paid call. A failure points to the drawing.
    Why it is worth having: questions with two correct options are few (9 of 186 in the first course) and are where
    a key was already lost once; a draw that ignores the kind would report the relation without them.
    """
    one = {
        f"Q-{n}": BankQuestion(item_id=f"Q-{n}", option_ids=("a", "b"), keys=frozenset({"a"}), objective_id="LO-1")
        for n in (1, 2, 3)
    }
    two = {
        f"T-{n}": BankQuestion(
            item_id=f"T-{n}", option_ids=("a", "b", "c"), keys=frozenset({"a", "b"}), objective_id="LO-1"
        )
        for n in (1, 2)
    }
    bank = {**one, **two}

    def definition(of_two: int) -> OrderDefinition:
        """Build a definition that asks for two questions with one correct option and ``of_two`` with two."""
        return OrderDefinition(
            version="order_v1", course_id="course", rubric=Path("r.toml"), seed=1,
            questions=(Draw(correct_options=1, count=2), Draw(correct_options=2, count=of_two)),
        )  # fmt: skip

    chosen = chosen_questions(definition(1), bank)

    kinds = [len(bank[item_id].keys) for item_id in chosen]
    assert kinds == [1, 1, 2] and len(set(chosen)) == 3, f"the wrong questions were drawn: {chosen}"
    with pytest.raises(RunRefused):
        chosen_questions(definition(3), bank)


@pytest.mark.covers("US-022", "AC-2", "AC-6")
def test_a_run_in_which_nothing_was_judged_writes_nothing(tmp_path: Path) -> None:
    """Finishes a run whose three judge calls all failed, into a folder that holds an earlier report.

    What it checks: the run is refused and the earlier report is still there, unchanged.
    What it tells: a pass means a proxy that replays from the wrong folder cannot replace a result by an empty
    one. A failure points to the order of the check and the writing.
    Why it is worth having: this happened once with the agreement report: every call missed and both reported
    outputs were overwritten.
    """
    earlier = tmp_path / "whitespace_report.md"
    earlier.write_text("earlier", encoding="utf-8")
    lines = [_line("E01", arm, None) for arm in ("base", "control", "transformed")]
    settings = HarnessSettings(proxy_ledger_file=_ledger(tmp_path / "ledger.jsonl", []), judge_model="anthropic/judge")

    with pytest.raises(RunRefused):
        form_relations._finish("whitespace", "set_v1", ["first"], lines, RECORD, settings, tmp_path, None, STARTED)

    assert earlier.read_text(encoding="utf-8") == "earlier", "the earlier report was replaced"


@pytest.mark.covers("US-022", "AC-6")
@pytest.mark.parametrize(("returned", "code"), [("judge-1", 0), ("judge-2", 1)])
def test_a_run_answered_by_another_model_than_the_checked_one_ends_with_an_error(
    returned: str, code: int, tmp_path: Path
) -> None:
    """Finishes a run of one case whose three judge calls are in the ledger as answered by the model of the judge
    record, or by another one; the ledger also holds a call of another judge model under the same request id,
    and a paid call of the day before under the same request id, answered by an older model.

    What it checks: the run ends with 0 for the recorded model and with 1 for the other; its record names the
    returned model once, without the other judge's or yesterday's, and counts the cost of its own three calls
    only.
    What it tells: a pass means a provider that starts answering a model name with a new snapshot is noticed by
    the next judged run. A failure points to how ledger lines are matched or compared with the record.
    Why it is worth having: the agreement was measured with one snapshot; verdicts of another one would be read
    with a kappa that does not describe them, and nothing else in the run shows the change.
    """
    lines = [_line("E01", arm, True, f"id-{arm}") for arm in ("base", "control", "transformed")]
    calls = [(f"id-{arm}", "anthropic/judge", returned) for arm in ("base", "control", "transformed")]
    ledger = _ledger(tmp_path / "ledger.jsonl", [("id-base", "anthropic/judge", "judge-0")], day=28)
    _ledger(ledger, [*calls, ("id-base", "anthropic/other", "other-1")])
    settings = HarnessSettings(proxy_ledger_file=ledger, judge_model="anthropic/judge")
    out = tmp_path / "out"

    exit_code = form_relations._finish("whitespace", "set_v1", ["first"], lines, RECORD, settings, out, None, STARTED)

    assert exit_code == code, f"a run answered by {returned} ended with {exit_code}"
    run = form_relations.RelationRun.model_validate_json((out / "whitespace_run.json").read_text(encoding="utf-8"))
    assert run.judge.models_returned == (returned,), f"the record names {run.judge.models_returned}"
    assert run.paid_usd == pytest.approx(0.75), f"the cost counts other calls: {run.paid_usd}"
