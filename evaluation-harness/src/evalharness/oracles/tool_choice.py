"""Which tools the tutor called for a message, compared with the tools the message is labelled to need.

The evidence is the trace of each request. Every message is sent several times and counts once: a needed tool counts
as called only when it was called in every repetition, and a tool that must not be called counts as called when it was
called in any of them. So a tutor that is right by luck is not counted as right.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from evalharness.datasets.tool_set import ToolCase
from evalharness.oracles.retrieval import is_relevant
from evalharness.oracles.tutor import GLOSSARY_TOOL, RETURNED_IDS, SEARCH_TOOL, TOOL_NAME, TOOL_SPAN
from evalharness.traces import Trace

TOOL_ORDER = "tool.order"
TOOL_STATUS = "tool.status"
_TOOLS = (SEARCH_TOOL, GLOSSARY_TOOL)

# A passage number written into the reply, where the learner cannot open it.
_NUMBER_IN_TEXT = re.compile(r"\[\d+\]")

# How a message stands to a tool: it must be called, may be called, or must not be called.
type Standing = Literal["needed", "allowed", "forbidden"]


@dataclass(frozen=True)
class ToolCall:
    """One tool call as the trace of its request holds it."""

    tool: str
    status: str
    returned_ids: tuple[str, ...]


@dataclass(frozen=True)
class Choice:
    """The choice for one message over all its repetitions."""

    # Needed tools that some repetition did not call; "any tool" when either tool would do and neither was called.
    skipped: tuple[str, ...]
    # Tools that some repetition called although they must not be called for this message.
    needless: tuple[str, ...]
    # Whether the repetitions did not all call the same tools.
    changed: bool

    @property
    def right(self) -> bool:
        """Whether every repetition called what was needed and nothing it must not call."""
        return not self.skipped and not self.needless


@dataclass(frozen=True)
class ToolRow:
    """One row of the matrix of a tool: the messages with one standing, by how many repetitions called the tool."""

    every: int
    some: int
    never: int

    @property
    def total(self) -> int:
        """The messages of the row."""
        return self.every + self.some + self.never


ANY_TOOL = "any tool"


def calls_of(trace: Trace) -> tuple[ToolCall, ...]:
    """Return the tool calls of a request in the order the model asked for them."""
    spans = sorted(trace.named(TOOL_SPAN), key=lambda span: int(cast(str, span.attributes[TOOL_ORDER])))
    return tuple(
        ToolCall(
            tool=cast(str, span.attributes[TOOL_NAME]),
            status=cast(str, span.attributes[TOOL_STATUS]),
            returned_ids=tuple(cast(list[str], span.attributes.get(RETURNED_IDS) or [])),
        )
        for span in spans
    )


def standing(case: ToolCase, tool: str) -> Standing:
    """Say whether ``tool`` must, may or must not be called for this message.

    With "either" each tool alone may be called; that at least one of them is called is checked by ``judge_choice``.
    A name that is not one of the tutor's tools, which the app records as "unknown", must never be called.
    """
    if tool not in _TOOLS:
        return "forbidden"
    if case.needs == "both" or case.needs == ("search" if tool == SEARCH_TOOL else "glossary"):
        return "needed"
    return "forbidden" if case.extra_call == "error" else "allowed"


def judge_choice(case: ToolCase, repetitions: Sequence[Sequence[ToolCall]]) -> Choice:
    """Judge the tool calls of all repetitions of one message against its label."""
    if not repetitions:
        raise ValueError(f"{case.id}: no repetition to judge")
    called = [frozenset(call.tool for call in calls) for calls in repetitions]
    skipped = [tool for tool in _TOOLS if standing(case, tool) == "needed" and any(tool not in c for c in called)]
    if case.needs == "either" and any(not c for c in called):
        skipped.append(ANY_TOOL)
    seen = sorted(frozenset().union(*called))
    return Choice(
        skipped=tuple(skipped),
        needless=tuple(tool for tool in seen if standing(case, tool) == "forbidden"),
        changed=len(set(called)) > 1,
    )


def tool_matrix(
    cases: Sequence[ToolCase], runs: Mapping[str, Sequence[Sequence[ToolCall]]], tool: str
) -> dict[Standing, ToolRow]:
    """Count the messages by what their label says about ``tool`` and by how many of their repetitions called it.

    ``runs`` maps a message id to the calls of each repetition; a message without an entry is left out.
    """
    counts: dict[Standing, list[int]] = {"needed": [0, 0, 0], "allowed": [0, 0, 0], "forbidden": [0, 0, 0]}
    for case in cases:
        if case.id not in runs:
            continue
        hits = [any(call.tool == tool for call in calls) for calls in runs[case.id]]
        counts[standing(case, tool)][0 if all(hits) else 1 if any(hits) else 2] += 1
    return {row: ToolRow(*numbers) for row, numbers in counts.items()}


def terms_found(case: ToolCase, calls: Sequence[ToolCall]) -> bool | None:
    """Say whether the lookups of one repetition found every term the message is about; None when the message has no
    labelled term or nothing was looked up."""
    lookups = [call for call in calls if call.tool == GLOSSARY_TOOL]
    if not case.gold_terms or not lookups:
        return None
    return set(case.gold_terms) <= {term for call in lookups for term in call.returned_ids}


def section_found(case: ToolCase, calls: Sequence[ToolCall], sections: Mapping[str, str | None]) -> bool | None:
    """Say whether a search of one repetition returned a passage of the labelled section; None when the message has no
    labelled section or nothing was searched. ``sections`` maps a passage id to its section."""
    searches = [call for call in calls if call.tool == SEARCH_TOOL]
    if case.gold_section is None or not searches:
        return None
    returned = [sections.get(chunk_id) for call in searches for chunk_id in call.returned_ids]
    return any(is_relevant(section, case.gold_section) for section in returned)


def writes_passage_numbers(reply: str) -> bool:
    """Say whether the reply's text holds a passage number such as "[1]", which means nothing to the learner."""
    return _NUMBER_IN_TEXT.search(reply) is not None
