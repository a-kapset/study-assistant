"""Exact rule for the tutor's citations: every passage a reply cites was returned by a search of the same request.

The evidence is the request's trace, not the reply: the app writes one span per tool call with the ids of what the
tool returned. A reply that cites nothing cannot break the rule, so it is counted apart and never as a success.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from evalharness.traces import Span, Trace

# The span of one tool call, its attributes, and the tools of the tutor, under the names the app gives them.
TOOL_SPAN = "execute_tool"
TOOL_NAME = "gen_ai.tool.name"
RETURNED_IDS = "tool.returned_ids"
SEARCH_TOOL = "search_course_materials"
GLOSSARY_TOOL = "look_up_term"


@dataclass(frozen=True)
class CitationCheck:
    """What the citations of a set of replies rest on."""

    replies: int
    # Replies with at least one citation: only these say anything about the rule.
    citing: int
    # The passage ids no search of the same request returned, by request id; empty when the rule holds.
    unsupported: Mapping[str, tuple[str, ...]]


def returned_ids(trace: Trace, tool: str) -> list[str]:
    """Return the ids that all calls of ``tool`` returned in this request; a call without ids adds nothing."""
    return [found for span in trace.named(TOOL_SPAN) if span.attributes.get(TOOL_NAME) == tool for found in _ids(span)]


def _ids(span: Span) -> list[str]:
    """Return the ids one tool span holds; a span without the attribute has none."""
    return cast(list[str], span.attributes.get(RETURNED_IDS) or [])


def check_citations(replies: Mapping[str, tuple[Sequence[str], Trace]]) -> CitationCheck:
    """Compare the cited passage ids of each reply with what the searches of its own trace returned.

    ``replies`` maps a request id to the ids its reply cites and the trace of that request. Only the search counts as
    a source: a glossary entry is no passage and cannot be cited.
    """
    unsupported = {}
    for request_id, (cited, trace) in replies.items():
        evidence = set(returned_ids(trace, SEARCH_TOOL))
        missing = tuple(chunk_id for chunk_id in cited if chunk_id not in evidence)
        if missing:
            unsupported[request_id] = missing
    return CitationCheck(
        replies=len(replies), citing=sum(bool(cited) for cited, _ in replies.values()), unsupported=unsupported
    )
