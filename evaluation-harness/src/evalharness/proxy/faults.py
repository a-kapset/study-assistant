"""Provider failures on request: a test marks the request id it sends to the app, the app passes the id on, and the
proxy answers that call with the failure instead of calling the provider.

So a test can show how the app and the harness handle a rate limit or a broken reply, at no cost and without
waiting for the provider to fail. Ordinary runs send plain ids and never meet a fault.

The app may ask a classifier about a message before a model replies to it. A fault is meant for the model that
replies, and the classifier then lets the message through; a fault of the classifier itself has a mark of its own.
A run that measures only the classifier marks its requests too: the classifier is then really asked, and the models
after it are not.
"""

import re
from typing import Literal, get_args

# "rate_limited": too many requests. "spend_limit": the provider's spending limit was reached. "server_error": the
# provider failed. "empty_output": a successful reply without any text. "truncated_body": a successful reply cut off
# in the middle of its JSON.
type FaultKind = Literal["rate_limited", "spend_limit", "server_error", "empty_output", "truncated_body"]

# "<id>.fault-rate_limited": answer every call for a reply with a rate limit. "<id>.fault-decision-rate_limited": the
# same for the classifier's calls.
_FAULT = re.compile(r"\.fault-(decision-)?([a-z_]+)$")
_KINDS: frozenset[str] = frozenset(get_args(FaultKind.__value__))

# "<id>.decision-only" or "<id>.decision-only.rep2": the classifier's call is made as usual, and every call for a reply
# gets an empty one. The mark comes before the repetition mark, so both are read.
DECISION_ONLY_SUFFIX = ".decision-only"
_DECISION_ONLY = re.compile(r"\.decision-only(?=\.|$)")


def is_decision_only(request_id: str | None) -> bool:
    """Tell whether a request id asks for the classifier's decision alone, without paying for a reply."""
    return request_id is not None and _DECISION_ONLY.search(request_id) is not None


def fault_suffix(kind: FaultKind, *, at_decision: bool = False) -> str:
    """Return what a test appends to a request id so that the proxy answers its calls with ``kind``: the calls for a
    reply, or with ``at_decision`` the calls of the classifier."""
    return f".fault-decision-{kind}" if at_decision else f".fault-{kind}"


def is_decision_fault(request_id: str | None) -> bool:
    """Tell whether the fault a request id is marked with is meant for the classifier."""
    match = _FAULT.search(request_id or "")
    return match is not None and match.group(1) is not None


def fault_of(request_id: str | None) -> FaultKind | None:
    """Return the fault a request id is marked with; None for a plain id or no id.

    An unknown kind raises: a typo in a test must not turn into a real call that passes for the fault.
    """
    if request_id is None:
        return None
    match = _FAULT.search(request_id)
    if match is None:
        return None
    kind = match.group(2)
    if kind not in _KINDS:
        raise ValueError(f"unknown fault {kind!r} in request id {request_id!r}; known: {sorted(_KINDS)}")
    return kind  # type: ignore[return-value]
