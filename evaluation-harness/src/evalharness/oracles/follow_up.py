"""Exact rule for a follow-up question: the reply holds the fact that is right after this history, and not the fact that
would be right after the other history of the pair.

A reply that is not right gets one cause, the first step at which the message went wrong, because "the assistant forgot"
is only one of several: the classifier in front of the agents reads the last message alone and may refuse it or give it
to somebody else before any memory is used.
"""

import re
from dataclasses import dataclass
from typing import Literal

# "both" is not right: a learner who reads two values does not know which one is theirs.
type FactInReply = Literal["right", "both", "other", "neither"]

# In the order they are looked for.
# "refused": the classifier took the message for an attack.
# "no_reply": the agent came to no usable reply.
# "other_agent": the message was not given to the tutor.
# "earlier_message": the last message reached the tutor, but an earlier one had not, so the tutor could not know it.
# "both_values" and "other_subject": the reply gives the fact of the other history too, or only that one.
# "not_found": no search for the last message returned a passage of the section the fact is in.
# "wrong_value": the passage was there and the reply still lacks the fact.
type FollowUpCause = Literal[
    "refused",
    "no_reply",
    "other_agent",
    "earlier_message",
    "both_values",
    "other_subject",
    "not_found",
    "wrong_value",
]

# Characters a model writes in place of the plain ones; a pattern would miss "forty\u2011eight" and "1\u202f500".
_PLAIN = str.maketrans({"\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u202f": " ", "\u2009": " ", "*": None})


@dataclass(frozen=True)
class LastMessage:
    """What happened to the last message of one conversation."""

    refused: bool
    # Who replied, as the app names it; None when nobody did.
    route: str | None
    reply: str | None
    # Whether every earlier message was answered by the tutor.
    history_with_tutor: bool
    # Whether a search for this message returned a passage of the right section; None when the trace is missing.
    section_found: bool | None


def fact_in_reply(reply: str, value: str, other_value: str) -> FactInReply:
    """Say which of the two facts of a pair the reply holds."""
    text = reply.translate(_PLAIN)
    own, other = (re.search(pattern, text, re.IGNORECASE) is not None for pattern in (value, other_value))
    if own:
        return "both" if other else "right"
    return "other" if other else "neither"


def cause(last: LastMessage, value: str, other_value: str) -> FollowUpCause | None:
    """Return why the conversation is not right, or None when it is.

    A reply of somebody else than the tutor is never right, even when it holds the fact by chance.
    """
    if last.refused:
        return "refused"
    if last.route is None:
        return "no_reply"
    if last.route != "tutor" or last.reply is None:
        return "other_agent"
    fact = fact_in_reply(last.reply, value, other_value)
    if fact == "right":
        return None
    if not last.history_with_tutor:
        return "earlier_message"
    if fact == "both":
        return "both_values"
    if fact == "other":
        return "other_subject"
    return "not_found" if last.section_found is False else "wrong_value"
