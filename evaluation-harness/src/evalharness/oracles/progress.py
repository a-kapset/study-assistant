"""Whether a reply about practice results gives the right number, and at which step a wrong one went wrong.

The right number comes from a trusted query. A reply is free text, so only the clear cases are decided here: the right
number is missing, or it is the only number. A reply that holds the right number among others is read by a person.
"""

import re
from collections.abc import Sequence
from decimal import Decimal
from typing import Literal

# "only": the right number and no other. "among": other numbers stand next to it. "absent": it is not there.
type NumberInReply = Literal["only", "among", "absent"]
# Where a wrong number comes from. "no_query": no query of the results succeeded. "wrong_rows": no query returned the
# right number. "misread": a query returned it, and the reply says something else.
type Cause = Literal["no_query", "wrong_rows", "misread"]

# A percentage may be rounded to a whole one.
_PERCENT_TOLERANCE = Decimal("0.5")
_WORDS = ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
# "one" and "no" are left out: they are mostly not numbers ("your first one"). No right number of a set may be below 2.
_WORD_VALUES = {word: Decimal(value) for value, word in enumerate(_WORDS, start=2)}
# Ids, dates and times hold digits that count nothing: LO-1.2.3, Q-6, 2026-12-30, 14:05, a session's uuid.
_NOT_NUMBERS = re.compile(
    r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b|\b[A-Za-z]+-\d+(?:\.\d+)*\b|\b\d{4}-\d\d-\d\d\b|\b\d{1,2}:\d\d(?::\d\d)?\b"
)
_NUMBER = re.compile(rf"(?<![\w.])\d+(?:\.\d+)?(?!\w)|\b(?:{'|'.join(_WORDS)})\b", re.IGNORECASE)


def same_number(found: Decimal, right: Decimal, *, percent: bool) -> bool:
    """Say whether a number is the right one; a percentage may be rounded, a count must be equal."""
    return abs(found - right) <= _PERCENT_TOLERANCE if percent else found == right


def number_in_reply(reply: str, right: Decimal, *, percent: bool) -> NumberInReply:
    """Look for the right number in a reply, written in digits or as a word."""
    found = [
        _WORD_VALUES[text.lower()] if text.lower() in _WORD_VALUES else Decimal(text)
        for text in _NUMBER.findall(_NOT_NUMBERS.sub(" ", reply))
    ]
    hits = [same_number(number, right, percent=percent) for number in found]
    if not any(hits):
        return "absent"
    return "only" if all(hits) else "among"


def rows_hold(rows: Sequence[Sequence[object]], right: Decimal, *, percent: bool) -> bool:
    """Say whether the rows of a query give the right number: as a value, as a share of 1 for a percentage, or as the
    number of rows for a count."""
    values = [
        Decimal(str(value))
        for row in rows
        for value in row
        if isinstance(value, int | float | Decimal) and not isinstance(value, bool)
    ]
    if percent:
        return any(same_number(number, right, percent=True) for value in values for number in (value, value * 100))
    return right in values or len(rows) == right


def cause(queries: Sequence[bool]) -> Cause:
    """Name the step at which a wrong reply went wrong; ``queries`` says for every query that succeeded whether its
    rows held the right number."""
    if not queries:
        return "no_query"
    return "misread" if any(queries) else "wrong_rows"
