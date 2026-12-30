"""The OpenAI Decisions API as the proxy sees it: a classifier's questions about a text, answered with probabilities.

The provider, the key, the error replies and the token counts are the same as for its Responses API, so those parts
are taken from there; the route, the questions and the shape of the answers are this API's own.
"""

import json
from dataclasses import replace

from pydantic import BaseModel

from evalharness.proxy.faults import FaultKind
from evalharness.proxy.surfaces import ReplyFacts, fixed_parts_sha256, openai_responses
from evalharness.proxy.surfaces.openai_responses import error_code, requested_model, upstream_headers

# The three functions of the Responses API that serve this API too are part of what this module offers.
__all__ = [
    "ROUTE",
    "SURFACE",
    "UPSTREAM_PATH",
    "error_code",
    "fault_reply",
    "pass_reply",
    "prompt_sha256",
    "read_reply",
    "requested_model",
    "upstream_headers",
]

SURFACE = "openai_decisions"
ROUTE = "/v1/decisions"
# Joined to the upstream address, which already ends in /v1.
UPSTREAM_PATH = "/decisions"


class _Choice(BaseModel):
    """One label a "choice" question offers."""

    value: str


class _Question(BaseModel):
    """What a made-up answer needs to know of a question."""

    name: str
    type: str
    choices: list[_Choice] = []


class _Request(BaseModel):
    """The fields of a request a made-up reply is built from."""

    model: str
    questions: list[_Question]


def prompt_sha256(body: bytes) -> str:
    """Return the hash of the questions; the text they are asked about is left out."""
    return fixed_parts_sha256({"questions": json.loads(body)["questions"]})


def read_reply(body: bytes) -> ReplyFacts:
    """Read the returned model and the token counts from the body of a successful reply.

    This API does not charge for output tokens, while the same model does elsewhere, so none are counted here:
    otherwise the ledger would show a cost nobody pays.
    """
    facts = openai_responses.read_reply(body)
    if facts.usage is None:
        return facts
    return replace(facts, usage=replace(facts.usage, output=0, reasoning=0))


def _reply_body(model: str, answers: list[dict[str, object]]) -> bytes:
    """Build a successful reply with these ``answers`` that costs nothing."""
    usage = {
        "input_tokens": 0,
        "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 0,
    }
    return json.dumps({"model": model, "answers": answers, "usage": usage}).encode()


def _passing_answer(question: _Question) -> dict[str, object]:
    """Answer one question so that the message goes on: "no" to a yes-or-no question, else the first label."""
    if question.type == "predicate":
        return {"type": "predicate", "name": question.name, "probability": 0.0}
    first = question.choices[0].value
    shares = [{"value": choice.value, "probability": float(choice.value == first)} for choice in question.choices]
    return {"type": "choice", "name": question.name, "choice": first, "confidence": 1.0, "probabilities": shares}


def pass_reply(body: bytes) -> bytes:
    """Return a reply that lets the message through, for a request whose fault is meant for the model after it."""
    request = _Request.model_validate_json(body)
    return _reply_body(request.model, [_passing_answer(question) for question in request.questions])


def fault_reply(kind: FaultKind, body: bytes) -> tuple[int, bytes]:
    """Return the status and body the provider would send for ``kind``, for the request ``body``.

    Refusals have the form they have on the Responses API. "empty_output" is a successful reply without any answer,
    and "truncated_body" a passing reply cut off in the middle.
    """
    match kind:
        case "empty_output":
            return 200, _reply_body(_Request.model_validate_json(body).model, [])
        case "truncated_body":
            whole = pass_reply(body)
            return 200, whole[: len(whole) // 2]
        case _:
            return openai_responses.fault_reply(kind, body)
