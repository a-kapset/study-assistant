"""The Anthropic Messages API as the proxy sees it; the only proxy file that knows Anthropic's field names."""

import json
from collections.abc import Mapping

from pydantic import BaseModel, JsonValue, ValidationError

from evalharness.proxy.faults import FaultKind
from evalharness.proxy.prices import TokenUsage
from evalharness.proxy.surfaces import ReplyFacts, fixed_parts_sha256

SURFACE = "anthropic_messages"
PROVIDER = "anthropic"
ROUTE = "/v1/messages"
UPSTREAM_URL = "https://api.anthropic.com/v1/messages"

# The client chooses the API version and the optional features of its call; the provider must get the same ones.
_KEPT_HEADERS = ("anthropic-version", "anthropic-beta")


class _OutputDetails(BaseModel):
    """The part of the reply's output count spent on thinking."""

    thinking_tokens: int


class _Usage(BaseModel):
    """The token counts of a reply. The two cache counts are not part of ``input_tokens``."""

    input_tokens: int
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    output_tokens: int
    output_tokens_details: _OutputDetails | None = None


class _Reply(BaseModel):
    """The fields of a reply the ledger reads; the rest of the body is kept as it came."""

    model: str
    usage: _Usage


class _Request(BaseModel):
    """The field of a request the ledger reads."""

    model: str


def requested_model(body: bytes) -> str:
    """Return the model a request asks for, as "provider/model", the form the price table uses."""
    return f"{PROVIDER}/{_Request.model_validate_json(body).model}"


class _FixedParts(BaseModel):
    """The parts of a request that do not depend on the message."""

    system: JsonValue = None
    tools: JsonValue = None


def prompt_sha256(body: bytes) -> str:
    """Return the hash of the instructions and the tool definitions; the messages are left out."""
    request = _FixedParts.model_validate_json(body)
    return fixed_parts_sha256({"system": request.system, "tools": request.tools})


def upstream_headers(api_key: str, incoming: Mapping[str, str]) -> dict[str, str]:
    """Return the headers of the call to the provider: the real key, and the client's API version and features.

    The client's own key header is not passed on: the client runs with a placeholder.
    """
    headers = {"x-api-key": api_key, "Content-Type": "application/json"}
    for name in _KEPT_HEADERS:
        if name in incoming:
            headers[name] = incoming[name]
    return headers


def read_reply(body: bytes) -> ReplyFacts:
    """Read the returned model and the token counts from the body of a successful reply.

    This provider reports the tokens read from its cache and written to it apart from ``input_tokens``; the ledger
    counts the cached part inside the input, so the three are added here. Tokens written to the cache are counted
    as ordinary input. A reply without thinking details has no thinking tokens. A body of another shape raises: a
    changed reply format must stop the proxy's count, not turn it into zeros.
    """
    reply = _Reply.model_validate_json(body)
    usage = reply.usage
    cached = usage.cache_read_input_tokens or 0
    written = usage.cache_creation_input_tokens or 0
    details = usage.output_tokens_details
    return ReplyFacts(
        model_returned=reply.model,
        usage=TokenUsage(
            input=usage.input_tokens + cached + written,
            cached=cached,
            output=usage.output_tokens,
            reasoning=details.thinking_tokens if details else 0,
        ),
    )


class _ErrorDetails(BaseModel):
    """The finer code some errors carry, such as the one of a reached spending limit."""

    error_code: str | None = None


class _ErrorDetail(BaseModel):
    """The part of an error reply that names the error for programs."""

    type: str
    details: _ErrorDetails | None = None


class _ErrorReply(BaseModel):
    """An error reply of the provider."""

    error: _ErrorDetail


def error_code(body: bytes) -> str | None:
    """Return the provider's name for an error reply: its finer code when it has one, else its type.

    The finer code tells a reached spending limit from a rate limit, which share the status 429 and the type
    "rate_limit_error". An error body of another shape gives None instead of raising: the call has failed either
    way, and its status is still recorded.
    """
    try:
        error = _ErrorReply.model_validate_json(body).error
    except ValidationError:
        return None
    if error.details is not None and error.details.error_code is not None:
        return error.details.error_code
    return error.type


def _error_body(error_type: str, message: str, code: str | None = None) -> bytes:
    """Build an error reply in the provider's format."""
    error: dict[str, object] = {"type": error_type, "message": message}
    if code is not None:
        error["details"] = {"error_code": code}
    return json.dumps({"type": "error", "error": error, "request_id": "req_fault"}).encode()


def _reply_body(model: str, text: str) -> bytes:
    """Build a successful reply with one block of ``text``, in the shape of a recorded reply."""
    reply = {
        "id": "msg_fault",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
    return json.dumps(reply).encode()


def pass_reply(_body: bytes) -> bytes | None:
    """Return None: a model of this API writes replies and decides nothing about a message."""
    return None


def fault_reply(kind: FaultKind, body: bytes) -> tuple[int, bytes]:
    """Return the status and body the provider would send for ``kind``, for the request ``body``.

    The error types and the spending-limit code are the ones the provider documents. A successful fault names the
    model the request asked for, as a real reply would.
    """
    match kind:
        case "rate_limited":
            return 429, _error_body("rate_limit_error", "This request would exceed your rate limit")
        case "spend_limit":
            return 429, _error_body(
                "rate_limit_error", "You have reached your API usage limits", "enforced_spend_limit_reached"
            )
        case "server_error":
            return 500, _error_body("api_error", "Internal server error")
        case "empty_output":
            return 200, _reply_body(_Request.model_validate_json(body).model, "")
        case "truncated_body":
            whole = _reply_body(_Request.model_validate_json(body).model, '{"answer": "cut off"}')
            return 200, whole[: len(whole) // 2]
