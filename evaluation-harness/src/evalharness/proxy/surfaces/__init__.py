"""One module per provider API the proxy serves; each knows that API's routes and field names.

The rest of the proxy sees a provider only through ``Surface``, so recording, replay, the ledger and the faults
work the same way for every provider.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from pydantic import JsonValue

from evalharness.proxy.faults import FaultKind
from evalharness.proxy.prices import TokenUsage


@dataclass(frozen=True)
class ReplyFacts:
    """What the ledger needs from a successful reply."""

    model_returned: str
    usage: TokenUsage | None


def fixed_parts_sha256(parts: Mapping[str, JsonValue]) -> str:
    """Return the SHA-256 of the parts of a request that are the same for every message, in canonical form."""
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Surface(Protocol):
    """What the proxy asks of a provider module."""

    @property
    def SURFACE(self) -> str:  # noqa: N802
        """The name of the API; the first part of the name of every recording."""

    @property
    def ROUTE(self) -> str:  # noqa: N802
        """The path the proxy serves this API on, the same path the provider uses."""

    def requested_model(self, body: bytes) -> str:
        """Return the model a request asks for, as "provider/model"."""

    def prompt_sha256(self, body: bytes) -> str:
        """Name what the model is told whatever the message is: instructions, tool definitions, form of the reply."""

    def upstream_headers(self, api_key: str, incoming: Mapping[str, str]) -> dict[str, str]:
        """Return the headers of the call to the provider: the real key, and what the client's call must keep."""

    def read_reply(self, body: bytes) -> ReplyFacts:
        """Read the returned model and the token counts from a successful reply; raise on another shape."""

    def error_code(self, body: bytes) -> str | None:
        """Return the provider's name for an error reply; None when the body has none."""

    def fault_reply(self, kind: FaultKind, body: bytes) -> tuple[int, bytes]:
        """Return the status and body the provider would send for the failure ``kind``."""

    def pass_reply(self, body: bytes) -> bytes | None:
        """Return a classifier's reply that lets the message through; None for an API whose models write replies."""
