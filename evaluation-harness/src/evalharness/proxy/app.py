"""The LLM proxy: a program calls it instead of a model provider, and it logs, records and replays every call, or
answers with a failure a test asked for. It serves one route per provider API."""

import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx2
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from evalharness.proxy.cassettes import Cassette, CassetteStore
from evalharness.proxy.faults import fault_of, is_decision_fault, is_decision_only
from evalharness.proxy.keys import is_fresh, repetition_of, request_key
from evalharness.proxy.ledger import Ledger, LedgerLine, Source
from evalharness.proxy.prices import call_cost, load_prices
from evalharness.proxy.surfaces import ReplyFacts, Surface, anthropic_messages, openai_decisions, openai_responses
from evalharness.settings import ProxySettings


@dataclass(frozen=True)
class _Upstream:
    """One provider API the proxy serves: its field names, the real address and the real key."""

    surface: Surface
    url: str
    api_key: str


@dataclass(frozen=True)
class _Call:
    """What every ledger line of one model call shares."""

    request_id: str | None
    key: str
    model: str
    prompt_sha256: str
    started: float


def build_proxy(settings: ProxySettings, transport: httpx2.AsyncBaseTransport | None = None) -> Starlette:
    """Build the proxy from ``settings``; nothing is opened until the server starts.

    Tests pass ``transport`` as a fake provider, so every path runs without a network.
    """
    prices = load_prices()
    ledger = Ledger(settings.ledger_file)
    store = CassetteStore(settings.cassette_dir)
    upstreams = [
        _Upstream(
            openai_responses,
            str(settings.upstream_url).rstrip("/") + openai_responses.UPSTREAM_PATH,
            settings.upstream_api_key.get_secret_value(),
        ),
        _Upstream(
            openai_decisions,
            str(settings.upstream_url).rstrip("/") + openai_decisions.UPSTREAM_PATH,
            settings.upstream_api_key.get_secret_value(),
        ),
        _Upstream(anthropic_messages, anthropic_messages.UPSTREAM_URL, settings.anthropic_api_key.get_secret_value()),
    ]
    client = httpx2.AsyncClient(timeout=settings.upstream_timeout_s, transport=transport)

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncGenerator[None]:
        """Close the connections to the provider when the server stops."""
        yield
        await client.aclose()

    def log_call(
        call: _Call, source: Source, status: int, facts: ReplyFacts | None = None, error: str | None = None
    ) -> None:
        """Add the ledger line of one call."""
        usage = facts.usage if facts else None
        ledger.append(
            LedgerLine(
                at=datetime.now(UTC),
                request_id=call.request_id,
                key=call.key,
                source=source,
                status=status,
                model_requested=call.model,
                model_returned=facts.model_returned if facts else None,
                input_tokens=usage.input if usage else None,
                cached_tokens=usage.cached if usage else None,
                output_tokens=usage.output if usage else None,
                reasoning_tokens=usage.reasoning if usage else None,
                latency_ms=(time.perf_counter() - call.started) * 1000,
                cost_usd=call_cost(prices, call.model, usage) if usage else None,
                error=error,
                prompt_sha256=call.prompt_sha256,
            )
        )

    def successful_reply(surface: Surface, call: _Call, source: Source, text: str) -> Response:
        """Log a successful reply and return it; a reply the proxy cannot read still reaches the caller."""
        try:
            log_call(call, source, 200, facts=surface.read_reply(text.encode("utf-8")))
        except ValidationError:
            log_call(call, source, 200, error="unreadable_reply")
        return Response(text, media_type="application/json")

    def failed_reply(surface: Surface, call: _Call, source: Source, status: int, body: bytes) -> Response:
        """Log an error reply with the provider's error code and pass it on unchanged."""
        log_call(call, source, status, error=surface.error_code(body))
        return Response(body, status_code=status, media_type="application/json")

    def handler_for(upstream: _Upstream) -> Callable[[Request], Awaitable[Response]]:
        """Return the handler of one provider's route; each route keeps its own provider."""
        surface = upstream.surface

        async def handle_call(request: Request) -> Response:
            """Answer one model call from a recording, or from the provider when the mode allows it."""
            started = time.perf_counter()
            body = await request.body()
            request_id = request.headers.get("X-Request-ID")
            key = request_key(surface.SURFACE, body, repetition_of(request_id))
            call = _Call(request_id, key, surface.requested_model(body), surface.prompt_sha256(body), started)
            # Before the recordings: a fault asked for by a test must win over a reply recorded for the same request.
            fault = fault_of(request_id)
            passing = surface.pass_reply(body) if fault is not None else None
            if fault is not None and passing is not None and not is_decision_fault(request_id):
                # The fault is for the model that replies, so the classifier before it must let the message through.
                return successful_reply(surface, call, "fault", passing.decode("utf-8"))
            if fault is not None and is_decision_fault(request_id) == (passing is not None):
                status, fault_body = surface.fault_reply(fault, body)
                if status != 200:
                    return failed_reply(surface, call, "fault", status, fault_body)
                return successful_reply(surface, call, "fault", fault_body.decode("utf-8"))
            if is_decision_only(request_id) and surface.pass_reply(body) is None:
                # An empty reply and not an error status: the app does not repeat the call after it.
                _, empty_body = surface.fault_reply("empty_output", body)
                return successful_reply(surface, call, "fault", empty_body.decode("utf-8"))
            # A call marked fresh is never answered from a recording, so repeated runs measure the model anew.
            fresh = is_fresh(request_id)
            cassette = None if fresh else store.find(key)
            if cassette is not None:
                return successful_reply(surface, call, "cassette", cassette.body)
            if settings.mode == "replay":
                log_call(call, "miss", 404, error="replay_miss")
                return JSONResponse({"error": {"type": "replay_miss"}}, status_code=404)
            headers = surface.upstream_headers(upstream.api_key, request.headers)
            try:
                reply = await client.post(upstream.url, content=body, headers=headers)
            except httpx2.HTTPError as error:
                log_call(call, "upstream", 502, error=type(error).__name__)
                return JSONResponse({"error": {"type": "upstream_unreachable"}}, status_code=502)
            if reply.status_code != 200:
                return failed_reply(surface, call, "upstream", reply.status_code, reply.content)
            # Kept before anything reads it: the reply is paid for, and a repeat of this call must not pay again. A
            # fresh call is not kept: it was asked for to be new, and its reply may quote course text that stays off
            # the disk.
            if not fresh:
                store.save(key, Cassette(recorded_at=datetime.now(UTC), body=reply.text))
            return successful_reply(surface, call, "upstream", reply.text)

        return handle_call

    async def health(_request: Request) -> Response:
        """Answer the stack's start-up check."""
        return JSONResponse({"status": "ok", "mode": settings.mode})

    routes = [Route(up.surface.ROUTE, handler_for(up), methods=["POST"]) for up in upstreams]
    return Starlette(routes=[*routes, Route("/health", health)], lifespan=lifespan)
