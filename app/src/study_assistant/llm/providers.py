"""Builds the model of each role from configuration; the only module that knows about any model provider.

The rest of the app sees LangChain's provider-neutral chat and decision models and the error types below. A role
names its model as "provider/model", and this module picks the builder for that provider, so changing the model or the
provider is a change of configuration only.
"""

import json
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager

import httpx2
import openai
from langchain_core.decisions import BaseDecisionModel
from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from langchain_openai.decisions import OpenAIClassifier

from study_assistant.settings import Settings

# Repeats of a call that could not connect, timed out, was rate-limited or got a server error. Set here instead of
# left to the libraries, whose defaults differ and change between versions, so a provider that is down fails a
# learner's request within seconds.
_MAX_RETRIES = 2

type _Builder[Model] = Callable[[str, Settings, httpx2.AsyncClient], Model]


class LlmError(Exception):
    """A call to a chat model failed; no answer was returned."""


class LlmUnavailableError(LlmError):
    """The model provider could not be reached, or did not answer in time, even after the repeats."""


class LlmRequestError(LlmError):
    """The model provider answered the call with an error status."""

    def __init__(self, status_code: int) -> None:
        """Keep the status the provider answered with; it is the only detail the message shows."""
        super().__init__(f"the model provider answered with status {status_code}")
        self.status_code = status_code


class LlmUnreadableReplyError(LlmError):
    """The model provider answered with success, but its reply could not be read, for example because it was cut
    off in the middle."""

    def __init__(self) -> None:
        """Say that the reply could not be read; the reply itself is not shown."""
        super().__init__("the model provider sent a reply that could not be read")


class LlmRefusedError(LlmError):
    """The model refused to give the structured reply it was asked for."""

    def __init__(self) -> None:
        """Say that the model refused; its own words are not shown."""
        super().__init__("the model refused to answer")


class UnknownProviderError(ValueError):
    """A role names a provider that the app has no builder for."""


def _build_openai(model: str, settings: Settings, http_client: httpx2.AsyncClient) -> BaseChatModel:
    """Build an OpenAI chat model that uses the Responses API and keeps nothing on the provider's side.

    The key and the base address are given explicitly, so OPENAI_API_KEY and OPENAI_API_BASE in the environment
    are never used. The library still adds OPENAI_ORG_ID if it is set; the stack passes no such variable.
    """
    openai_settings = settings.openai
    return ChatOpenAI(
        model_name=model,
        openai_api_key=openai_settings.api_key,
        openai_api_base=str(openai_settings.base_url),
        request_timeout=openai_settings.timeout_seconds,
        max_retries=_MAX_RETRIES,
        http_async_client=http_client,
        # Every call sends everything the model needs and nothing is stored by the provider, so a call can be
        # recorded and replayed on its own.
        use_responses_api=True,
        store=False,
    )


def _build_openai_decisions(model: str, settings: Settings, http_client: httpx2.AsyncClient) -> BaseDecisionModel:
    """Build a classifier on the OpenAI Decisions API, with the key, address and limits of the chat models."""
    openai_settings = settings.openai
    return OpenAIClassifier(
        model=model,
        api_key=openai_settings.api_key,
        base_url=str(openai_settings.base_url),
        # Given, so that OPENAI_ORG_ID in the environment is not used.
        openai_organization=None,
        timeout=openai_settings.timeout_seconds,
        max_retries=_MAX_RETRIES,
        http_async_client=http_client,
    )


_CHAT_BUILDERS: Mapping[str, _Builder[BaseChatModel]] = {"openai": _build_openai}
_DECISION_BUILDERS: Mapping[str, _Builder[BaseDecisionModel]] = {"openai": _build_openai_decisions}


def build_chat_model(model_ref: str, settings: Settings, http_client: httpx2.AsyncClient) -> BaseChatModel:
    """Build the chat model named by ``model_ref`` ("provider/model"); nothing is sent until the first call.

    A provider without a builder raises ``UnknownProviderError`` naming the providers that exist, so a typo in
    the configuration stops the app at startup instead of failing the first question.
    """
    return _build(_CHAT_BUILDERS, model_ref, settings, http_client)


def build_decision_model(model_ref: str, settings: Settings, http_client: httpx2.AsyncClient) -> BaseDecisionModel:
    """Build the classifier named by ``model_ref`` ("provider/model"), as ``build_chat_model`` builds a chat model."""
    return _build(_DECISION_BUILDERS, model_ref, settings, http_client)


def _build[Model](
    builders: Mapping[str, _Builder[Model]], model_ref: str, settings: Settings, http_client: httpx2.AsyncClient
) -> Model:
    """Build ``model_ref`` with the builder of its provider; a provider without one raises."""
    provider, _, model = model_ref.partition("/")
    builder = builders.get(provider)
    if builder is None:
        known = ", ".join(sorted(builders))
        raise UnknownProviderError(f"unknown model provider {provider!r} in {model_ref!r}; known: {known}")
    return builder(model, settings, http_client)


@contextmanager
def provider_errors() -> Generator[None]:
    """Turn a provider's failure inside the block into an ``LlmError``; every way of calling a model goes through it.

    No connection or no answer in time raises ``LlmUnavailableError`` with the error's type; an error status from
    the provider raises ``LlmRequestError``; a successful status with a body that is not valid JSON, or not the
    reply the client expects, raises ``LlmUnreadableReplyError``; a refusal of a structured reply raises
    ``LlmRefusedError``. The provider's own exception stays attached as the cause.
    """
    try:
        yield
    except openai.APIConnectionError as error:
        # Also covers a timeout, which the library reports as a subclass of the connection error.
        raise LlmUnavailableError(type(error).__name__) from error
    except openai.APIStatusError as error:
        raise LlmRequestError(error.status_code) from error
    # The client reads the body of a successful reply without catching a JSON error, so a reply cut off on the way
    # would otherwise leave the app as an unhandled error.
    except (json.JSONDecodeError, openai.APIResponseValidationError) as error:
        raise LlmUnreadableReplyError from error
    except ModelRefusalError as error:
        raise LlmRefusedError from error


def final_text(reply: BaseMessage) -> str:
    """Return the text of a model's reply that is meant for the reader.

    OpenAI marks the parts of a reply as "commentary" or "final_answer" and sometimes sends both, even with the same
    words; the message's own ``text`` joins them. The commentary is left out here. A reply without marks is returned
    whole.
    """
    if isinstance(reply.content, str):
        return reply.content
    parts = [{"type": "text", "text": part} if isinstance(part, str) else part for part in reply.content]
    return "".join(part["text"] for part in parts if part.get("type") == "text" and part.get("phase") != "commentary")


async def ainvoke[Input, Output](runnable: Runnable[Input, Output], value: Input) -> Output:
    """Call a chat model, or a runnable built on one; a provider's failure raises an ``LlmError``."""
    with provider_errors():
        return await runnable.ainvoke(value)
