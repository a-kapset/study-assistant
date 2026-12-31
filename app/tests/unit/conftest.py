"""Shared unit-test setup: settings that do not depend on the shell, a database the tests can switch off,
an embedder and a reranker that need no server, a chat model that needs no provider, and an in-memory corpus store."""

import json
import zlib
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import replace
from typing import Any
from uuid import UUID, uuid4

import httpx2
import pypdfium2
import pytest
import structlog
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.decisions import BaseDecisionModel, ClassifierResponse, Question, State
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from opentelemetry.trace import NoOpTracer
from pydantic import BaseModel, Field, HttpUrl, SecretStr

from study_assistant.conversations.service import Agent, Conversations, ConversationState, Exchange, Turn
from study_assistant.db import Connection, DatabaseUnavailableError
from study_assistant.embed.base import EmbeddingSpace
from study_assistant.embed.remote import EmbeddingServiceUnavailableError
from study_assistant.exams.bank import BankItem
from study_assistant.exams.service import ObjectiveCount, SessionState, StoredAnswer, StoredItem, StoredOption
from study_assistant.glossary.repository import FoundTerm
from study_assistant.glossary.terms import GlossaryTerm, name_key
from study_assistant.guard.service import EntryGuard
from study_assistant.ingest.service import CorpusCounts, PreparedDocument, StoredCourse
from study_assistant.llm.providers import build_chat_model
from study_assistant.retrieval.repository import Coverage, Fused, HybridQuery, Passage
from study_assistant.retrieval.rerank import RerankServiceUnavailableError
from study_assistant.settings import (
    AdminSettings,
    DbSettings,
    EmbeddingServiceSettings,
    EmbeddingSettings,
    GuardSettings,
    LlmSettings,
    OpenAISettings,
    ProgressRoleSettings,
    RerankSettings,
    Settings,
)
from study_assistant.tutor.service import STORED_TYPES
from study_assistant.uploads.ocr import OcrUnavailableError
from study_assistant.uploads.service import PreparedUpload, Upload, upload_status

from ..pdf_files import pdf_bytes

ADMIN_KEY = "unit-test-admin-key"
# A valid embedding model choice; unit tests never download or load it.
EMBEDDING = EmbeddingSettings(
    model="intfloat/multilingual-e5-small",
    revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
    dimension=384,
    passage_prefix="passage: ",
    query_prefix="query: ",
)
# An address nothing listens on; unit tests never call the embedding server.
EMBEDDING_SERVICE = EmbeddingServiceSettings(url=HttpUrl("http://embedder.invalid"))
# A valid reranking model and an address nothing listens on; unit tests never call the rerank server.
RERANK = RerankSettings(
    model="cross-encoder/ms-marco-MiniLM-L6-v2",
    revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    url=HttpUrl("http://reranker.invalid"),
)
# A valid model for each role and an address nothing listens on; unit tests reach the provider only through a mock
# transport.
LLM = LlmSettings(
    answer="openai/gpt-5.4-mini",
    chat="openai/gpt-5.4-mini",
    examiner="openai/gpt-5.4-mini",
    guard="openai/gpt-6-luna",
)
OPENAI = OpenAISettings(api_key=SecretStr("unit-test-openai-key"), base_url=HttpUrl("http://llm.invalid/v1"))


class FakeDatabase:
    """Stands in for PostgreSQL: answers a ping while ``up`` is true and records when it is opened and closed."""

    def __init__(self) -> None:
        """Start reachable, with nothing recorded yet."""
        self.up = True
        self.events: list[str] = []

    async def open(self) -> None:
        """Record that the app opened the database."""
        self.events.append("open")

    async def close(self) -> None:
        """Record that the app closed the database."""
        self.events.append("close")

    async def ping(self) -> None:
        """Answer while up; otherwise fail the way the real database does."""
        if not self.up:
            raise DatabaseUnavailableError("OperationalError")

    def connection(self) -> AbstractAsyncContextManager[Connection]:
        """Refuse: code under unit test reaches stored data through a fake store, never through SQL."""
        raise AssertionError("a unit test must not open a database connection")


class FakeEmbedder:
    """Stands in for the embedding server: ``vector_of`` each text, every call recorded, and switches for a server
    that is down or answers with fewer vectors."""

    @staticmethod
    def vector_of(text: str) -> list[float]:
        """The vector this fake gives a text: made from the text alone, so a test can tell which text it is of."""
        return [float(zlib.crc32(text.encode("utf-8"))), 1.0]

    def __init__(self) -> None:
        """Start reachable and correct, with nothing recorded yet."""
        self.space = EmbeddingSpace.from_settings(EMBEDDING)
        self.calls: list[list[str]] = []
        self.up = True
        self.error: Exception | None = None
        self.drop_last = False

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Record the texts and return their vectors; raise ``error`` instead when it is set."""
        if self.error is not None:
            raise self.error
        self.calls.append(list(texts))
        vectors = [self.vector_of(text) for text in texts]
        return vectors[:-1] if self.drop_last else vectors

    async def aembed_query(self, text: str) -> list[float]:
        """Return the vector of one text."""
        return (await self.aembed_documents([text]))[0]

    async def ping(self) -> None:
        """Answer while up; otherwise fail the way the real client does when the server cannot be reached."""
        if not self.up:
            raise EmbeddingServiceUnavailableError("ConnectError")


class FakeReranker:
    """Stands in for the rerank server: scores each passage by ``scores`` (keyed by passage text, 0.0 for any other
    text), records every call, and has switches for a server that is down or fails."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        """Start reachable, scoring by ``scores``, with nothing recorded yet."""
        self.scores = scores or {}
        self.calls: list[tuple[str, list[str]]] = []
        self.up = True
        self.error: Exception | None = None

    async def ascore(self, query: str, texts: list[str]) -> list[float]:
        """Record the question and the texts, then return their scores in the same order; raise ``error`` instead
        when it is set."""
        if self.error is not None:
            raise self.error
        self.calls.append((query, list(texts)))
        return [self.scores.get(text, 0.0) for text in texts]

    async def ping(self) -> None:
        """Answer while up; otherwise fail the way the real client does when the server cannot be reached."""
        if not self.up:
            raise RerankServiceUnavailableError("ConnectError")


# The coverage of a course whose 12 chunks all have a vector in the configured space.
EMBEDDED = Coverage(chunks=12, vectors=12)
PASSAGE = Passage(
    chunk_id="c1",
    section_id="1",
    source_file="rules.pdf",
    page_start=1,
    page_end=1,
    text="Roll two dice.",
    score=0.9,
    origin="course",
)


class FakeSearchStore:
    """Stands in for the database: a fully embedded course whose passages are given closest first, as the real
    store returns them, and a record of what each search asked for."""

    def __init__(
        self, passages: list[Passage], coverage: Coverage = EMBEDDED, by_words: list[Passage] | None = None
    ) -> None:
        """Hold the passages every search by meaning returns, those a search by words alone returns (best match
        first, none by default) and the coverage every course has."""
        self.passages = passages
        self.by_words = by_words or []
        self.course_coverage = coverage
        self.asked_k: list[int] = []
        self.hybrid_queries: list[HybridQuery] = []
        # The learner each search was for, in call order; None for a search of the course material only.
        self.asked_learners: list[UUID | None] = []

    async def coverage(self, course_id: str, space: EmbeddingSpace) -> Coverage:
        """Return the coverage set for this test, whatever the course."""
        return self.course_coverage

    async def nearest(
        self, course_id: str, space: EmbeddingSpace, vector: list[float], k: int, learner_id: UUID | None
    ) -> list[Passage]:
        """Record ``k`` and the learner, and return the first ``k`` passages."""
        self.asked_k.append(k)
        self.asked_learners.append(learner_id)
        return self.passages[:k]

    async def hybrid(self, course_id: str, space: EmbeddingSpace, query: HybridQuery, learner_id: UUID | None) -> Fused:
        """Record the query and return, as the real store does, the first ``query.k`` passages that reach the lowest
        score, counting every passing passage as found by meaning and by words."""
        self.hybrid_queries.append(query)
        self.asked_learners.append(learner_id)
        passing = [p for p in self.passages if p.score is not None and p.score >= query.min_score]
        return Fused(passages=passing[: query.k], by_meaning=len(passing), by_words=len(passing))

    async def lexical(self, course_id: str, text: str, k: int, learner_id: UUID | None) -> list[Passage]:
        """Return the first ``k`` passages found by words, as the real store does: best match first, no score."""
        self.asked_learners.append(learner_id)
        return self.by_words[:k]


def scored_passages(*scores: float) -> list[Passage]:
    """Passages with the given scores, closest first, each with its own chunk id."""
    return [replace(PASSAGE, chunk_id=f"c{i}", score=score) for i, score in enumerate(scores, start=1)]


def responses_api_reply(content: list[dict[str, object]]) -> dict[str, object]:
    """Return the body the OpenAI Responses API sends back for one assistant message with these content blocks,
    e.g. ``[{"type": "output_text", "text": "...", "annotations": []}]`` or ``[{"type": "refusal", "refusal": "..."}]``.
    """
    return {
        # Unique, as the provider makes it: an agent keeps its messages by id, and an equal id replaces a message.
        "id": f"resp_{uuid4().hex}",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-5.4-mini",
        "output": [
            {"type": "message", "id": "msg_unit", "role": "assistant", "status": "completed", "content": content}
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 5,
            "output_tokens": 3,
            "total_tokens": 8,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def tool_calls_reply(*calls: tuple[str, dict[str, object]]) -> dict[str, object]:
    """Return the body the OpenAI Responses API sends back when the model asks for these tool calls, each given as
    (tool name, arguments)."""
    body = responses_api_reply([])
    body["output"] = [
        {
            "type": "function_call",
            "id": f"fc_{uuid4().hex}",
            "call_id": f"call_{uuid4().hex}",
            "name": name,
            "arguments": json.dumps(arguments),
            "status": "completed",
        }
        for name, arguments in calls
    ]
    return body


def json_reply(reply: dict[str, object]) -> dict[str, object]:
    """Return the body of a structured reply: one message whose text is ``reply`` as JSON."""
    return responses_api_reply([{"type": "output_text", "text": json.dumps(reply), "annotations": []}])


# One answer of a scripted provider: a ready body, or a function that makes it from the request it answers.
type ScriptStep = dict[str, object] | Callable[[dict[str, Any]], dict[str, object]]


def two_part_reply(commentary: str, final: str) -> dict[str, object]:
    """Return the body of a reply in two parts, marked by the provider as commentary and as the final answer."""
    marked = {"commentary": commentary, "final_answer": final}
    output = [
        {
            "type": "message",
            "id": f"msg_{phase}",
            "role": "assistant",
            "status": "completed",
            "phase": phase,
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
        for phase, text in marked.items()
    ]
    return responses_api_reply([]) | {"output": output}


class ScriptedProvider:
    """Answers the calls of an agent's run with a script, one step per call, the way the OpenAI Responses API does,
    and keeps the body of every request. When the script is over, its last step is repeated."""

    def __init__(self, *steps: ScriptStep) -> None:
        """Keep the script; no request has come yet."""
        self.steps = steps
        self.requests: list[dict[str, Any]] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        """Keep the request and answer it with the step of its place."""
        body = json.loads(request.content)
        self.requests.append(body)
        step = self.steps[min(len(self.requests), len(self.steps)) - 1]
        return httpx2.Response(200, json=step(body) if callable(step) else step)

    def model(self, settings: Settings) -> BaseChatModel:
        """Return the app's real chat model, whose calls this provider answers instead of the network."""
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))
        return build_chat_model(settings.llm.chat, settings, client)


def tool_outputs(request: dict[str, Any]) -> list[str]:
    """Return the text of every tool result the model is shown in this request, in the order shown."""
    return [item["output"] for item in request["input"] if item.get("type") == "function_call_output"]


class FakeChatModel(BaseChatModel):
    """Stands in for the answer model: records the messages of every call and replies with ``reply``, or raises
    ``error`` instead when it is set."""

    reply: str = "Roll two dice."
    error: Exception | None = None
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        """Name this model in LangChain's own records."""
        return "fake-chat-model"

    def with_structured_output(
        self, schema: dict[str, object] | type, *, include_raw: bool = False, **kwargs: object
    ) -> Runnable[LanguageModelInput, dict[str, object] | BaseModel]:
        """Return a runnable that fails when called: this fake replies with plain text only, so a test of structured
        replies uses the real client with a mock transport instead. The app builds its structured runnable at
        startup, so this method must work even when the test never asks a grounded question."""

        def refuse(_messages: LanguageModelInput) -> dict[str, object] | BaseModel:
            """Fail loudly, naming the fake, instead of answering in a form it cannot honour."""
            raise AssertionError("FakeChatModel gives plain text only; test structured replies on the real client")

        return RunnableLambda(refuse)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        """Record the messages, then raise ``error`` or reply with ``reply``."""
        self.calls.append(list(messages))
        if self.error is not None:
            raise self.error
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.reply))])


class FakeDecisionModel(BaseDecisionModel):
    """Stands in for the guard's classifier: records every request and answers with ``route`` and ``injection``.
    Unless a test sets them, every message goes to the tutor as harmless."""

    model: str = "fake-decision-model"
    route: str = "tutor"
    injection: float = 0.0
    states: list[Any] = Field(default_factory=list)

    @property
    def _provider(self) -> str:
        """Name this model in LangChain's own records."""
        return "fake"

    def _classify(self, state: State, questions: dict[str, Question]) -> ClassifierResponse:
        """Record the state and answer every question."""
        self.states.append(state)
        return ClassifierResponse.model_validate(
            {
                "model": self.model,
                "answers": {
                    name: {"type": "noul", "noul": self.injection}
                    if question.type == "noul"
                    else {
                        "type": "choice",
                        "choice": self.route,
                        "probabilities": {self.route: 1.0},
                        "confidence": 1.0,
                    }
                    for name, question in questions.items()
                },
            }
        )


def passing_guard() -> EntryGuard:
    """Return the app's real guard on a classifier that lets every message through."""
    return EntryGuard(FakeDecisionModel(), GuardSettings(), NoOpTracer())


class FakeCourseWriter:
    """One course's writes into a ``FakeCorpusStore``, recorded as events."""

    def __init__(self, store: FakeCorpusStore, course_id: str) -> None:
        """Write into ``store`` for ``course_id`` only."""
        self._store = store
        self._course_id = course_id
        self._documents = store.documents.setdefault(course_id, {})
        self._vectors = store.vectors.setdefault(course_id, {})

    async def stored(self) -> StoredCourse:
        """Return the stored editions of the course and its chunks without a vector."""
        return self._store.stored_course(self._course_id)

    async def save_course(self, title: str, language: str) -> None:
        """Keep the course's title and language."""
        self._store.courses[self._course_id] = (title, language)

    async def delete_documents(self, source_files: Sequence[str]) -> None:
        """Forget these documents and the vectors of chunks no stored document has any more, as the database's
        cascade does; an empty list is recorded too, so a test sees what the service asked for."""
        self._store.events.append(("delete", self._course_id, tuple(source_files)))
        for file in source_files:
            self._documents.pop(file, None)
        kept = {chunk.id for document in self._documents.values() for chunk in document.chunks}
        for chunk_id in self._vectors.keys() - kept:
            del self._vectors[chunk_id]

    async def insert_document(self, document: PreparedDocument) -> None:
        """Keep the document; storing one twice is an error, as the primary key makes it in the database."""
        file = document.source.file
        self._store.events.append(("insert", self._course_id, file))
        if file in self._documents:
            raise AssertionError(f"{file} is already stored")
        self._documents[file] = document

    async def insert_vectors(self, vectors: Sequence[tuple[str, list[float]]]) -> None:
        """Keep the vectors; a vector for a chunk that is not stored, or a second one, is an error, as the keys of
        the vector table make it in the database. An empty list is recorded too."""
        self._store.events.append(("vectors", self._course_id, tuple(chunk_id for chunk_id, _ in vectors)))
        stored = {chunk.id for document in self._documents.values() for chunk in document.chunks}
        for chunk_id, vector in vectors:
            if chunk_id not in stored or chunk_id in self._vectors:
                raise AssertionError(f"no vector can be stored for chunk {chunk_id}")
            self._vectors[chunk_id] = vector

    async def counts(self) -> CorpusCounts:
        """Count from what is stored, the way the database would."""
        return self._store.count(self._course_id)

    async def vector_count(self) -> int:
        """Count the course's stored vectors, the way the database would."""
        return self._store.count_vectors(self._course_id)


class FakeCorpusStore:
    """Keeps prepared documents and vectors per course in memory; a writer block that fails leaves nothing behind.

    ``before_write`` runs when a writer opens, after the ingestion read what is stored and computed its vectors:
    a test uses it to play another ingestion that changed the course meanwhile.
    """

    def __init__(self) -> None:
        """Start empty."""
        self.documents: dict[str, dict[str, PreparedDocument]] = {}
        self.vectors: dict[str, dict[str, list[float]]] = {}
        self.courses: dict[str, tuple[str, str]] = {}
        self.events: list[tuple[object, ...]] = []
        self.spaces: list[str] = []
        self.writers_opened = 0
        self.before_write: Callable[[], None] | None = None

    @asynccontextmanager
    async def course_writer(self, course_id: str, space: EmbeddingSpace) -> AsyncGenerator[FakeCourseWriter]:
        """Lend a writer; an exception restores the course's documents and vectors as they were, like a rollback."""
        if self.before_write is not None:
            self.before_write()
        self.writers_opened += 1
        self.spaces.append(space.id)
        documents_before = dict(self.documents.get(course_id, {}))
        vectors_before = dict(self.vectors.get(course_id, {}))
        try:
            yield FakeCourseWriter(self, course_id)
        except BaseException:
            self.documents[course_id] = documents_before
            self.vectors[course_id] = vectors_before
            raise

    async def stored(self, course_id: str, space: EmbeddingSpace) -> StoredCourse:
        """Return what is stored for the course, outside any writer."""
        self.spaces.append(space.id)
        return self.stored_course(course_id)

    async def counts(self, course_id: str) -> CorpusCounts:
        """Count what is stored for the course."""
        return self.count(course_id)

    def stored_course(self, course_id: str) -> StoredCourse:
        """The stored editions of the course and the ids of its stored chunks that have no vector."""
        documents = self.documents.get(course_id, {})
        vectors = self.vectors.get(course_id, {})
        return StoredCourse(
            editions={file: document.edition for file, document in documents.items()},
            chunks_without_vectors=frozenset(
                chunk.id for document in documents.values() for chunk in document.chunks if chunk.id not in vectors
            ),
        )

    def count(self, course_id: str) -> CorpusCounts:
        """Count documents, headed sections, objectives and chunks of the course."""
        documents = self.documents.get(course_id, {}).values()
        return CorpusCounts(
            documents=len(documents),
            sections=sum(1 for d in documents for s in d.structure.sections if s.id is not None),
            learning_objectives=sum(len(d.structure.objectives) for d in documents),
            chunks=sum(len(d.chunks) for d in documents),
        )

    async def vector_count(self, course_id: str, space: EmbeddingSpace) -> int:
        """Count the course's stored vectors outside any writer, recording the space asked for."""
        self.spaces.append(space.id)
        return self.count_vectors(course_id)

    def count_vectors(self, course_id: str) -> int:
        """Count the course's stored vectors."""
        return len(self.vectors.get(course_id, {}))


class FakeLearnerStore:
    """Keeps learners in memory by the hash of their key, as the learners table does."""

    def __init__(self) -> None:
        """Start without learners."""
        self.by_hash: dict[str, UUID] = {}

    async def add(self, key_sha256: str) -> UUID:
        """Store a learner under the key hash and return a new id."""
        learner_id = uuid4()
        self.by_hash[key_sha256] = learner_id
        return learner_id

    async def find(self, key_sha256: str) -> UUID | None:
        """Return the learner stored under the key hash, if any."""
        return self.by_hash.get(key_sha256)

    async def remove(self, learner_id: UUID) -> bool:
        """Forget the learner and tell whether it was stored."""
        hashes = [key_hash for key_hash, stored in self.by_hash.items() if stored == learner_id]
        for key_hash in hashes:
            del self.by_hash[key_hash]
        return bool(hashes)


class FakeConversationStore:
    """Keeps conversations in memory with the rules of the real store's statements: a conversation is found only for
    its own learner and course, and only the turn that holds the reservation ends it. That PostgreSQL gives a
    reservation to one of two simultaneous messages, and that it runs out, is checked on the real one."""

    def __init__(self) -> None:
        """Start without conversations."""
        # Owner, course, answered messages, each agent's checkpoint, the token of the message being answered and
        # the last exchanges.
        self.owners: dict[UUID, tuple[UUID, str]] = {}
        self.turns: dict[UUID, int] = {}
        self.checkpoints: dict[tuple[UUID, str], str] = {}
        self.reserved: dict[UUID, UUID] = {}
        self.recent: dict[UUID, tuple[Exchange, ...]] = {}

    async def state(self, learner_id: UUID, course_id: str, conversation_id: UUID) -> ConversationState | None:
        """Return the state of the learner's conversation in the course, if there is one."""
        if self.owners.get(conversation_id) != (learner_id, course_id):
            return None
        return ConversationState(
            self.turns[conversation_id], conversation_id in self.reserved, self.recent.get(conversation_id, ())
        )

    async def start(self, learner_id: UUID, course_id: str, agent: Agent) -> Turn:
        """Add a conversation reserved for its first message."""
        conversation_id = uuid4()
        self.owners[conversation_id] = (learner_id, course_id)
        self.turns[conversation_id] = 0
        self.reserved[conversation_id] = uuid4()
        return Turn(conversation_id, self.reserved[conversation_id], agent, None)

    async def reserve(
        self, learner_id: UUID, course_id: str, conversation_id: UUID, agent: Agent, max_turns: int
    ) -> Turn | None:
        """Reserve a conversation that is the learner's, free and not full."""
        state = await self.state(learner_id, course_id, conversation_id)
        if state is None or state.busy or state.turns >= max_turns:
            return None
        self.reserved[conversation_id] = uuid4()
        checkpoint = self.checkpoints.get((conversation_id, agent))
        return Turn(conversation_id, self.reserved[conversation_id], agent, checkpoint)

    async def complete(self, turn: Turn, checkpoint_id: str, exchange: Exchange) -> bool:
        """Count the turn, keep its exchange among the last two and move its agent on, if the turn still holds the
        reservation."""
        if self.reserved.get(turn.conversation_id) != turn.token:
            return False
        del self.reserved[turn.conversation_id]
        self.turns[turn.conversation_id] += 1
        self.checkpoints[turn.conversation_id, turn.agent] = checkpoint_id
        self.recent[turn.conversation_id] = (*self.recent.get(turn.conversation_id, ()), exchange)[-2:]
        return True

    async def abandon(self, turn: Turn) -> None:
        """Free the conversation, and forget it when nothing was answered in it."""
        if self.reserved.get(turn.conversation_id) != turn.token:
            return
        del self.reserved[turn.conversation_id]
        if self.turns[turn.conversation_id] == 0:
            del self.owners[turn.conversation_id], self.turns[turn.conversation_id]


def histories() -> InMemorySaver:
    """The agents' histories, kept in memory. They go through the serializer the running app uses, so what an agent
    reads back has the form it has after PostgreSQL."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STORED_TYPES))


def conversation_memory() -> Conversations:
    """Conversations and their histories in memory, for tests that build an agent without the app."""
    return Conversations(FakeConversationStore(), histories(), max_turns=20)


class FakePageReader:
    """OCR that reads the pages it is given from a list of texts, as OCRmyPDF does, and records every call.

    ``texts`` holds what OCR would read on each page of the file, from page 1; an empty string is a page OCR cannot
    read. Without ``texts`` it reads nothing at all. ``available`` False makes the tool missing, ``failing`` makes
    every run fail as a whole.
    """

    engine = "fake-ocr 1.0"

    def __init__(self, texts: Sequence[str] | None = None, *, available: bool = True, failing: bool = False) -> None:
        """Keep what each page would read as and how the tool behaves; no call is made yet."""
        self.texts = list(texts) if texts is not None else None
        self.is_available = available
        self.failing = failing
        self.calls: list[tuple[int, ...]] = []

    def available(self) -> bool:
        """Say whether the tool is installed, as configured."""
        return self.is_available

    def read_pages(self, data: bytes, pages: Sequence[int]) -> bytes:
        """Record the pages asked for and return a PDF whose asked pages carry their OCR text; the other pages, like
        the ones OCR could not read, come back without text, which the caller must not mistake for OCR output."""
        self.calls.append(tuple(pages))
        if not self.is_available or self.failing:
            raise OcrUnavailableError("the fake OCR tool cannot run")
        page_count = len(pypdfium2.PdfDocument(data))
        texts = self.texts or [""] * page_count
        return pdf_bytes([texts[number - 1] if number in pages else "" for number in range(1, page_count + 1)])


class FakeUploadStore:
    """Keeps uploads in memory with the rules the database enforces: an upload is found only for its own learner,
    and the same bytes from one learner in one course are stored once."""

    def __init__(self) -> None:
        """Start without uploads."""
        # Each stored upload with its learner, the hash of its bytes and what the service prepared.
        self.stored: list[tuple[UUID, str, Upload, PreparedUpload]] = []

    async def find_same(self, course_id: str, learner_id: UUID, sha256: str) -> Upload | None:
        """Return the learner's upload of these bytes in the course, if any."""
        for owner, digest, upload, _prepared in self.stored:
            if (owner, digest, upload.course_id) == (learner_id, sha256, course_id):
                return upload
        return None

    async def add(
        self,
        course_id: str,
        learner_id: UUID,
        file_name: str,
        prepared: PreparedUpload,
        vectors: Sequence[list[float]],
        space: EmbeddingSpace,
    ) -> Upload | None:
        """Store the upload unless the learner already has these bytes in the course; one vector per chunk is
        required, as the real store requires."""
        if await self.find_same(course_id, learner_id, prepared.sha256) is not None:
            return None
        assert len(vectors) == len(prepared.chunks), "the service gave the store a wrong number of vectors"
        upload = Upload(
            upload_id=prepared.upload_id,
            course_id=course_id,
            file_name=file_name,
            status=upload_status(prepared.pages_without_text),
            page_count=prepared.page_count,
            pages_without_text=list(prepared.pages_without_text),
            ocr_pages=list(prepared.ocr_pages),
            ocr_engine=prepared.ocr_engine,
            chunks=len(prepared.chunks),
        )
        self.stored.append((learner_id, prepared.sha256, upload, prepared))
        return upload

    async def list(self, learner_id: UUID) -> list[Upload]:
        """Return the learner's uploads in the order they were stored."""
        return [upload for owner, _digest, upload, _prepared in self.stored if owner == learner_id]

    async def get(self, learner_id: UUID, upload_id: UUID) -> Upload | None:
        """Return the learner's upload with this id, if the learner has it."""
        for upload in await self.list(learner_id):
            if upload.upload_id == upload_id:
                return upload
        return None

    async def remove(self, learner_id: UUID, upload_id: UUID) -> bool:
        """Forget the learner's upload and tell whether the learner had it."""
        kept = [row for row in self.stored if (row[0], row[2].upload_id) != (learner_id, upload_id)]
        removed = len(kept) < len(self.stored)
        self.stored = kept
        return removed


class FakeExamStore:
    """Keeps banks, sessions and answers in memory with the rules the database tables enforce: a question missing
    from a new bank is retired and stays readable, a session is found only for its own learner, and a question of
    a session holds at most one answer (a second one is not stored)."""

    def __init__(self) -> None:
        """Start empty."""
        self.items: dict[str, dict[str, StoredItem]] = {}
        self.retired: dict[str, set[str]] = {}
        # Session id -> (learner, course, question ids in order).
        self.sessions: dict[UUID, tuple[UUID, str, tuple[str, ...]]] = {}
        # (session id, question id) -> (answer, objective), in the order the answers were stored.
        self.answers: dict[tuple[UUID, str], tuple[StoredAnswer, str]] = {}

    async def replace_bank(self, course_id: str, items: Sequence[BankItem]) -> int:
        """Store the questions in order, retire the stored ones not among them, and count the offered ones."""
        stored = self.items.setdefault(course_id, {})
        new_ids = [item.id for item in items]
        self.retired[course_id] = set(stored) - set(new_ids)
        kept = {item_id: stored[item_id] for item_id in self.retired[course_id]}
        fresh = {
            item.id: StoredItem(
                item_id=item.id,
                stem=item.stem,
                options=tuple(StoredOption(id=option.id, text=option.text) for option in item.options),
                keys=frozenset(item.keys),
                objective_id=item.objective_id,
            )
            for item in items
        }
        self.items[course_id] = {**fresh, **kept}
        return len(fresh)

    async def active_items(self, course_id: str) -> list[StoredItem]:
        """Return the questions of the course that are not retired, in bank order."""
        retired = self.retired.get(course_id, set())
        return [item for item_id, item in self.items.get(course_id, {}).items() if item_id not in retired]

    async def create_session(self, learner_id: UUID, course_id: str, item_ids: Sequence[str]) -> UUID:
        """Store a session of the learner and return a new id."""
        session_id = uuid4()
        self.sessions[session_id] = (learner_id, course_id, tuple(item_ids))
        return session_id

    async def session(self, learner_id: UUID, session_id: UUID) -> SessionState | None:
        """Return the session only to the learner it belongs to."""
        found = self.sessions.get(session_id)
        if found is None or found[0] != learner_id:
            return None
        _, course_id, item_ids = found
        return SessionState(
            course_id=course_id,
            items=tuple(self.items[course_id][item_id] for item_id in item_ids),
            answers={item_id: answer for (owner, item_id), (answer, _) in self.answers.items() if owner == session_id},
        )

    async def save_answer(
        self, session_id: UUID, item_id: str, answer: StoredAnswer, objective_id: str
    ) -> StoredAnswer:
        """Keep the first answer of a question and return the one the session holds."""
        stored, _ = self.answers.setdefault((session_id, item_id), (answer, objective_id))
        return stored

    async def progress(self, learner_id: UUID, course_id: str) -> list[ObjectiveCount]:
        """Sum the learner's answers in the course per objective, ordered by objective id."""
        counts: dict[str, list[int]] = {}
        for (session_id, _), (answer, objective_id) in self.answers.items():
            owner, course, _ = self.sessions[session_id]
            if owner == learner_id and course == course_id:
                count = counts.setdefault(objective_id, [0, 0])
                count[0] += 1
                count[1] += int(answer.correct)
        return [ObjectiveCount(objective_id, *counts[objective_id]) for objective_id in sorted(counts)]


class FakeGlossaryStore:
    """Stands in for the glossary table: each course's terms, found by any of their names as the real store does."""

    def __init__(self) -> None:
        """Start without any course."""
        self.terms: dict[str, tuple[GlossaryTerm, ...]] = {}

    async def replace_terms(self, course_id: str, terms: Sequence[GlossaryTerm]) -> int:
        """Keep ``terms`` as the whole glossary of the course."""
        self.terms[course_id] = tuple(terms)
        return len(terms)

    async def find(self, course_id: str, name: str) -> FoundTerm | None:
        """Return the course's term that has this name."""
        for term in self.terms.get(course_id, ()):
            if name_key(name) in term.names:
                return FoundTerm(
                    term_id=term.names[0], term=term.term, definition=term.definition, source_file=term.source_file
                )
        return None


@pytest.fixture(autouse=True)
def fresh_logging() -> Generator[None]:
    """Forget the logging configuration after each test.

    Building the app points the process-wide logger at the output pytest captures for that one test. Without the
    reset, a later test that logs without building the app would write to that closed output and fail, or pass,
    depending on the order of the tests.
    """
    yield
    structlog.reset_defaults()


@pytest.fixture
def settings() -> Settings:
    """Valid settings with a placeholder password; explicit values win over any APP_* variables in the shell."""
    return Settings(
        db=DbSettings(password=SecretStr("unit-test-password")),
        progress_role=ProgressRoleSettings(password=SecretStr("unit-test-progress-password")),
        embedding=EMBEDDING,
        embedding_service=EMBEDDING_SERVICE,
        rerank=RERANK,
        llm=LLM,
        openai=OPENAI,
        admin=AdminSettings(api_key=SecretStr(ADMIN_KEY)),
        # Not the default, so that a test of the threshold does not depend on the value the app is delivered with.
        guard=GuardSettings(injection_threshold=0.5),
    )


@pytest.fixture
def fake_db() -> FakeDatabase:
    """A fresh, reachable fake database for one test."""
    return FakeDatabase()


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    """A fresh, reachable fake embedder for one test."""
    return FakeEmbedder()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    """A fresh, reachable fake reranker for one test, scoring every text 0.0 until a test sets its scores."""
    return FakeReranker()


@pytest.fixture
def fake_chat_model() -> FakeChatModel:
    """A fresh fake answer model for one test, replying with a fixed text."""
    return FakeChatModel()


@pytest.fixture
def fake_decision_model() -> FakeDecisionModel:
    """A fresh classifier for one test that lets every message through to the tutor."""
    return FakeDecisionModel()


@pytest.fixture
def fake_store() -> FakeCorpusStore:
    """A fresh, empty corpus store for one test."""
    return FakeCorpusStore()


@pytest.fixture
def anyio_backend() -> str:
    """Run tests marked ``anyio`` on asyncio, the loop the app server uses; anyio comes with the web framework."""
    return "asyncio"


@pytest.fixture
def fake_exam_store() -> FakeExamStore:
    """A fresh, empty store of banks, sessions and answers for one test."""
    return FakeExamStore()


@pytest.fixture
def fake_glossary_store() -> FakeGlossaryStore:
    """A fresh glossary store without any course for one test."""
    return FakeGlossaryStore()


@pytest.fixture
def fake_learner_store() -> FakeLearnerStore:
    """A fresh store without learners for one test."""
    return FakeLearnerStore()


@pytest.fixture
def fake_upload_store() -> FakeUploadStore:
    """A fresh store without uploads for one test."""
    return FakeUploadStore()


@pytest.fixture
def fake_page_reader() -> FakePageReader:
    """OCR that is installed and reads nothing, so pages without a text layer stay without text."""
    return FakePageReader()
