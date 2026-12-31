"""Composition root: the one place where the app's parts are built from the settings and wired together."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from importlib.metadata import version
from typing import Any

import httpx2
import structlog
from fastapi import FastAPI
from langchain_core.decisions import BaseDecisionModel
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor
from opentelemetry.instrumentation.propagators import TraceResponsePropagator, set_global_response_propagator
from opentelemetry.sdk.trace import TracerProvider

from study_assistant.answer.service import Answerer
from study_assistant.api.admin import admin_router
from study_assistant.api.ask import ask_router
from study_assistant.api.auth import learner_dependency, optional_learner_dependency
from study_assistant.api.chat import chat_router
from study_assistant.api.config import config_router
from study_assistant.api.courses import courses_router
from study_assistant.api.examiner import examiner_router
from study_assistant.api.exams import exams_router
from study_assistant.api.health import health_router
from study_assistant.api.messages import messages_router
from study_assistant.api.middleware import REQUEST_ID_HEADER, RequestIdMiddleware, add_request_id
from study_assistant.api.search import search_router
from study_assistant.api.uploads import uploads_router
from study_assistant.conversations.repository import PostgresCheckpoints, PostgresConversationStore
from study_assistant.conversations.service import Conversations, ConversationStore
from study_assistant.courses.registry import load_courses
from study_assistant.db import Database, PostgresDatabase
from study_assistant.embed.base import Embedder
from study_assistant.embed.remote import RemoteEmbedder
from study_assistant.errors import install_error_handlers
from study_assistant.examiner.service import Examiner
from study_assistant.exams.progress_sql import PostgresProgressQueries, ProgressQueries
from study_assistant.exams.repository import PostgresExamStore
from study_assistant.exams.service import ExamService, ExamStore
from study_assistant.explain.service import Explainer
from study_assistant.glossary.repository import GlossaryStore, PostgresGlossaryStore
from study_assistant.guard.service import EntryGuard
from study_assistant.ingest.chunker import ChunkSize
from study_assistant.ingest.repository import PostgresCorpusStore
from study_assistant.ingest.service import CorpusStore, CourseIngestor
from study_assistant.learners.repository import PostgresLearnerStore
from study_assistant.learners.service import Learners, LearnerStore
from study_assistant.llm.providers import build_chat_model, build_decision_model
from study_assistant.logging_setup import configure_logging
from study_assistant.retrieval.repository import PostgresSearchStore, SearchStore
from study_assistant.retrieval.rerank import RemoteReranker, Reranker
from study_assistant.retrieval.service import CourseSearch
from study_assistant.settings import Settings
from study_assistant.tracing import TRACER_NAME
from study_assistant.tutor.service import STORED_TYPES, Tutor
from study_assistant.uploads.ocr import OcrmypdfReader, PageReader
from study_assistant.uploads.repository import PostgresUploadStore
from study_assistant.uploads.service import Uploads, UploadStore

DISTRIBUTION_NAME = "study-assistant"


def build_app(
    settings: Settings,
    database: Database | None = None,
    store: CorpusStore | None = None,
    embedder: Embedder | None = None,
    search_store: SearchStore | None = None,
    chat_model: BaseChatModel | None = None,
    reranker: Reranker | None = None,
    tracer_provider: TracerProvider | None = None,
    exam_store: ExamStore | None = None,
    learner_store: LearnerStore | None = None,
    upload_store: UploadStore | None = None,
    page_reader: PageReader | None = None,
    glossary_store: GlossaryStore | None = None,
    progress_queries: ProgressQueries | None = None,
    decision_model: BaseDecisionModel | None = None,
    conversation_store: ConversationStore | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> FastAPI:
    """Build the app from ``settings``: logging first, then the courses, the database, the models and the routes.

    The only thing read here is the enabled courses' manifests, so a bad manifest stops startup, and so do a chunk
    overlap that is not below the chunk size and a model provider the app does not know. Nothing reads the
    environment or connects anywhere: the database opens when the server starts, the embedding server is first
    called by an ingestion or a readiness check, and the model provider by the first question. Tests pass their own
    ``database``, corpus ``store``, ``embedder``, ``search_store``, ``chat_model``, ``reranker``, ``exam_store``,
    ``learner_store``, ``upload_store``, ``glossary_store``, ``progress_queries``, the guard's
    ``decision_model``, the ``conversation_store`` with its ``checkpointer`` and the OCR ``page_reader``; otherwise
    the app uses PostgreSQL, the embedding server, the model provider, the rerank server and OCRmyPDF with Tesseract
    as configured in ``settings``. A given ``chat_model`` plays every role that writes replies: the answers, the tutor
    and the examiner.
    The reranker is used only when the settings turn reranking on; otherwise none is made and a given one is unused.

    Every request is traced into ``tracer_provider``: the request itself, each database query, each call to the
    embedding server and the model provider, and the app's own stages (search, answer generation). The app shuts
    the provider down when the server stops, so the last spans are sent. Without a provider nothing is traced.
    """
    configure_logging(settings.log_level)
    app_version = version(DISTRIBUTION_NAME)
    courses = load_courses(settings.courses.manifest_dir, settings.courses.enabled)
    provider: trace.TracerProvider = tracer_provider if tracer_provider is not None else trace.NoOpTracerProvider()
    tracer = provider.get_tracer(TRACER_NAME, app_version)
    db = database if database is not None else PostgresDatabase(settings.db, provider)
    corpus = store if store is not None else PostgresCorpusStore(db)
    # The connections to the embedding server and the model provider belong to the app, which closes them when the
    # server stops. A client nobody uses opens no connection, so it is made even when tests pass both models.
    http_client = httpx2.AsyncClient(event_hooks={"request": [add_request_id]})
    # The httpx2 instrumentor shares its method with the httpx one, whose annotation names only httpx clients.
    HTTPX2ClientInstrumentor.instrument_client(http_client, tracer_provider=provider)  # type: ignore[arg-type]
    if embedder is None:
        embedder = RemoteEmbedder.from_settings(settings.embedding, settings.embedding_service, http_client)
    tutor_model = chat_model if chat_model is not None else build_chat_model(settings.llm.chat, settings, http_client)
    examiner_model = (
        chat_model if chat_model is not None else build_chat_model(settings.llm.examiner, settings, http_client)
    )
    if chat_model is None:
        chat_model = build_chat_model(settings.llm.answer, settings, http_client)
    if not settings.search.rerank:
        reranker = None
    elif reranker is None:
        reranker = RemoteReranker.from_settings(settings.rerank, http_client)
    size = ChunkSize(size=settings.ingest.chunk_size, overlap=settings.ingest.chunk_overlap)
    ingestor = CourseIngestor(corpus, embedder, settings.courses.source_dir, size)
    store_for_search = search_store if search_store is not None else PostgresSearchStore(db)
    search = CourseSearch(
        store_for_search,
        embedder,
        tracer,
        strategy=settings.search.strategy,
        window=settings.search.max_k,
        reranker=reranker,
    )
    # Reads every message before a model replies to it, whichever endpoint it comes through.
    if decision_model is None:
        decision_model = build_decision_model(settings.llm.guard, settings, http_client)
    guard = EntryGuard(decision_model, settings.guard, tracer)
    # The grounded mode searches with the same search that serves /v1/search, so its passages are those the search
    # quality is measured on.
    answerer = Answerer(chat_model, search, guard, settings.ask, settings.search, tracer)
    # An explanation of a wrong practice answer is written by the same model, from passages of the same search.
    explainer = Explainer(chat_model, search, settings.search, tracer)
    learners = Learners(learner_store if learner_store is not None else PostgresLearnerStore(db))
    exams = ExamService(exam_store if exam_store is not None else PostgresExamStore(db))
    glossary = glossary_store if glossary_store is not None else PostgresGlossaryStore(db)
    # What the tutor and the examiner remember of a learner's earlier messages.
    conversations = Conversations(
        conversation_store if conversation_store is not None else PostgresConversationStore(db),
        checkpointer if checkpointer is not None else PostgresCheckpoints(db, STORED_TYPES),
        settings.chat.max_turns,
    )
    # The tutor searches with the same search too, as one of its tools.
    tutor = Tutor(courses, tutor_model, search, glossary, guard, settings.chat, settings.search, conversations, tracer)
    # SQL the examiner's model writes runs on connections of its own, as a role that reads the progress views only.
    progress = (
        progress_queries
        if progress_queries is not None
        else PostgresProgressQueries(settings.db, settings.progress_role)
    )
    examiner = Examiner(courses, examiner_model, exams, progress, guard, settings.chat, conversations, tracer)
    if page_reader is None:
        page_reader = OcrmypdfReader(settings.uploads.ocr_languages.split("+"), settings.uploads.ocr_page_timeout_s)
    uploads = Uploads(
        upload_store if upload_store is not None else PostgresUploadStore(db),
        embedder,
        page_reader,
        size,
        tracer,
        max_bytes=settings.uploads.max_bytes,
        max_pages=settings.uploads.max_pages,
    )
    current_learner = learner_dependency(learners)
    # Search and ask work without a learner; with a learner's key they also use that learner's uploads.
    learner_or_none = optional_learner_dependency(learners)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        """Open the database when the server starts; close it and the HTTP connections when it stops, then send the
        spans still waiting."""
        await db.open()
        try:
            yield
        finally:
            await db.close()
            await http_client.aclose()
            if tracer_provider is not None:
                tracer_provider.shutdown()

    app = FastAPI(title="Study Assistant", version=app_version, lifespan=lifespan)
    # Every request gets an id and every error one envelope, including errors raised before any route runs.
    app.add_middleware(RequestIdMiddleware)
    install_error_handlers(app)
    # The request span is the outermost layer, so even a 500 written by the request-id middleware is traced. The
    # response carries the trace id in the standard "traceresponse" header, so a client can fetch the trace of any
    # answer, and the request id is kept on the request span, so a log line leads to its trace. The two spans the
    # server writes per response message would only repeat the request span.
    set_global_response_propagator(TraceResponsePropagator())
    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=provider,
        http_capture_headers_server_response=[REQUEST_ID_HEADER],
        exclude_spans=["receive", "send"],
    )
    app.include_router(health_router(db, embedder, reranker, page_reader))
    app.include_router(courses_router(courses, corpus, embedder.space))
    app.include_router(search_router(courses, search, settings.search, learner_or_none))
    app.include_router(ask_router(courses, answerer, learner_or_none))
    app.include_router(chat_router(courses, tutor, learner_or_none))
    app.include_router(examiner_router(courses, examiner, current_learner))
    app.include_router(messages_router(courses, guard, tutor, examiner, conversations, learner_or_none))
    app.include_router(exams_router(courses, exams, explainer, current_learner))
    app.include_router(uploads_router(courses, uploads, current_learner))
    app.include_router(
        admin_router(courses, ingestor, exams, glossary, learners, settings.courses.source_dir, settings.admin.api_key)
    )
    app.include_router(config_router(settings=settings, app_version=app_version))

    structlog.get_logger().info(
        "app_configured",
        app_version=app_version,
        git_commit=settings.git_commit,
        log_level=settings.log_level,
        courses=list(courses),
    )

    return app
