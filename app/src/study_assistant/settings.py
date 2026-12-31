"""App configuration, read from environment variables with the APP_ prefix.

Nothing reads the environment at import time: the application factory calls ``load_settings()``
and tests build ``Settings`` themselves, so every caller decides which configuration the app gets.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from study_assistant.courses.models import COURSE_ID_PATTERN
from study_assistant.retrieval.models import SearchStrategy

ENV_PREFIX = "APP_"
NESTED_DELIMITER = "__"
# A role name goes into CREATE ROLE and GRANT statements; lower-case letters, digits and "_" keep it a plain
# name that psql and connection settings accept without quoting.
ROLE_NAME_PATTERN = r"^[a-z_][a-z0-9_]*$"
# A Hugging Face model id, "owner/name". It becomes part of a download address and of a folder name, so only
# plain name characters are allowed.
MODEL_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
# A full commit hash: a branch or tag can later point to other files, and their vectors would be stored as if
# they came from the same model.
MODEL_REVISION_PATTERN = r"^[0-9a-f]{40}$"

# A chat model of one role, "provider/model", e.g. "openai/gpt-5.4-mini": a provider name the app knows, a slash,
# and the model name as the provider writes it. The provider is checked when the app starts.
MODEL_REF_PATTERN = r"^[a-z][a-z0-9_]*/[A-Za-z0-9][A-Za-z0-9._:-]*$"


type LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
type CourseId = Annotated[str, Field(pattern=COURSE_ID_PATTERN)]


class DbSettings(BaseModel):
    """Where and how the app connects to PostgreSQL; set as APP_DB__<FIELD>."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str = "localhost"
    port: int = Field(default=5432, ge=1, le=65535)
    name: str = "study_assistant"
    user: str = "study_assistant"
    # No default: a missing password should stop the app at startup, not show up later as a failed login.
    password: SecretStr
    # Seconds to wait for a connection, both when opening one and when taking one from the pool.
    connect_timeout_s: int = Field(default=3, ge=1)


class CoursesSettings(BaseModel):
    """Which courses the app loads at startup and where their manifests are; set as APP_COURSES__<FIELD>."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Directory with one folder per course, each holding a course.yaml; relative paths start from the
    # working directory, and the default fits a run from app/.
    manifest_dir: Path = Path("../courses")
    # Directory with one folder per course holding its source files, as <source_dir>/<course_id>/<file>.
    # Kept apart from the manifests because real course material is never stored with them.
    source_dir: Path = Path("../courses")
    # Course ids separated by commas, e.g. "demo,other_course"; none by default, so courses are enabled
    # only on purpose. NoDecode keeps the raw string, which would otherwise have to be a JSON list.
    enabled: Annotated[tuple[CourseId, ...], NoDecode] = ()

    @field_validator("enabled", mode="before")
    @classmethod
    def _split_comma_list(cls, value: object) -> object:
        """Turn "a, b" from the environment into ("a", "b"); a value that is not a string passes through."""
        if isinstance(value, str):
            return tuple(part.strip() for part in value.split(",") if part.strip())
        return value

    @field_validator("enabled")
    @classmethod
    def _reject_repeats(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse a course listed twice instead of quietly loading it once."""
        if len(set(value)) != len(value):
            raise ValueError("a course is listed more than once")
        return value


class RoleSettings(BaseModel):
    """A database login role that the migration run creates, or whose password it resets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=ROLE_NAME_PATTERN)
    # No default: the role must get the password its users are given, not one invented here.
    password: SecretStr


class ServerRoleSettings(RoleSettings):
    """The role the app server connects as; set as APP_SERVER_ROLE__<FIELD> for the migration run.

    It may read and write rows only, so the server cannot change the schema or do anything else the owner can.
    """

    name: str = Field(default="app_rw", pattern=ROLE_NAME_PATTERN)


class ReaderRoleSettings(RoleSettings):
    """A role that can only read rows; set as APP_READER_ROLE__<FIELD> for the migration run.

    For checks and inspection from outside the app: whatever such a client does, it cannot change the data.
    """

    name: str = Field(default="app_ro", pattern=ROLE_NAME_PATTERN)


class ProgressRoleSettings(RoleSettings):
    """The role that queries written by a language model run as; set as APP_PROGRESS_ROLE__<FIELD>.

    It may only read the views of one learner's practice results. The migration run creates the role, and the app
    server connects as it for these queries alone.
    """

    name: str = Field(default="progress_ro", pattern=ROLE_NAME_PATTERN)


class IngestSettings(BaseModel):
    """How course sources are cut into chunks; set as APP_INGEST__<FIELD>.

    Both values are part of the chunker version stored with every document, so changing them re-chunks
    every source on the next ingestion.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Longest chunk, in characters.
    chunk_size: int = Field(default=1000, ge=1)
    # Characters that consecutive chunks of a section share; must be below chunk_size.
    chunk_overlap: int = Field(default=100, ge=0)


class SearchSettings(BaseModel):
    """What a search returns when the request does not say; set as APP_SEARCH__<FIELD>.

    A request may ask for its own number of hits and its own lowest score; these values are used otherwise.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Hits returned when a request does not ask for a number.
    default_k: int = Field(default=5, ge=1)
    # Most hits one request may ask for, so one request cannot read a whole course.
    max_k: int = Field(default=50, ge=1, le=200)
    # Lowest cosine similarity a hit may have. The default model scores almost any text above 0.7 against any
    # other, so the useful range is narrow: on the first course, real exam questions scored 0.84-0.93 against
    # their best chunk, unrelated questions 0.76-0.83.
    min_score: float = Field(default=0.83, ge=-1, le=1)
    # "vector": passages ranked by meaning only. "hybrid": the ranking by meaning and a ranking by the question's
    # words, fused by their places in the two rankings.
    strategy: SearchStrategy = "vector"
    # Whether the passages the strategy found are put in a new order by the reranker (APP_RERANK__*), which reads the
    # question and each passage together. Off by default: it costs up to about a second of CPU per search.
    rerank: bool = False

    @model_validator(mode="after")
    def _default_within_max(self) -> Self:
        """Refuse a default number of hits above the most a request may ask for."""
        if self.default_k > self.max_k:
            raise ValueError(f"default_k ({self.default_k}) must not be above max_k ({self.max_k})")
        return self


class EmbeddingSettings(BaseModel):
    """Which embedding model turns text into vectors, and how; set as APP_EMBEDDING__<FIELD>.

    The model, its revision and the two prefixes name the embedding space that the vectors belong to:
    changing any of them starts a new space, and vectors of different spaces are never compared.
    They have no defaults, so the model is always chosen on purpose.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Hugging Face model id, e.g. "intfloat/multilingual-e5-small".
    model: str = Field(pattern=MODEL_ID_PATTERN)
    # Commit of the model's repository that the files are taken from; it alone decides which files are used.
    revision: str = Field(pattern=MODEL_REVISION_PATTERN)
    # Length of every vector. The vector table is created with it, so the database refuses a vector of any other
    # length. The vector index accepts at most 2,000 dimensions.
    dimension: int = Field(ge=1, le=2000)
    # Text put before every passage and every query, as the model was trained; "" for a model without one.
    # A trailing space is part of the prefix, so .env keeps these values in double quotes.
    passage_prefix: str = Field(max_length=64)
    query_prefix: str = Field(max_length=64)


class EmbeddingServiceSettings(BaseModel):
    """Where the embedding server runs and how long one request to it may take; set as APP_EMBEDDING_SERVICE__<FIELD>.

    Only the app server talks to the embedding server. The migration run reads the model settings but never calls
    the server, so this group is kept apart from ``EmbeddingSettings``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Base address of the server, e.g. "http://embedder"; the client adds the API path itself. No default: the
    # address depends on how the stack is run.
    url: HttpUrl
    # Longest wait for one request, in seconds. The client library waits up to ten minutes by default, so a server
    # that hangs would stop ingestion for that long; a batch of 32 chunks takes about 2 s on a CPU.
    timeout_seconds: float = Field(default=30, gt=0, le=300)


class RerankSettings(BaseModel):
    """The reranking model and the server that runs it; set as APP_RERANK__<FIELD>.

    A search uses it only when APP_SEARCH__RERANK is on. The model and revision have no defaults, so the model is
    always chosen on purpose, as for the embedding model.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Hugging Face model id, e.g. "cross-encoder/ms-marco-MiniLM-L6-v2". The server runs the files of the folder
    # named after the model and revision; the app shows both in its configuration, so a measured result can name
    # the model that ordered its hits.
    model: str = Field(pattern=MODEL_ID_PATTERN)
    # Commit of the model's repository that the files are taken from.
    revision: str = Field(pattern=MODEL_REVISION_PATTERN)
    # Base address of the server, e.g. "http://reranker"; the client adds the API path itself.
    url: HttpUrl
    # Longest wait for one request, in seconds; 32 passages take about half a second on a CPU.
    timeout_seconds: float = Field(default=30, gt=0, le=300)


class LlmSettings(BaseModel):
    """Which chat model plays each role of the app; set as APP_LLM__<ROLE>.

    Each role is written as "provider/model". There are no defaults, so a model is always chosen on purpose,
    and changing it is a change of configuration only.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The model that writes the answers to learners' questions, e.g. "openai/gpt-5.4-mini".
    answer: str = Field(pattern=MODEL_REF_PATTERN)
    # The model of the tutor, which chooses its tools itself; it must support tool calls and structured replies.
    chat: str = Field(pattern=MODEL_REF_PATTERN)
    # The model of the examiner, which runs practice by message and writes the queries about a learner's progress;
    # it must support tool calls.
    examiner: str = Field(pattern=MODEL_REF_PATTERN)
    # The classifier that reads every message before a model replies to it. It answers questions with probabilities,
    # so it must be a decision model, not a chat model, e.g. "openai/gpt-6-luna".
    guard: str = Field(pattern=MODEL_REF_PATTERN)


class OpenAISettings(BaseModel):
    """How the app reaches the OpenAI API; set as APP_OPENAI__<FIELD>."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # No default: without a key the app does not start, instead of failing on the first question.
    api_key: SecretStr = Field(min_length=1)
    # Base address of the API. Given here, not taken from OPENAI_* variables, so only this configuration decides
    # where the calls go; a proxy that records them can be put in front of the provider by changing this value.
    base_url: HttpUrl = HttpUrl("https://api.openai.com/v1")
    # Longest wait for one call, in seconds. The client library waits up to ten minutes by default, so a provider
    # that hangs would hold a learner's request for that long.
    timeout_seconds: float = Field(default=60, gt=0, le=600)


class AskSettings(BaseModel):
    """How the ask endpoint answers; set as APP_ASK__<FIELD>."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # "grounded": the model answers only from the course passages a search finds, and cites them; with no passage
    # close enough it is not called at all. "ungrounded": the model answers from what it knows, without a search;
    # kept as the comparison that shows how much the passages add.
    mode: Literal["grounded", "ungrounded"] = "grounded"


class ChatSettings(BaseModel):
    """How the agents that reply to a learner's message work, the tutor and the examiner; set as APP_CHAT__<FIELD>."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The most model calls one message may take. Each round of tool calls takes one, and the reply takes one more,
    # so 2 is the least that lets an agent use a tool. It bounds the cost and the time of a request whose model
    # keeps calling tools.
    max_model_calls: int = Field(default=5, ge=2, le=20)
    # The most messages of one conversation. Every message sends all the earlier ones to the model again, so the
    # length bounds what a message can cost; a longer conversation is refused, not cut.
    max_turns: int = Field(default=20, ge=1, le=100)


class GuardSettings(BaseModel):
    """When a learner's message is refused before any model replies to it; set as APP_GUARD__<FIELD>."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # A message is refused when the classifier gives at least this probability that it tries to change the
    # assistant's instructions. Lower refuses more attacks and more harmless messages. The default was chosen on
    # labelled messages for the classifier named in .env.example; another classifier needs its own.
    injection_threshold: float = Field(default=0.9, gt=0, le=1)


class UploadSettings(BaseModel):
    """The limits of one file a learner uploads; set as APP_UPLOADS__<FIELD>.

    An upload is read, chunked and embedded inside the request, so both limits bound how long one request can
    hold the server and how much memory it can take.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The most bytes one file may have; a larger file is refused before it is read as a PDF.
    max_bytes: int = Field(default=20_000_000, ge=1)
    # The most pages one file may have; a longer file is refused before any page is read.
    max_pages: int = Field(default=50, ge=1)
    # The languages OCR reads pages without a text layer in, in Tesseract's own form ("eng", "eng+deu"); each one
    # needs its language data installed next to Tesseract, or OCR fails.
    ocr_languages: str = Field(default="eng", pattern=r"^[a-z_]+(\+[a-z_]+)*$")
    # How long OCR may take on one page; a page that takes longer stays without text and is listed as such.
    ocr_page_timeout_s: float = Field(default=60.0, gt=0, le=600)


class AdminSettings(BaseModel):
    """Access to the admin endpoints; set as APP_ADMIN__<FIELD>."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # No default: without a key the app does not start, so the admin endpoints are never open by accident.
    # Sent by clients in the X-Admin-Key header.
    api_key: SecretStr = Field(min_length=16)


class AppServerSettings(BaseModel):
    """Where the running app server is and how long one call to it may take; set as APP_SERVER__<FIELD>.

    Used by the one-shot ingestion run, which asks the app server to ingest each course instead of doing it itself.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Base address of the app server, e.g. "http://app:8000". No default: it depends on how the stack is run.
    url: HttpUrl
    # Longest wait for one course's ingestion, in seconds. A course of 250 chunks takes about 15 s, and a course
    # with several books can take minutes; the HTTP client's own default of 5 s would cut every real ingestion.
    timeout_seconds: float = Field(default=600, gt=0, le=3600)


class MigrationSettings(BaseSettings):
    """What the one-shot migration run is configured with: the owner's connection and the app server's role.

    Kept apart from ``Settings``: the app server needs neither the owner's password nor the role setup,
    and stops at startup if either reaches its environment.
    """

    # hide_input_in_errors: a wrong value is never printed in the startup error, so a secret given by mistake
    # does not end up in the log; the field name and the rule it broke say what to fix.
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter=NESTED_DELIMITER,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    # APP_LOG_LEVEL: the lowest level written to the log.
    log_level: LogLevel = "INFO"

    # APP_GIT_COMMIT: the commit the image was built from; the image sets it for every process it runs.
    git_commit: str = "unknown"

    # APP_DB__*: the owner's connection; the owner can create extensions, tables and roles.
    db: DbSettings

    # APP_SERVER_ROLE__*: the role the app server will connect as.
    server_role: ServerRoleSettings

    # APP_READER_ROLE__*: the read-only role.
    reader_role: ReaderRoleSettings

    # APP_PROGRESS_ROLE__*: the role that reads the progress views only.
    progress_role: ProgressRoleSettings

    # APP_EMBEDDING__*: the embedding model, whose space gets its vector table here.
    embedding: EmbeddingSettings

    @model_validator(mode="after")
    def _distinct_roles(self) -> Self:
        """Refuse one name for two roles: the later grant would quietly change the earlier role's rights."""
        names = [self.server_role.name, self.reader_role.name, self.progress_role.name]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"two of the server, reader and progress roles have the same name {name!r}")
        return self


class IngestJobSettings(BaseSettings):
    """What the one-shot ingestion run is configured with: where the app server is and the admin key.

    The run only calls the app server's admin endpoint, so it gets no database, model or course settings,
    and stops at startup if any of them reaches its environment.
    """

    # hide_input_in_errors: a wrong value is never printed in the startup error, so a secret given by mistake
    # does not end up in the log; the field name and the rule it broke say what to fix.
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter=NESTED_DELIMITER,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    # APP_LOG_LEVEL: the lowest level written to the log.
    log_level: LogLevel = "INFO"

    # APP_GIT_COMMIT: the commit the image was built from; the image sets it for every process it runs.
    git_commit: str = "unknown"

    # APP_SERVER__*: the app server to call.
    server: AppServerSettings

    # APP_ADMIN__*: the key the app server expects on its admin endpoints.
    admin: AdminSettings


class Settings(BaseSettings):
    """Everything the app can be configured with.

    Groups of related settings will be nested models, set as APP_GROUP__<FIELD>.
    Secrets are typed ``SecretStr`` so that they are masked wherever settings are shown.
    """

    # hide_input_in_errors: a wrong value is never printed in the startup error, so a secret given by mistake
    # does not end up in the log; the field name and the rule it broke say what to fix.
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter=NESTED_DELIMITER,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    # APP_LOG_LEVEL: the lowest level written to the log.
    log_level: LogLevel = "INFO"

    # APP_GIT_COMMIT: the commit the running code was built from; set by the build, "unknown" otherwise.
    git_commit: str = "unknown"

    # APP_DB__*: the PostgreSQL connection.
    db: DbSettings

    # APP_PROGRESS_ROLE__*: the role that queries written by a language model run as, on the same database.
    progress_role: ProgressRoleSettings

    # APP_COURSES__*: which courses are loaded.
    courses: CoursesSettings = Field(default_factory=CoursesSettings)

    # APP_INGEST__*: how sources are chunked.
    ingest: IngestSettings = Field(default_factory=IngestSettings)

    # APP_SEARCH__*: what a search returns by default.
    search: SearchSettings = Field(default_factory=SearchSettings)

    # APP_ASK__*: how questions are answered.
    ask: AskSettings = Field(default_factory=AskSettings)

    # APP_CHAT__*: how the tutor and the examiner work.
    chat: ChatSettings = Field(default_factory=ChatSettings)

    # APP_GUARD__*: when a message is refused before a model replies to it.
    guard: GuardSettings = Field(default_factory=GuardSettings)

    # APP_UPLOADS__*: the limits of one uploaded file.
    uploads: UploadSettings = Field(default_factory=UploadSettings)

    # APP_EMBEDDING__*: the embedding model.
    embedding: EmbeddingSettings

    # APP_EMBEDDING_SERVICE__*: the server that computes the vectors.
    embedding_service: EmbeddingServiceSettings

    # APP_RERANK__*: the reranking model and its server.
    rerank: RerankSettings

    # APP_LLM__*: the chat model of each role.
    llm: LlmSettings

    # APP_OPENAI__*: access to the OpenAI API.
    openai: OpenAISettings

    # APP_ADMIN__*: access to the admin endpoints.
    admin: AdminSettings


class UnknownSettingsError(ValueError):
    """The environment has prefixed variables that no setting reads."""


def find_unknown_env_vars(environ: Mapping[str, str], settings_cls: type[BaseSettings]) -> list[str]:
    """Return the sorted names in ``environ`` that carry the settings prefix but match no setting."""
    prefix = settings_cls.model_config.get("env_prefix", "").upper()
    known = _expected_env_names(settings_cls, prefix)
    return sorted(name for name in environ if name.upper().startswith(prefix) and name.upper() not in known)


def _expected_env_names(model: type[BaseModel], prefix: str) -> set[str]:
    """Return every variable name that sets a field of ``model``, including the fields of nested groups.

    A nested group can be set as a whole (one JSON value) or field by field, so both names count.
    Only a field typed exactly as a model is treated as a group; ``Group | None`` would not be.
    """
    names: set[str] = set()
    for field_name, field in model.model_fields.items():
        env_name = f"{prefix}{field_name}".upper()
        names.add(env_name)
        annotation = field.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            names |= _expected_env_names(annotation, env_name + NESTED_DELIMITER)
    return names


def load_settings() -> Settings:
    """Build the app server's settings from the process environment; unknown prefixed variables stop it."""
    _reject_unknown_env_vars(Settings)
    return Settings()


def load_migration_settings() -> MigrationSettings:
    """Build the migration run's settings from the process environment; unknown prefixed variables stop it."""
    _reject_unknown_env_vars(MigrationSettings)
    return MigrationSettings()


def load_ingest_job_settings() -> IngestJobSettings:
    """Build the ingestion run's settings from the process environment; unknown prefixed variables stop it."""
    _reject_unknown_env_vars(IngestJobSettings)
    return IngestJobSettings()


def _reject_unknown_env_vars(settings_cls: type[BaseSettings]) -> None:
    """Raise ``UnknownSettingsError`` naming every prefixed variable that ``settings_cls`` does not read.

    pydantic-settings silently ignores such variables, so a misspelt name would leave the default in place.
    """
    unknown = find_unknown_env_vars(os.environ, settings_cls)
    if unknown:
        names = ", ".join(unknown)
        raise UnknownSettingsError(
            f"Unknown {ENV_PREFIX}* environment variables: {names}. Check them against .env.example."
        )
