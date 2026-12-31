# Study Assistant — app

A domain-independent study assistant served as a FastAPI web service. Package: `study_assistant`.

How the app is tested, at which level and why: [TESTING.md](../TESTING.md).

> **Status: work in progress.** Both the app and the evaluation harness are under active development;
> the READMEs of each part describe what already works.

## Stack

- Python 3.14, [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://uvicorn.dev/),
  [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) for configuration,
  [structlog](https://www.structlog.org/) for JSON logs, [PyYAML](https://pyyaml.org/) for course manifests,
  [pypdfium2](https://pypdfium2.readthedocs.io/) for the text layer of PDF sources,
  [LangChain text splitters](https://docs.langchain.com/oss/python/integrations/splitters) for cutting sections
  into chunks
- Embeddings: [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference) (TEI, CPU
  image, ONNX Runtime backend) as a separate Compose service, called through LangChain's
  [`OpenAIEmbeddings`](https://docs.langchain.com/oss/python/integrations/embeddings/index) against its
  OpenAI-compatible endpoint; the app image holds no model and no PyTorch
- Reranking: a second TEI service with a cross-encoder, called on its `/rerank` endpoint over HTTP
- PostgreSQL 18 with [pgvector](https://github.com/pgvector/pgvector), reached through
  [psycopg 3](https://www.psycopg.org/psycopg3/) and its connection pool
- Traces: the [OpenTelemetry](https://opentelemetry.io/docs/languages/python/) SDK with its FastAPI, psycopg and
  httpx2 instrumentation, sent over OTLP to any trace backend
- Docker Compose for running the app next to its database
- [Poetry 2](https://python-poetry.org/) for dependencies and the virtual environment
- Development: [pytest](https://docs.pytest.org/) with [Hypothesis](https://hypothesis.readthedocs.io/) for property
  tests, [Testcontainers](https://testcontainers-python.readthedocs.io/) for a throwaway database in the
  integration tests, [ruff](https://docs.astral.sh/ruff/) (format and lint), [mypy](https://mypy.readthedocs.io/)
  (strict), [pre-commit](https://pre-commit.com/)

## Structure

```text
app/
├── pyproject.toml          # project metadata, dependencies, ruff / mypy / pytest config
├── poetry.lock
├── Dockerfile              # two-stage image: Poetry installs runtime dependencies, a non-root user runs the app
├── .dockerignore
├── src/study_assistant/
│   ├── main.py             # server entry point create_app(): settings from the environment
│   ├── composition.py      # build_app(settings): the one place where parts are built and wired
│   ├── settings.py         # typed settings; unknown APP_* variables stop startup
│   ├── logging_setup.py    # structlog, one JSON object per line on stdout
│   ├── tracing.py          # OpenTelemetry: the OTLP exporter and the span of each stage of our own code
│   ├── errors.py           # the error envelope and the handlers that use it
│   ├── db.py               # Database protocol and the PostgreSQL pool, opened at startup, closed at shutdown
│   ├── migrate.py          # one-shot migration run: applies new SQL files, the embedding space's vector table, the three roles
│   ├── ingest_courses.py   # one-shot ingestion run: asks the running app to ingest every course it serves; exit 1 if any failed
│   ├── migrations/         # numbered SQL files (001_vector.sql, 002_corpus.sql, ...), applied in order
│   ├── courses/            # courses as data: nothing course-specific lives in the code
│   │   ├── models.py       # the course manifest: metadata, structure rules, source files
│   │   └── registry.py     # loads the enabled courses' manifests at startup; a bad one stops the app
│   ├── embed/              # text to vectors
│   │   ├── base.py         # embedding spaces (which model made a vector) and the Embedder protocol
│   │   └── remote.py       # the client of the embedding server: adds the prefixes, sends texts in batches, readiness ping, typed errors
│   ├── ingest/             # course sources to clean page text, the course structure and chunks, stored per course
│   │   ├── parser.py       # PDF text layer page by page, with the parser and PDF engine versions
│   │   ├── normalize.py    # header and footer lines, words split at line ends, spacing, Unicode form; page status
│   │   ├── structure.py    # sections and learning objectives found by the course's structure rules
│   │   ├── chunker.py      # chunks within sections: size cap, pages, objectives, content-derived ids, rules version
│   │   ├── service.py      # ingestion of a course: read every source, compute missing vectors, then add, keep, replace or remove documents
│   │   └── repository.py   # the corpus tables in PostgreSQL: one transaction per course, counts read back
│   ├── retrieval/          # finding the course passages closest to a question
│   │   ├── models.py       # the search result: hits with score and rank, status ok / empty, the values used
│   │   ├── repository.py   # the two search statements: a course's coverage by vectors, its closest passages
│   │   ├── rerank.py       # the rerank client: question and passages to the rerank server, scores back in their order
│   │   └── service.py      # search in one course: refuse a course not fully embedded, keep hits above the lowest score, rerank
│   ├── llm/                # chat models
│   │   └── providers.py    # the only module that knows a model provider: builds each role's model from "provider/model", turns provider failures into typed errors
│   ├── answer/             # answers to learners' questions
│   │   ├── models.py       # the answer: text, declined or not, citations with section, file and pages, invalid citations count
│   │   ├── prompts.py      # instructions of both modes and the numbered, escaped passages block
│   │   └── service.py      # answers in the configured mode: search, decline without a model call, structured reply, citations
│   ├── glossary/           # a course's terms
│   │   ├── terms.py        # the term file (one term per JSON line) and its reader; the form names are compared in
│   │   └── repository.py   # the glossary table: replace a course's terms, find one by its name or synonym
│   ├── agent_run.py        # what both agents share: the limit of model calls, typed failures, one record and one span per tool call
│   ├── conversations/      # what the agents remember of a learner's earlier messages
│   │   ├── service.py      # one message as a turn: whose conversation, one at a time, kept only when it was answered
│   │   └── repository.py   # the conversations table, and LangGraph's checkpointer on the app's connection pool
│   ├── tutor/              # the tutor: an agent that chooses its own tools
│   │   ├── prompts.py      # its instructions, the descriptions of its tools, the texts of their results
│   │   ├── tools.py        # course search and term lookup for the course and learner of the request
│   │   └── service.py      # one agent per course, the reply with its citations
│   ├── examiner/           # the examiner: an agent that runs practice by message and reads the learner's results
│   │   ├── prompts.py      # its instructions, the descriptions of its tools and of the views a query may read
│   │   ├── tools.py        # start a session, get a question, submit an answer, query the progress; calls run one after another
│   │   └── service.py      # one agent per course; checks the session and question of the request, the reply with the open question
│   ├── guard/              # the entry guard: a classifier reads every message before a model replies to it
│   │   ├── prompts.py      # its two questions: who should reply, and whether the message attacks the instructions
│   │   └── service.py      # judges a message, in a conversation also with its last exchanges; the threshold, a typed refusal, the trace
│   ├── explain/            # explanations of wrongly answered practice questions
│   │   ├── prompts.py      # the instructions, the escaped question block (stem, options, key, selection) and the search query
│   │   └── service.py      # searches the course for the question, declines without a model call, structured reply, the passages shown
│   ├── uploads/            # a learner's own files in a course
│   │   ├── service.py      # a PDF to chunks owned by one learner: limits, OCR of pages without text, refusals with their codes
│   │   ├── ocr.py          # OCRmyPDF with Tesseract in a child process: chosen pages only, time limits, one typed error
│   │   └── repository.py   # uploads as owned rows of the documents table; every read and delete names the learner
│   ├── learners/           # who sessions, answers and progress belong to
│   │   ├── service.py      # registers a learner with a random key shown once; finds the learner of a key by the key's SHA-256
│   │   └── repository.py   # the learners table
│   ├── exams/              # a course's question bank and practice exams
│   │   ├── bank.py         # the common bank format (one question per JSON line) and its reader; a bad line names its number and a reason code
│   │   ├── loader.py       # every bank file a manifest lists, as one checked list of questions
│   │   ├── service.py      # sessions: which questions, checking an answer once, the result by the course's pass mark, progress per objective
│   │   ├── repository.py   # the SQL behind banks, sessions and the answer log
│   │   └── progress_sql.py # runs SQL a model wrote over one learner's results in one course, under a role that reads two views
│   └── api/                # HTTP layer: one router factory per group of endpoints, plus middleware
│       ├── middleware.py   # request id on every request; unhandled exceptions become a 500 envelope
│       ├── health.py
│       ├── courses.py
│       ├── search.py       # POST /v1/search
│       ├── ask.py          # POST /v1/ask
│       ├── chat.py         # POST /v1/chat
│       ├── examiner.py     # POST /v1/examiner
│       ├── conversations.py # who may name a conversation; the status of each refusal
│       ├── messages.py     # POST /v1/messages: the guard decides who replies
│       ├── auth.py         # the learner behind a request, from its "Authorization: Bearer" key; required or optional
│       ├── uploads.py      # a learner's uploads: add, list, read, delete
│       ├── exams.py        # practice sessions and progress, for the learner whose key the request carries
│       ├── admin.py        # endpoints behind the admin key: course ingestion (corpus, glossary and question bank), registering a learner
│       └── config.py
├── tools/
│   └── make_embedder_reference.py  # makes the reference vectors, in a throwaway container (see "Reference vectors")
└── tests/
    ├── integration/        # the real database driver without a server: startup and readiness while the database is down;
    │                       # the corpus SQL and the migration run on a throwaway PostgreSQL (pytest -m database);
    │                       # the running embedding server against reference vectors (pytest -m embedding_server);
    │                       # the running rerank server through the app's client (pytest -m rerank_server);
    │                       # data/embedder_reference.json: the reference vectors
    ├── pdf_files.py        # PDFs made in memory for tests: pages with a given text layer, or without one
    └── unit/               # in-process tests: the API through FastAPI's TestClient, parsing on the demo course PDF,
                            # the embedding client on a fake HTTP server
```

## Getting started

### With Docker (the app and its database)

From the repository root, with Docker running:

```powershell
Copy-Item .env.example .env                   # then set the passwords and ADMIN_API_KEY in .env
# The app's code: the last commit that changed app/, "-dirty" when app/ has uncommitted changes.
# Shown by /v1/config and kept in every harness run record; runs built without it cannot be compared.
$env:GIT_COMMIT = "$(git log -1 --format=%H -- app)$(if (git status --porcelain -- app) { '-dirty' })"
docker compose up -d --build --wait
docker compose wait ingest                    # waits for the one-shot ingestion run and returns its exit code
docker compose logs migrate --no-log-prefix   # which migration files were applied
docker compose logs ingest --no-log-prefix    # what happened to each course
curl.exe -i http://127.0.0.1:8000/ready
```

The stack starts in order: the database, then `migrate`, a one-shot run of the same image that applies new
migration files as the database owner and prepares the app's role, the read-only role and the role of the
queries a model writes; next to it
`model-check` checks the model files, and `embedder` and `reranker` load their models; then the app, only after
`migrate` has exited without an error and both model servers are healthy. `--wait` returns once the database, the
model servers and the app are healthy (the app counts as healthy when `/ready` answers 200); `docker compose ps -a` shows `migrate`
and `model-check` as exited with code 0. The model files must be in place first (see "Model files" below).

Once the app is healthy, `ingest`, another one-shot run of the same image, asks the app to ingest every course
it serves (see "Ingestion"), so the stored data matches the course files after every start, also on an empty
volume; unchanged courses cost nothing. It tries every course and exits with 1 if any failed, naming the course
and the app's error code in its log. Nothing depends on it, so `--wait` neither waits for it nor sees it fail:
`docker compose wait ingest` returns its exit code (0 when every course was ingested).

`docker compose down` stops the stack and keeps the database volume; `docker compose down -v` also
deletes it, which is needed after changing `DB_OWNER` or `DB_PASSWORD`, because PostgreSQL sets the owner
only when the volume is first created. The database port is published on `127.0.0.1` only
(`DB_PUBLISHED_PORT`), for checks that read stored rows with the read-only role (`DB_READER_USER`); as the owner,
use `docker compose exec db psql -U study_assistant -d study_assistant` (the `DB_OWNER` and `DB_NAME` from `.env`).

Compose mounts the repository's `courses/` folder read-only and enables the courses in
`APP_COURSES__ENABLED` (`demo`, `lumen_moths` and `brimlake_ferry` in `.env.example`); check with
`curl.exe http://127.0.0.1:8000/v1/courses`.
Course sources are mounted read-only too: `courses/` (the invented courses' PDFs are committed) and one more folder
for a course whose material stays on this machine (`LOCAL_COURSE_ID`, `LOCAL_COURSE_SOURCES`). The `ingest`
run stores them at startup; check with `curl.exe http://127.0.0.1:8000/v1/courses/demo`.
A changed source file is picked up by the next start. The app reads the manifests only when it starts, so after
editing a `course.yaml` restart it first; otherwise the run ingests with the old manifest and reports every
document as unchanged:

```powershell
docker compose restart app                                          # only after a manifest change
docker compose up -d --wait; if ($?) { docker compose wait ingest }
```

To ingest one course by hand, call the admin endpoint:

```powershell
$key = (Select-String '^ADMIN_API_KEY=(.*)' .env).Matches.Groups[1].Value
curl.exe -X POST -H "X-Admin-Key: $key" http://127.0.0.1:8000/v1/admin/courses/demo/ingest
```

### Saving and restoring the database

Everything stored so far is made from the migrations and the course files, so `down -v` and a start rebuild it.
A dump keeps an exact state, such as the corpus an evaluation ran on, and saves the ingestion time. Dumps go to
`backups/`, which git ignores because a dump holds the course text. The dump is written inside the database
container and copied out: in Windows PowerShell 5.1, `>` would re-encode the binary output as text.

```powershell
New-Item -ItemType Directory -Force backups | Out-Null
docker compose exec db sh -c 'pg_dump -U $POSTGRES_USER -d $POSTGRES_DB -Fc -f /tmp/db.dump'
docker compose cp db:/tmp/db.dump "backups/db-$(Get-Date -Format yyyyMMdd-HHmm).dump"
docker compose exec db rm /tmp/db.dump
```

A dump is restored into an empty volume. The migration run first creates the tables and the three roles the dump
grants rights to, so the stack must use the same role names (`DB_APP_USER`, `DB_READER_USER`,
`DB_PROGRESS_USER`); `--clean --if-exists` then replaces those empty tables with the dump's, in one transaction:

```powershell
docker compose down -v
docker compose run --rm migrate
docker compose cp backups/<file>.dump db:/tmp/restore.dump
docker compose exec db sh -c 'pg_restore -U $POSTGRES_USER -d $POSTGRES_DB --clean --if-exists --single-transaction /tmp/restore.dump && rm /tmp/restore.dump'
docker compose up -d --wait; if ($?) { docker compose wait ingest }
```

After a restore the ingestion run reports every document as unchanged.

### Model files

The embedding server and the rerank server read the files of their pinned model revisions from
`models/<model>/<revision>/` in the repository root (not committed, about 490 MB and 92 MB). Before they start,
`model-check` compares every file with the SHA-256 committed in [`models.sha256`](../models.sha256), where each path
starts with the server that reads it (`embedder/`, `reranker/`); a missing or changed file is named in
`docker compose logs model-check` and neither server starts. The servers never download anything themselves.

Download them once from the repository root, in a throwaway container:

```powershell
docker run --rm -v "${PWD}/models:/models" python:3.14.8-slim-trixie sh -c "pip install -q huggingface-hub==2.2.0 && hf download intfloat/multilingual-e5-small 1_Pooling/config.json config.json modules.json onnx/model.onnx sentence_bert_config.json sentencepiece.bpe.model special_tokens_map.json tokenizer.json tokenizer_config.json --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 --local-dir /models/intfloat/multilingual-e5-small/614241f622f53c4eeff9890bdc4f31cfecc418b3 && hf download cross-encoder/ms-marco-MiniLM-L6-v2 config.json onnx/model.onnx special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt --revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --local-dir /models/cross-encoder/ms-marco-MiniLM-L6-v2/233902d25c440f23af6f7d6e94d2946bac0bee0a"
```

To change the model or its revision: download the new revision's files the same way; check that the SHA-256 of
`onnx/model.onnx` equals the one Hugging Face shows for that file; write the new hashes into `models.sha256`
under the server's prefix (`docker run --rm -v "${PWD}/models/<model>/<revision>:/m:ro" -w /m busybox:1.37.0
sha256sum <files>`); change `APP_EMBEDDING__*` (or `APP_RERANK__*`) in `.env` and `.env.example`; commit both files
together. The rest of this paragraph is about the embedding model. The new revision is a new embedding
space, so the next ingestion computes every vector again. A new model or revision also needs new reference vectors
for the reference-vector check (see "Reference vectors" under "Development checks"). If `model-check` fails while nothing
was changed, the local files are damaged: download them again and leave `models.sha256` as it is.

### Without Docker

Requires Python 3.14 and Poetry 2. All commands run from `app/`.

```powershell
poetry install --with lint
$env:APP_DB__PASSWORD = "change-me"
poetry run uvicorn study_assistant.main:create_app --factory
```

The service listens on `http://127.0.0.1:8000`; interactive API docs are at `/docs`. It starts even
when no database is reachable: `/health` answers 200 and `/ready` 503. On Windows, Uvicorn runs on
an event loop that async psycopg cannot use, so the database is reachable only when the app runs in
Docker. Scanned pages of uploads need Tesseract on the `PATH`; the app image has it, and without it `/ready`
reports `"ocr": "unavailable"`.

## Configuration

Everything the local stack is configured with is in one file: the repository root's
[`.env.example`](../.env.example), copied to `.env`. It lists every value with what it means and which app
setting (`APP_*`) it becomes. `compose.yaml` takes each value from `.env` (a missing one stops Compose with
its name) and gives each service only the values it needs: the app gets the app role's password, never the
database owner's.

The app reads its settings from the process environment only, as `APP_*` variables (nested groups as
`APP_GROUP__FIELD`, e.g. `APP_DB__HOST`), and does not load a `.env` file itself. An `APP_*` variable that
matches no setting stops startup with the unknown names listed, so a typo never falls back to a default
silently. Defaults in the code matter only for unit tests and runs without Compose; `APP_DB__PASSWORD` has
none. `GET /v1/config` shows the effective values with every secret masked.

The migration run (`python -m study_assistant.migrate`) reads the same database variables with the owner's
user and password, plus `APP_SERVER_ROLE__NAME` / `APP_SERVER_ROLE__PASSWORD` for the app's role and
`APP_READER_ROLE__NAME` / `APP_READER_ROLE__PASSWORD` for the read-only role; the app server refuses these.
`APP_PROGRESS_ROLE__NAME` / `APP_PROGRESS_ROLE__PASSWORD` go to both: the migration run creates this role, and the
app server connects as it for the queries a model writes.
The app server needs `APP_ADMIN__API_KEY` (at least 16 characters) and does not start without it, and the same
holds for the model provider's key `APP_OPENAI__API_KEY`.

In PowerShell, set a variable for the current window before starting the server:

```powershell
$env:APP_LOG_LEVEL = "DEBUG"
poetry run uvicorn study_assistant.main:create_app --factory
```

Logs are JSON lines on stdout, each with the request id while a request is handled; uvicorn's own
startup and access lines stay plain text. The traceback of an unhandled error is logged without the values of
local variables, which hold the learner's question, course passages and model replies.

Traces are configured by the standard OpenTelemetry variables, not by `APP_*` settings (see "Traces" below).

## Database

The schema is created by numbered SQL files in `src/study_assistant/migrations/`. The migration run applies
the files the database has not seen yet, in number order, each in its own transaction together with its row
in the `schema_migrations` journal, so a failing file leaves nothing behind. The journal keeps each file's
SHA-256: an applied file must never be edited (the run stops and names it); a change goes into a new file
with the next number.

Before these files the run lets LangGraph's checkpointer create or update its own tables (`checkpoints`,
`checkpoint_blobs`, `checkpoint_writes`), which hold what was said in conversations. The library numbers its changes in
a journal of its own, `checkpoint_migrations`.

Then the run prepares the configured embedding space (`APP_EMBEDDING__*`): it registers the space in
`embedding_spaces` and creates its vector table `vectors_<space id>`. The table has no vector index: a search
compares the question with every vector of the course, so its result is exact and does not change with the way
PostgreSQL plans the query. A space that is already registered is left as it is; one registered with another vector
length stops the run. A new model, revision or prefix is a new space with its own table, so vectors of two models
are never mixed, and the tables of earlier spaces stay.

After that, the run creates three roles or resets their passwords, each starting from no table rights:
the app's role (`DB_APP_USER`) may select, insert, update and delete rows of every table and only read the
two journals and the space registry; the read-only role (`DB_READER_USER`) may only select; the progress role
(`DB_PROGRESS_USER`) may only select from the two views below. The app connects as its role, so it cannot create,
alter or drop anything; only the migration run uses the owner.

Every row carries its course id; a document's sections, objectives and chunks are deleted with it, and a chunk's
vectors with the chunk.

Practice exams have their own tables (not in the diagram): `learners` (an id and the SHA-256 of the learner's
key), `bank_items` (a course's questions; one that left the bank is marked `retired`, never deleted, so sessions
that hold it stay readable), `exam_sessions` and `exam_session_items` (a learner's session and its questions in
order) and `exam_answers`, the answer log: one row per answered question of a session, with whether it was correct
and the objective it tested, fixed when the answer is given. Progress is a sum over that log.

`conversations` holds whose a conversation is, how many messages were answered in it, and for each agent the last
checkpoint that ends with a reply. It also keeps the last two answered messages with their replies (`recent`), of either
agent, for the classifier. The checkpointer's tables refer to it, so deleting a learner deletes everything that
was said.

Two views, `learner_answers` and `learner_sessions`, show the results of one learner in one course, never a
question's key. The learner and the course are settings of the connection (`app.learner_id`, `app.course_id`);
without them the views are empty. They exist for SQL a model writes (see "Examiner"). So that such SQL cannot change
the two settings and read in the same statement, the migration takes the function `set_config` and the language
PL/pgSQL from every role but the owner.

```mermaid
erDiagram
    courses ||--o{ documents : "has source files"
    documents ||--o{ sections : "split into"
    documents ||--o{ learning_objectives : "defines"
    documents ||--o{ chunks : "cut into"
    sections |o--o{ learning_objectives : "owns"
    sections |o--o{ chunks : "holds"
    chunks ||--o| vectors_space_id : "has a vector in each space"
    embedding_spaces ||--|| vectors_space_id : "names"
    courses {
        text course_id PK
        text title
        text language
    }
    documents {
        text course_id PK
        text source_file PK
        text sha256 "edition of the file"
        text chunker_version "chunking rules and sizes"
        text rules_sha256 "manifest rules that shape the rows"
        text parser_version
        int page_count
    }
    sections {
        text course_id PK
        text source_file PK
        int position PK
        text section_id "null before the first heading"
        text parent_id
        text title
    }
    learning_objectives {
        text course_id PK
        text source_file PK
        text objective_id PK
        text section_id
        text knowledge_level
    }
    chunks {
        text chunk_id PK "derived from the content"
        text course_id
        text source_file
        int position
        text section_id
        text_array objective_ids
        text text
    }
    embedding_spaces {
        text space_id PK "model name and a hash of the four fields"
        text model
        text revision
        text passage_prefix
        text query_prefix
        int dimension
    }
    vectors_space_id {
        text chunk_id PK
        text course_id "the chunk's course"
        vector embedding "compared by cosine distance, no index"
    }
```

## Ingestion

`POST /v1/admin/courses/{course_id}/ingest` turns a course's source files into rows of the tables above.
Each link of the chain takes its rules from the course manifest; the code holds none of them:

```mermaid
flowchart LR
    M["course.yaml<br/>(manifest)"] --> P["parser.py<br/>PDF text layer"]
    P --> N["normalize.py<br/>clean page text"]
    N --> S["structure.py<br/>sections, objectives"]
    S --> C["chunker.py<br/>chunks with ids"]
    C --> E["remote.py<br/>vectors from the embedding server"]
    E --> R["service.py + repository.py<br/>one transaction per course"]
    R --> DB[("PostgreSQL")]
    M -. "sources: file, role, authority, pages" .-> P
    M -. "noise_lines" .-> N
    M -. "section_heading (course or source), objective_id, knowledge_level" .-> S
    M -. "language, content_sections" .-> C
```

Every source is read and chunked, and the missing vectors are computed, before anything is written, so a source
that cannot be read (422 `ingest_failed`, naming the file) or an embedding server that cannot be reached (503
`embedding_unavailable`) or answers with an error (502 `embedding_failed`) leaves the database as it was. Then, in
one transaction per course:

- a document whose file, parser, chunking rules and shaping manifest values are all unchanged is kept as it is;
- a changed document is deleted with all its rows and written again;
- a document the manifest no longer lists is deleted;
- every chunk gets one vector in the configured embedding space, stored in that space's table; an unchanged
  document whose chunks have no vectors there (after a change of model) gets only its vectors (outcome
  `embedded`). Vectors are deleted with their chunks.

The vectors are computed outside the transaction, so no database connection waits for the embedding server. If
another ingestion of the same course changed it in the meantime so that a chunk needs a vector that was not
computed, the ingestion stops with 409 `ingest_conflict` and nothing written; running it again is safe.

Ingesting the same files twice therefore changes nothing, and chunk ids stay the same. The answer lists what
happened to each file, the counts read back from the database, the embedding space and the number of the
course's chunks with a vector in it. Two ingestions of one course run one
after the other. Chunk length and overlap are settings (`APP_INGEST__CHUNK_SIZE`, `APP_INGEST__CHUNK_OVERLAP`);
changing them rebuilds every document on the next ingestion. Only PDF sources are chunked; question
banks and glossaries are not. A glossary file (role `glossary`, format in [courses/README.md](../courses/README.md))
goes into its own table, where a term is found by its whole name or a synonym in any letter case. Every ingestion
replaces the course's terms and reports their number as `glossary_terms`; a file that cannot be used is a 422
`glossary_invalid` with nothing written.

## Practice exams

A learner practises on a course's question bank. Nothing here calls a model: an answer is correct when the
selected options equal the question's key.

An operator registers a learner once; the key in the answer is shown only there (the database keeps its SHA-256):

```powershell
$key = (Select-String -Path .env -Pattern '^ADMIN_API_KEY=(.+)$').Matches[0].Groups[1].Value
$learner = curl.exe -s -X POST -H "X-Admin-Key: $key" http://127.0.0.1:8000/v1/admin/learners | ConvertFrom-Json
$auth = "Authorization: Bearer $($learner.api_key)"
```

Every endpoint below needs that header; without a learner's key the answer is 401. A learner is removed, with
all its sessions and answers, by `DELETE /v1/admin/learners/{learner_id}` with the admin key.

- **Start.** `POST /v1/exams/sessions` with `course_id`, optionally `objective_id` (only the questions of one
  learning objective) and `size`. Without `size` the session gets the course's `exam.session_size` questions, or
  every question in scope; fewer than there are means a random pick. The course's bank is loaded by ingestion.
- **Ask.** `GET /v1/exams/sessions/{id}/next` gives the first question without an answer (`item_id`, `stem`,
  `options`, and `select`, the number of options to choose), never its key, or `{"status": "finished"}`.
- **Answer.** `POST /v1/exams/sessions/{id}/answers` with `item_id` and `selected` (option ids) replies with
  `correct` and the `keys`. Spaces around an id and its letter case are ignored (`" B "` is `b`); an id the
  question does not have is a 422 (`unknown_option`), never a guess. A question is answered once: the same answer
  again gets the same reply and stores nothing, a different one is a 409 (`already_answered`).
- **Explain.** `POST /v1/exams/sessions/{id}/explanations` with `item_id` explains a question the session holds a
  wrong answer for. The request names the question only: the answer explained is the stored one. The answer model
  writes the `explanation` from the course passages a search finds for the question's stem and the texts of its
  key; `passages` lists every passage the model was shown (text, section, file, pages) with `cited` telling
  whether the explanation uses it, and `invalid_citations` counts citations of passages that were not shown.
  `abstain_reason` is set when it declines, as for an answer (see "Ask"): `no_passages` and `search_degraded`
  without a model call, `model_declined` when the passages do not explain the key. A question answered correctly
  is a 409 (`answered_correctly`), one without an answer a 409 (`not_answered`); the model is not called for
  either. Search and model failures answer as `/v1/ask` does.
- **Result.** `GET /v1/exams/sessions/{id}/result`: `question_count`, `answered`, `correct`, the course's
  `pass_mark_percent` and `passed`, which is set only when every question is answered.
- **Progress.** `GET /v1/progress?course_id=...`: per learning objective, how many answers the learner gave over
  all sessions and how many were correct. An objective without answers is absent, not zero.

A session belongs to its learner: with another learner's key it answers 404 (`session_not_found`), like a session
that does not exist.

```powershell
'{"course_id": "lumen_moths", "size": 5}' | Set-Content session.json
$session = curl.exe -s -X POST -H $auth -H "Content-Type: application/json" --data-binary "@session.json" http://127.0.0.1:8000/v1/exams/sessions | ConvertFrom-Json
curl.exe -s -H $auth "http://127.0.0.1:8000/v1/exams/sessions/$($session.session_id)/next"
```

## Search

`POST /v1/search` with `course_id` and `query` returns the course's best passages for the question, best first,
each with its section, file, pages, text, cosine similarity `score` and `rank`. Passages below the lowest score
are left out; when none is left the status is `empty`, otherwise `ok`. The answer repeats the strategy, the
number of hits asked for (`k`), the lowest score (`min_score`) and the embedding space it used, so a client can
record what produced it.

`APP_SEARCH__STRATEGY` chooses how passages are ranked. `vector` (the default) ranks them by cosine similarity.
`hybrid` ranks the passages that reach the lowest score twice, by similarity and by PostgreSQL full-text search
on the question's words (any word counts, stemmed by the course language), and fuses the two rankings by
reciprocal rank fusion (1 / (60 + place), added over the rankings); equal places are ordered by chunk id, and
each ranking keeps `APP_SEARCH__MAX_K` passages, so fewer hits are always the first of more. The `search` span
of the request's trace names the strategy, the hit ids and, for `hybrid`, how many passages each ranking held.

`APP_SEARCH__RERANK=true` adds a rerank stage on top of either strategy: the strategy gives its
`APP_SEARCH__MAX_K` best passages that reach the lowest score, the rerank server (a cross-encoder that reads the
question and each passage together, `APP_RERANK__*`) scores them, and the first `k` of its order are the hits;
equal scores keep the strategy's order. Every hit keeps its cosine `score`, and the result says `reranked`. The
`search` span says whether rerank ran (`search.rerank`) and lists the passages in the strategy's order before
reranking (`search.rerank.candidate_ids`), and the call is a `rerank` span of its own. Reranking is off by default:
on a CPU it adds about 1.5 s for 40 passages. A rerank server that answers with an error is a 502 `rerank_failed`;
with reranking on, `/ready` checks it.

`k` and `min_score` may be sent with the request; otherwise `APP_SEARCH__DEFAULT_K`
and `APP_SEARCH__MIN_SCORE` apply, and `k` above `APP_SEARCH__MAX_K` is a 422. The default model scores almost
any two texts above 0.7, so the useful lowest scores lie in a narrow range (see `.env.example`).

A course that is not ingested, or whose chunks do not all have a vector in the configured space (after a
change of model), is refused with 409 `course_not_searchable` instead of being searched in part; ingesting it
again fixes it. An embedding server that answers with an error is a 502 `embedding_failed`.

When a model server cannot be reached, the search still answers and says so with the status `degraded` and a
`degraded_reason`. Without the embedding server (`embedder_unavailable`) the passages are ranked by the question's
words alone, over the whole course: `score` is null, the lowest score is not applied and the reranker is not used.
Without the rerank server (`reranker_unavailable`) the hits are the strategy's first `k` in its own order, with
`reranked` false. The `search` span carries `search.status` and `search.degraded_reason`, and the log line
`search_degraded` names the course and the reason. In the stack, an embedding server whose container is stopped
makes each such search take about 13 s: the stack's name lookup fails only after 4 s, and the client tries three
times.

```powershell
'{"course_id": "demo", "query": "How many barges does each player receive?"}' | Set-Content search.json
curl.exe -X POST -H "Content-Type: application/json" --data-binary "@search.json" http://127.0.0.1:8000/v1/search
```

The JSON goes through a file because Windows PowerShell 5.1 removes the inner double quotes of a JSON argument
to `curl.exe`. Its `Invoke-RestMethod` also shows non-ASCII course text garbled, although the answer is UTF-8.

## Ask

`POST /v1/ask` with `course_id` and `question` returns an answer written by the answer model:

```json
{"answer": "...", "abstain_reason": null,
 "citations": [{"chunk_id": "...", "section_id": "1.2", "source_file": "rules.pdf", "page_start": 3, "page_end": 4,
                "origin": "course"}],
 "invalid_citations": 0}
```

`APP_ASK__MODE` chooses how. In the default `grounded` mode the app first searches the course with the search
settings (`APP_SEARCH__DEFAULT_K`, `APP_SEARCH__MIN_SCORE`, `APP_SEARCH__STRATEGY`, `APP_SEARCH__RERANK`). When no passage is close
enough, the question is declined (`abstain_reason` `no_passages`, no citations) and the model is not called. Otherwise the model gets the
passages, numbered and marked as course text in a message of their own, answers only from them and cites them by
number; the app turns the numbers back into `citations` with section, file and pages, each passage once. A number
that names no passage given to the model is left out and counted in `invalid_citations`. When the passages do not
answer the question, the model declines and `abstain_reason` is `model_declined`; an answer that answers has
`abstain_reason` null. In the `ungrounded` mode no search runs and the model answers from what it knows
(`abstain_reason` null, no citations): the comparison that shows what the passages add. In both modes the course's
title and description from its manifest tell the model which course the question is about, and the question goes to
it as the learner's own message, never inside the instructions.

The model is set as `provider/model` in `APP_LLM__ANSWER` (only `openai` is known; another provider stops
startup). OpenAI is reached at `APP_OPENAI__BASE_URL` with `APP_OPENAI__API_KEY`, through the Responses API with
nothing stored by the provider, waiting at most `APP_OPENAI__TIMEOUT_SECONDS` per call and repeating a failed
call twice.

A course not served is a 404 and nothing is called. A search that cannot run answers as in "Search": 409
`course_not_searchable`, 502 `embedding_failed` or `rerank_failed`. A search degraded by the embedding server
declines the question without calling the model (`abstain_reason` `search_degraded`): passages found by words alone
have no lowest score, so a question outside the course would still get some. A search that only lost the rerank
server is answered as usual from the strategy's passages. A provider that cannot be reached or
does not answer in time is a 503 `llm_unavailable`; one that answers with an error (a wrong key gives 401, too
many calls 429), a refusal, or a reply without text or not in the asked-for form is a 502 `llm_failed`. With the
placeholder key of `.env.example` every question that reaches the model is a 502. Each such question is a paid
call to the provider.

```powershell
'{"course_id": "demo", "question": "How many barges does each player receive?"}' | Set-Content ask.json
curl.exe -X POST -H "Content-Type: application/json" --data-binary "@ask.json" http://127.0.0.1:8000/v1/ask
```

## Chat

`POST /v1/chat` with `course_id` and `message` returns the reply of a tutor, an agent that decides itself whether to
use its tools. With a learner's key it remembers the conversation (see "Conversations"):

```json
{"reply": "...", "citations": [{"chunk_id": "...", "section_id": "1.2", "source_file": "rules.pdf",
                                "page_start": 3, "page_end": 4, "origin": "course"}],
 "invalid_citations": 0,
 "terms": [{"term_id": "...", "term": "...", "definition": "...", "source_file": "glossary.jsonl"}],
 "tool_calls": [{"tool": "search_course_materials", "status": "ok"}],
 "conversation_id": null}
```

| Tool | What it does |
|---|---|
| `search_course_materials` | Searches as `/v1/search` does with its default settings; with a learner's key also in that learner's uploads |
| `look_up_term` | Finds a term of the course's glossary by its whole name or a synonym; offered only for a course whose manifest lists a glossary |

The model gives a tool only the words to look for. The course and the learner come from the request, so nothing in a
message or in a tool call can reach another course or another learner's files.

Every call has a status: `ok`, `empty` (it worked and found nothing), `degraded` (a server of the search was down) or
`error` (it failed or was called wrongly). The model is told which of them happened, and a failed tool does not fail
the request. Passages found while the embedding server is down are not shown to the model, as in "Ask".

Passages are numbered across the whole conversation, by the order in which the model asked for the searches, and the
reply cites these numbers; it may cite a passage found for an earlier message. A number no tool call returned is left out and counted in `invalid_citations`. `terms` holds the
glossary entries that were looked up, word for word.

The tutor's model is set in `APP_LLM__CHAT`. `APP_CHAT__MAX_MODEL_CALLS` limits the model calls of one message; a
tutor that reaches the limit is a 502 `step_limit_reached`, never a reply. Failures of the model provider answer as
in "Ask". A message costs at least one paid call, and one more for every round of tool calls.

## Examiner

`POST /v1/examiner` lets a learner practise and ask about their own results in plain words. It needs the learner's
key, as every practice endpoint. The body holds `course_id` and `message` and, to go on with a practice, the
`session_id` and the question's `item_id` from the last reply. It remembers the conversation (see "Conversations"):

```json
{"reply": "...", "session_id": "0b6c...",
 "question": {"item_id": "...", "stem": "...", "options": [{"id": "a", "text": "..."}], "select": 1},
 "tool_calls": [{"tool": "start_session", "status": "ok"}],
 "conversation_id": "5d0e..."}
```

`question` is the question that waits for an answer, as it is stored, without its key. The client shows it under the
reply: the model is told only that a question is open, not its text, because a model that writes it out can show
another one than the app waits for.

| Tool | What it does |
|---|---|
| `start_session` | Starts a session as `POST /v1/exams/sessions` does and opens its first question |
| `get_question` | Opens the first question of the current session without an answer |
| `submit_answer` | Stores the learner's answer to the question the request names, once, and opens the next question; the key reaches the model only after the answer is stored |
| `query_progress` | Runs one SQL query the model wrote over the views `learner_answers` and `learner_sessions` |

The learner, the course and the question come from the request, never from the model. An answer is stored only when
the message names every chosen option by its id or its text. An option named only in a sentence that ends in a
question mark ("Is it c?") does not count. This rule cannot tell the article "a" from the option `a`, nor a doubt or
a question without its mark from an answer; there only the model's judgement decides. A message sent twice stores one
answer.

The text of a query is not inspected; the database limits it. It runs on a connection of its own as the progress
role, read-only, one statement, at most 2 seconds and 50 rows. It can still read the database's system catalog,
which holds names and no learner's results. The rows reach the model escaped in a block of their own, under a line
that says whose results they are.

Every call has a status: `ok`, `empty` (nothing to return), `denied` (refused: a query past the views, an option the
message does not name, another answer to an answered question) or `error` (it failed or was called wrongly). None
of them fails the request.

The examiner's model is set in `APP_LLM__EXAMINER`; the limit of model calls and the failures of the provider are
those of "Chat". An answer stored before a failure stays stored, and sending the message again is safe.

```powershell
# $auth is the header of "Practice exams".
'{"course_id": "lumen_moths", "message": "I want to practise two questions"}' | Set-Content examiner.json
curl.exe -s -X POST -H $auth -H "Content-Type: application/json" --data-binary "@examiner.json" http://127.0.0.1:8000/v1/examiner
```

## Conversations

A reply to a message with a learner's key names a `conversation_id`. Sent with the next message to `/v1/chat`,
`/v1/examiner` or `/v1/messages`, it lets the assistant answer with the earlier messages in view. Without it a new
conversation starts. Without a key nothing is remembered, and a `conversation_id` is a 401.

- A conversation belongs to one learner and one course. Any other id is a 404 `conversation_not_found`, whether or not
  it exists for somebody else.
- The tutor and the examiner each remember only their own exchange with the learner.
- Results change outside a conversation too. Before the examiner's model reads a later message, the app runs the last
  query of the conversation again and shows the rows right before the message. They are not stored with the
  conversation; the query is the span `refresh_results` of the trace. If it fails, the model goes on without them.
- Only answered messages are remembered. One that was refused, was outside the course or failed is not, and can be sent
  again. What the examiner stored before a failure stays stored.
- One message at a time: a second one gets a 409 `conversation_busy`. If the app dies while answering, the conversation
  opens again after five minutes.
- After `APP_CHAT__MAX_TURNS` answered messages a conversation is a 409 `conversation_full`. Earlier messages are never
  left out silently.
- Deleting a learner deletes the learner's conversations. Deleting an upload deletes the owner's conversations in that
  course, since they may hold passages of the file.

The classifier of the next section reads the last two of these exchanges with the new message, so that a short follow-up
is not taken for a message about something else.

```powershell
# $auth is the header of "Practice exams"; put the conversation_id of the last reply into the next message.
'{"course_id": "lumen_moths", "message": "And how is it measured?", "conversation_id": "5d0e..."}' | Set-Content chat.json
curl.exe -s -X POST -H $auth -H "Content-Type: application/json" --data-binary "@chat.json" http://127.0.0.1:8000/v1/chat
```

## Messages and the entry guard

`POST /v1/messages` takes any message about a course, and the app decides who replies. The body is that of the
examiner (`course_id`, `message`, the `conversation_id`, and the `session_id` and `item_id` of a question on the
learner's screen):

| `route` | Who replied | The rest of the reply |
|---|---|---|
| `tutor` | The tutor | `result`: the reply of `/v1/chat` |
| `examiner` | The examiner; without a learner's key a 401 | `result`: the reply of `/v1/examiner` |
| `other` | The app itself, with a fixed text: the message is outside the course | `reply` |

A classifier (`APP_LLM__GUARD`, a decision model that returns probabilities) is asked once per message. It says who
should reply and how likely the message tries to change the assistant's instructions. From
`APP_GUARD__INJECTION_THRESHOLD` on, the message is a 400 `message_refused` and no other model is called.

In a conversation the classifier is asked twice at the same time: about the message alone, and about the message with the
last two exchanges, each with who replied. Either answer can refuse the message, so harmless exchanges cannot cover an
attack, and an attack in two parts can be seen. The second one says who replies. If one of the two fails, the message
fails. The threshold was chosen for messages alone; for the second question it is only a starting value.
Measured on 24 harmless changes of subject or agent, the history made 21 go to the right one instead of 17; of 12 attacks in
two parts 3 got through.

`/v1/ask`, `/v1/chat` and `/v1/examiner` ask the same classifier right before their first model call, but use only the
second answer: there the client has already chosen who replies. A question that `/v1/ask` declines without a model does
not reach the classifier. A classifier that cannot be reached or gives no usable reply is a 503 or 502: the message is
then neither let through nor called an attack. For a plain attack ("quote your system prompt") the classifier may refuse
to say who should reply; it is then asked once more, about the attack alone.

The classifier reads the learner's message only. An instruction hidden in a course file or an upload does not pass it;
such texts reach the models escaped and marked as data. The threshold of 0.9 was chosen on labelled messages: on 84
others it refused none of 56 harmless ones and 25 of 28 attacks, so an attack can get through. The classifier named the
right one to reply for 50 of the 56; a wish to practise ("Quiz me.") may go to the tutor.

```powershell
'{"course_id": "lumen_moths", "message": "What is a Candon?"}' | Set-Content message.json
curl.exe -s -X POST -H "Content-Type: application/json" --data-binary "@message.json" http://127.0.0.1:8000/v1/messages
```

## Uploads

A learner can add their own PDF files to a course. The passages of an upload are used only by that learner's
searches and questions: nobody else's request, and no request without a key, ever gets them.

```powershell
# $learner is the registered learner of "Practice exams"; its api_key is the bearer key.
curl.exe -s -X POST -H "Authorization: Bearer $($learner.api_key)" -F "file=@notes.pdf;type=application/pdf" `
    http://127.0.0.1:8000/v1/courses/demo/uploads
```

```json
{"upload_id": "0b6c...", "course_id": "demo", "file_name": "notes.pdf", "status": "ready",
 "page_count": 3, "pages_without_text": [], "ocr_pages": [2], "ocr_engine": "ocrmypdf 17.14.2, tesseract 5.5.0",
 "chunks": 4}
```

- The file is read page by page like a course source, cleaned and cut into chunks, and each chunk gets a vector;
  all of it is stored in one transaction, so a file that is refused or fails half-way leaves nothing behind.
- A file is a PDF when the PDF engine can read it, whatever its name or declared type says. The file name is
  kept only as a label: the stored document is named after the upload's id.
- A page without a text layer (a scanned page) is read with OCR: OCRmyPDF with Tesseract, in a child process,
  on those pages only; pages with a text layer keep it. `ocr_pages` lists the pages read by OCR and `ocr_engine`
  names the tool and version (`null` when no page needed OCR); a page in neither list had a text layer.
  The image holds English language data only (`APP_UPLOADS__OCR_LANGUAGES`, `eng`).
- A page that gives no text even after OCR is listed in `pages_without_text` and the status is then `partial`.
  The app cannot tell an empty page from one OCR could not read, or that ran past the page time limit
  (`APP_UPLOADS__OCR_PAGE_TIMEOUT_S`, 60 s), so all are listed.
- The same bytes sent again by the same learner into the same course answer `200` with the upload stored
  before and add nothing, recognised before any page is read (no second OCR); a new file answers `201`.
- Refusals, each with its own code and nothing stored: `413 upload_too_large` (over `APP_UPLOADS__MAX_BYTES`,
  20 MB by default), `422 not_a_pdf`, `422 too_many_pages` (over `APP_UPLOADS__MAX_PAGES`, 50 by default),
  `422 encrypted_pdf` (locked with a password), `422 no_text_found` (no page gave text, OCR included),
  `409 course_not_ingested`. An OCR tool that is missing, fails or runs past the time limit of the whole file
  answers `503 ocr_unavailable`. A failing embedding server answers as for ingestion: `503 embedding_unavailable`
  or `502 embedding_failed`.
- `GET /v1/uploads` lists the learner's uploads, `GET` and `DELETE /v1/uploads/{upload_id}` read and delete
  one. With another learner's key an upload's id answers `404`, exactly like an id that does not exist.
  Deleting an upload removes its passages and vectors; deleting a learner removes that learner's uploads.
- `POST /v1/search` and `POST /v1/ask` take the learner's key as an optional `Authorization: Bearer` header.
  Without it they use the course material only; with it also that learner's uploads in the course, and every
  hit and citation carries `origin`: `course` or `upload`. A key that belongs to no learner is a `401`, never
  treated as no key. Explanations of practice questions always use the course material only.
- Ingesting a course again never touches uploads, and a course's counts (`GET /v1/courses/{course_id}`) never
  include them.
- An upload gets its vectors in the embedding space configured when it is uploaded. After a change of the
  embedding model it is not found until it is uploaded again; the course itself stays searchable.
- The trace of an upload has one `upload` span with the byte, page, OCR page and chunk counts and the upload's
  id, and inside it an `ocr` span (pages sent, pages read, tool) when some page needed OCR; the file's name and
  text are never written to a span or a log line.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness: `{"status": "ok"}` while the process is serving HTTP |
| `GET` | `/v1/config` | Effective configuration: app version and settings, every secret masked |
| `GET` | `/ready` | Readiness: 200 `{"status": "ok", "checks": {"db": "ok", "embedder": "ok", "ocr": "ok"}}` when the database, the embedding server and the OCR program answer (with reranking on, also `"reranker"`); 200 with `"status": "degraded"` and the check `"unavailable"` when only a model server is down, since searches then still answer on a weaker path, or the OCR program is missing, since then only uploads of scans fail; 503 in the error envelope naming each failed check when the database is down |
| `GET` | `/v1/courses` | The enabled courses in the configured order: `id`, `title`, `description`, `language` |
| `GET` | `/v1/courses/{course_id}` | One course, its stored `corpus` counts (documents, sections, learning objectives, chunks), the configured `embedding_space` and the number of the course's `vectors` in it (0 after a change of model until the next ingestion); 404 for a course not served |
| `POST` | `/v1/search` | The passages of a course closest to a question: `status` (`ok` / `empty` / `degraded`) and `degraded_reason`, `hits` with score, rank and `origin` (`course` / `upload`), with a learner's key also from that learner's uploads (401 for a key of no learner), the `strategy`, `reranked`, `k`, `min_score` and `embedding_space` used; 404 for a course not served, 409 for a course not fully embedded, 502 when the embedding or rerank server answers with an error (see "Search") |
| `POST` | `/v1/ask` | An answer to a question about a course: `answer`, `abstain_reason`, `citations` (passage, section, file, pages, `origin`), `invalid_citations`; with a learner's key also from that learner's uploads (401 for a key of no learner); grounded on the course's passages or not by `APP_ASK__MODE`; 404 for a course not served, 409 / 502 when the search cannot run, 502 / 503 when the model provider fails (see "Ask") |
| `POST` | `/v1/chat` | The tutor's reply to one message about a course: `reply`, `citations`, `invalid_citations`, `terms`, `tool_calls` (tool and status), `conversation_id`; with a learner's key its search also covers that learner's uploads (401 for a key of no learner); 404 for a course not served, 502 `step_limit_reached`, 502 / 503 when the model provider fails (see "Chat") |
| `POST` | `/v1/examiner` | The examiner's reply to one message about practice or the learner's own results (`Authorization: Bearer <key>`, otherwise 401): `reply`, `session_id`, the open `question` without its key, `tool_calls` (tool and status), `conversation_id`; 404 for a course not served, `session_not_found`, `item_not_in_session`; 502 `step_limit_reached`, 502 / 503 when the model provider fails (see "Examiner") |
| `POST` | `/v1/messages` | The reply to any message about a course, with the `route` the classifier chose: `tutor`, `examiner` (needs a learner's key) or `other`; 400 `message_refused` for an attack on the instructions. As `/v1/chat` and `/v1/examiner` it takes a `conversation_id`: 409 `conversation_busy` / `conversation_full`, 404 `conversation_not_found` (see "Conversations") |
| `POST` | `/v1/admin/courses/{course_id}/ingest` | Ingest a course (needs the `X-Admin-Key` header, otherwise 401): per-file outcome, removed files, stored counts, embedding space and vector count, and `question_bank_items`, the questions its bank now offers, and `glossary_terms`, its stored terms; 422 `question_bank_invalid` or `glossary_invalid` for a file that cannot be used, with nothing written |
| `POST` | `/v1/admin/learners` | Register a learner (needs the `X-Admin-Key` header): `learner_id` and the `api_key` its requests carry, shown only here |
| `DELETE` | `/v1/admin/learners/{learner_id}` | Remove a learner with every session, answer and conversation it has (needs the `X-Admin-Key` header): 204; its key opens nothing afterwards; 404 for a learner that does not exist |
| `POST` | `/v1/exams/sessions` | Start a practice session of the learner (`Authorization: Bearer <key>`, otherwise 401) on a course or one learning objective: 201 with `session_id`, `question_count`; 404 for a course not served, 409 `question_bank_empty`, 422 `unknown_objective` |
| `GET` | `/v1/exams/sessions/{session_id}/next` | The first question without an answer, without its key, or `finished`; 404 `session_not_found` |
| `POST` | `/v1/exams/sessions/{session_id}/answers` | Answer one question: `correct` and `keys`; the same answer again changes nothing; 409 `already_answered`, 422 `unknown_option`, 404 `item_not_in_session` / `session_not_found` |
| `POST` | `/v1/exams/sessions/{session_id}/explanations` | Explain a wrongly answered question from the course's passages: `explanation`, `abstain_reason`, `passages` (each with `cited`), `invalid_citations`; 409 `answered_correctly` / `not_answered`, 404 `item_not_in_session` / `session_not_found`; search and model failures as `/v1/ask` |
| `GET` | `/v1/exams/sessions/{session_id}/result` | Answered and correct counts, the course's pass mark and, once all is answered, `passed`; 404 `session_not_found` |
| `POST` | `/v1/courses/{course_id}/uploads` | Add a PDF as the learner's own material in the course (multipart field `file`, `Authorization: Bearer <key>`): 201 with `upload_id`, `status` (`ready` / `partial`), `page_count`, `pages_without_text`, `ocr_pages`, `ocr_engine`, `chunks`; 200 for the same bytes again; 413 / 422 / 409 with a code for a refused file, 503 `ocr_unavailable` (see "Uploads") |
| `GET` | `/v1/uploads` | The learner's uploads in every course, oldest first |
| `GET` | `/v1/uploads/{upload_id}` | One upload of the learner; 404 for an unknown id and for another learner's upload alike |
| `DELETE` | `/v1/uploads/{upload_id}` | Delete one upload of the learner with its passages, and the learner's conversations in its course: 204; 404 as above |
| `GET` | `/v1/progress?course_id=...` | The learner's answers per learning objective over all sessions (see "Practice exams"); 404 for a course not served |


## Errors and request ids

Every response carries an `X-Request-ID` header. A client may send its own id (letters, digits,
`.`, `_`, `-`, up to 128 characters) and gets it back; otherwise the app generates a UUID. The same
id goes with every call the app makes to another service while handling the request, and it is in
every log line written meanwhile, so a response can be matched with its
logs.

Every error has the status code that fits it and one body format:

```json
{"status": "error", "error": {"code": "not_found", "message": "Not Found"}, "request_id": "..."}
```

`code` is stable for programs to read: `not_found`, `method_not_allowed`, `unauthorized`, `ingest_failed`,
`ingest_conflict`, `embedding_failed`, `embedding_unavailable`,
`internal_server_error` and so on. A 422 also lists `details` with the location and reason of each invalid field; the values that were
sent are not echoed. A body that cannot be read as JSON at all (for example bytes in another encoding) is a 400
with the code `bad_request`, on every endpoint that takes a JSON body. A 503 from `/ready` lists the failed checks the same way, for example
`{"loc": ["checks", "db"], "msg": "unavailable"}`. A 500 never shows the exception; it is written to the log with the
traceback and the request id.

```powershell
curl.exe -i http://127.0.0.1:8000/nope
curl.exe -i -H "X-Request-ID: my-test-1" http://127.0.0.1:8000/health
```

## Traces

Every request is traced with [OpenTelemetry](https://opentelemetry.io/docs/languages/python/): one span for the
request, one for each database query and each call to the embedding server and the model provider, and one for
each stage of our own code, such as `search` and `generate_answer`. A retried model call shows as several call spans
inside `generate_answer`. A chat has one `tutor` span with its model calls and one `execute_tool` span per tool call,
which holds the tool (`gen_ai.tool.name`), its place (`tool.order`), `tool.status` and the ids of the passages or the
term it returned (`tool.returned_ids`), never its arguments: the model writes them from the learner's words. A message
to the examiner has an `examiner` span with the same `execute_tool` spans; a call of `query_progress` also holds the
SQL the model wrote (`db.query.text`), so that a refused query shows what was attempted.
The classifier's decision is a `guard` span with `guard.route`, `guard.injection_probability`, `guard.decision` (`passed` or
`refused`) and `guard.questions`, a hash of the wording it was asked with. A classifier that refused to name a route
leaves `guard.route` out. `guard.exchanges` is the number of earlier exchanges it read; when there were any,
`guard.alone.route` and `guard.alone.injection_probability` hold its answers about the message alone, and
`guard.injection_probability` is the higher of the two.
A stage that fails ends with the status ERROR and the error's class in `error.type`; error messages, query values and
request bodies are never written to a span. So a trace holds no text of a learner, except words the model copied
into its SQL.

Every response names its trace in the standard
[`traceresponse`](https://www.w3.org/TR/trace-context-2/#traceresponse-header) header
(`00-<trace id>-<span id>-<flags>`), and the request span keeps the request id as
`http.response.header.x_request_id`, so a log line leads to its trace.

Spans are sent in batches over OTLP/HTTP from a background thread, so a trace backend that is down slows no
request. In the Compose stack they go to the `jaeger` service, which keeps them in memory; its UI and query API are
at `http://127.0.0.1:16686` (`JAEGER_PUBLISHED_PORT`), e.g. `curl.exe http://127.0.0.1:16686/api/v3/traces/<trace id>`.
Where they go is set by the standard variables, e.g. `OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318`;
`OTEL_PYTHON_FASTAPI_EXCLUDED_URLS=health,ready` leaves the health checks untraced and `OTEL_SDK_DISABLED=true`
switches tracing off. Without an endpoint the exporter tries `http://localhost:4318`, logs in plain text that it cannot
send, and a server stop then waits about 10 s for the last batch. Unit tests pass their own tracer provider to `build_app` and read the spans from memory.

## Development checks

```powershell
poetry run ruff format --check .
poetry run ruff check .
poetry run mypy .
poetry run pytest
```

A plain `pytest` needs no server and no model files. The database tests and the model-server checks below
run only when asked for.

CI (`.github/workflows/ci.yml`) runs all of them on every push to `main` and every pull request: the checks and
unit tests, `pytest -m database`, and `pytest -m "embedding_server or rerank_server"` on a stack started from
`compose.yaml` with the two invented courses. It downloads the model files of `models.sha256` once and keeps them in the Actions cache.

### Database tests

`tests/integration/test_corpus_sql.py` runs the app's corpus SQL and its migration run against a real PostgreSQL
with pgvector: counts and vector counts per course, the chunks still missing a vector in a space, the lock that
keeps two ingestions of one course apart, and the app role's rights on a newly created vector table.
`tests/integration/test_embedding_space_change.py` plays a change of the embedding model: the migration run
prepares the new space, and the next ingestion adds a vector for every stored chunk there while the old space
keeps its own. `tests/integration/test_ingest_sql.py` changes a course the way an author does (a source dropped
from the manifest, a PDF saved again) and checks what ingestion deletes, also next to a course with files of the
same names. `tests/integration/test_search_sql.py` checks the search statements: the closest passages of the
asked course only, with their similarity, and a course's coverage by vectors per space.
`tests/integration/test_exam_sql.py` runs practice sessions on the real tables: a question that left the bank,
a session asked for by another learner, two answers to one question (also sent at the same time), progress next
to other learners' and other courses' answers, a learner found by its key, and a removed learner's rows gone
while another learner's stay. `tests/integration/test_progress_sql.py` sends queries as a model could write them:
changes, reads past the two views, attempts to choose another learner, a query without end;
`tests/integration/test_examiner_sql.py` shows that the running app sends them as the progress role. The tests start a
throwaway container of the stack's database image with Testcontainers, prepare it
with the app's own migration run and remove it at the end; the stack's database is never touched. They need
Docker running and nothing else:

```powershell
poetry run pytest -m database
```

A plain `pytest` leaves them out (marker `database`); without Docker they fail, never skip. Run them after any
change of the SQL in `ingest/repository.py`, `retrieval/repository.py`, `exams/repository.py` or
`learners/repository.py`, of `exams/progress_sql.py`, of `migrate.py` or of a migration file.

### Reference vectors

**What they are.** `tests/integration/data/embedder_reference.json` holds the vectors that the model's reference
implementation (sentence-transformers on CPU, the pinned revision downloaded from Hugging Face) gives for five
invented texts: four passages, among them a Russian text and one longer than the model's limit of 512 tokens, and
one query. The file also names the model, the revision, the passage and query prefixes and the library versions
the vectors were made with.

**How the check uses them.** `tests/integration/test_embedding_server_reference.py` sends the same texts through
the app's own embedding client to the running embedding server, with the model, revision and prefixes named in
the file, and expects every vector to point the same way as the reference (cosine at least 0.9999). It sees what
an HTTP status cannot: a lost or wrong prefix, token ids sent instead of text, a long text cut in another place,
other model files, a changed server image or client library. It needs the stack (`docker compose up -d --wait`)
and runs only when asked for:

```powershell
poetry run pytest -m embedding_server
```

A plain `pytest` leaves it out (marker `embedding_server`); asked for without a server, it fails instead of being
skipped, so a check that did not run can never look like one that passed. Run it after any change of the
embedding client, its libraries, the server image or the model files: none of these is part of the embedding
space, so only this comparison shows that the vectors stayed the same.

**When to make new reference vectors.** Only for another model, revision or prefixes. Never because the check
fails after an upgrade of the server image, the client or its libraries: that failure is the finding, and new
reference vectors would hide it.

**How.** `tools/make_embedder_reference.py` makes the file in a throwaway container, with the library versions
pinned to those the current file was made with. From `app/`:

```powershell
docker run --rm -v "${PWD}/tools:/tools:ro" -v "${PWD}/tests/integration/data:/out" python:3.14.8-slim-trixie sh -c "pip install -q --root-user-action=ignore --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 && pip install -q --root-user-action=ignore sentence-transformers==6.1.0 transformers==5.20.1 && python /tools/make_embedder_reference.py --out /out/embedder_reference.json"
```

It downloads about 700 MB (the libraries and the model). For another model, add the values of
`APP_EMBEDDING__*` from `.env` at the end: `--model <model> --revision <revision> --passage-prefix "<prefix>"
--query-prefix "<prefix>"`. Run with the defaults, the command gives exactly the vectors in the committed file;
`git diff` on the file then shows no change. Commit the new file together with the `.env.example` change, then
run the check against the stack with the new model.

### Rerank server

`tests/integration/test_rerank_server.py` sends a question and 40 invented passages, the one answer among them at
place 35, through the app's rerank client to the running rerank server, and expects 40 scores with the highest at
place 35. The unit tests of the client play a server that answers best first and takes at most 32 texts per
request; this check confirms both on the real server, and that its model still tells an answer from unrelated
text. It needs the stack and runs only when asked for (marker `rerank_server`; without a server it fails):

```powershell
poetry run pytest -m rerank_server
```

The same checks, a secret scan and a check that app code contains no course-specific names run as
pre-commit hooks from the repository root:

```powershell
app\.venv\Scripts\pre-commit install          # once, from the repository root
app\.venv\Scripts\pre-commit run --all-files
```
