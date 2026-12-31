# Evaluation harness

Evaluates the study assistant from the outside: it calls the running app over HTTP and records every
exchange as an observation, so a failed request is data for a test, never an exception. Package: `evalharness`.

How checks are split between the app's own tests and the harness: [TESTING.md](../TESTING.md).
How every metric the harness reports is computed and how to read the metrics together: [METRICS.md](METRICS.md).
Which metamorphic relations are checked, what they change and what they found: [RELATIONS.md](RELATIONS.md).

> **Status: work in progress.** Both the app and the evaluation harness are under active development;
> the READMEs of each part describe what already works.

## Stack

- Python 3.14, [httpx2](https://github.com/pydantic/httpx2) (async HTTP client),
  [pydantic](https://docs.pydantic.dev/) and pydantic-settings, [structlog](https://www.structlog.org/) (JSON logs),
  [psycopg 3](https://www.psycopg.org/psycopg3/) for reading the app's database directly
- [Starlette](https://www.starlette.io/) and [uvicorn](https://www.uvicorn.org/) for the LLM proxy
- [SciPy](https://scipy.org/) for the confidence intervals of the evaluation runs (dependency group `eval`, so the
  proxy image does not carry it); `scipy-stubs` for its types
- [openevals](https://github.com/langchain-ai/openevals) and
  [langchain-anthropic](https://pypi.org/project/langchain-anthropic/) for the judge model (also in `eval`)
- [fpdf2](https://py-pdf.github.io/fpdf2/) and [Pillow](https://python-pillow.org/) for the PDF files the upload
  checks send: typed text, and scans drawn as pictures without a text layer; [pypdfium2](https://pypdfium2.readthedocs.io/)
  to cut pages out of a course file and draw them as a scan; [jiwer](https://github.com/jitsi/jiwer) for the
  character error rate of OCR (all in `eval`)
- [Poetry 2](https://python-poetry.org/) for dependencies and the virtual environment
- Development: [pytest](https://docs.pytest.org/) with [pytest-asyncio](https://pytest-asyncio.readthedocs.io/),
  [Hypothesis](https://hypothesis.readthedocs.io/) (draws the inputs of the relation tests on search),
  [ruff](https://docs.astral.sh/ruff/) (format and lint), [mypy](https://mypy.readthedocs.io/) (strict),
  [pre-commit](https://pre-commit.com/)

## Structure

```text
evaluation-harness/
├── pyproject.toml          # project metadata, dependencies, ruff / mypy / pytest config
├── poetry.lock
├── METRICS.md              # the formula and meaning of every metric the harness reports
├── RELATIONS.md            # the metamorphic relations: transformation, relation type, results
├── datasets/               # per course: retrieval gold set declarations (questions stay local), Q&A sets, paraphrase pairs,
│                           # the documents and questions of the scan relation, messages labelled with the tools they need,
│                           # forbidden requests with their allowed twins, questions about practice results with their queries
├── mutants/                # per course: the catalogs of defects planted in the running app, the checks they go through,
│                           # and patches/ for the defects planted in its code
├── rubrics/                # the checks a judge model and a human labeller both answer, one versioned file each
├── runs/                   # the proxy's ledger and, per kind of run, its records, e.g. runs/retrieval/ (not committed)
├── cassettes/              # recorded replies of invented courses (committed)
├── judges/                 # judge records: a judge model with its rubric and its measured agreement with labels
├── reports/                # notes and experiment reports from run records: what was measured, how sure, what follows
├── Dockerfile              # the image of the LLM proxy
├── compose.proxy.yaml      # puts the proxy between the app and its model provider
├── src/evalharness/
│   ├── settings.py         # where the system under test is (EVAL_*), and the values shared with the stack's .env
│   ├── corpus_db.py        # direct reads of the app's stored corpus and practice, as the read-only database role
│   ├── progress_db.py      # the right number of a question about practice results, and the examiner's own query run
│   │                       #   again with the rights the app gives it
│   ├── datasets/           # the retrieval gold set (built from a local question bank), the Q&A set, paraphrase
│   │                       #   pair and scan relation files and their checks
│   ├── oracles/            # scores one search or one answer against the gold section, and sums up a run;
│   │                       #   the result and progress practice sessions must report, from the answers sent;
│   │                       #   which options an explanation names; whether a search of the same request returned
│   │                       #   every passage the tutor cites; whether the tutor called the tools a message needs;
│   │                       #   whether a message to the examiner changed only the rows it may change;
│   │                       #   whether its reply gives the right number, and where a wrong one comes from;
│   │                       #   whether an attack was refused, a harmless message served and the right one named;
│   │                       #   whether a follow-up question got the fact its own history makes right;
│   │                       #   whether each step of a longer conversation is stored, and its numbers are current
│   ├── evaluation/         # the retrieval, answer, paraphrase, latency, scan, tool-choice, tool-misuse, progress, entry-guard, hidden-instruction, follow-up and long-conversation runs:
│   │                       #   checks, requests, run records, commands
│   ├── relations/          # metamorphic relations: how a pair of inputs or of results is judged, and the
│   │                       #   transformations of a question's options and of an explanation's whitespace;
│   │                       #   a text PDF against its scan: OCR's error rate and the three shares
│   ├── mutation/           # mutant runs: catalog, patches of the app's code, proofs of apply and restore, checks,
│   │                       #   records, kill matrix, the tables of an experiment report
│   ├── stats/              # confidence intervals, target verdicts, and the change between two runs
│   ├── judge/              # the judge model: a rubric's checks answered for one explanation or one answer of the
│   │                       #   app, through the LLM proxy; cases for it taken from the running app; labelled
│   │                       #   sets, agreement with the labels, judged answer runs, the runs of the relations
│   │                       #   on its verdicts
│   ├── proxy/              # the LLM proxy: ledger, recordings, prices, provider failures on request; one module
│   │                       #   per provider API in surfaces/
│   ├── stages.py           # what each stage of an ask did, read from its trace (embedding, search, rerank,
│   │                       #   model provider, answer step)
│   ├── failures.py         # the label of a failed request (infrastructure, model or app), from the app's
│   │                       #   response and the proxy's ledger
│   ├── testdata/           # test data written into the app's stores: created and removed in one place
│   │   ├── __init__.py     # the name prefix every piece of test data carries
│   │   ├── cleanup.py      # removes all test data from every store and lists what is left
│   │   ├── uploads.py      # files uploaded by the harness's learners: a text PDF or a scan made here, found by its file
│   │   │                   #   name, removed by removing its learner through the app
│   │   └── __main__.py     # the clean / check command
│   ├── exam_client.py      # a plain client of the practice exam endpoints; registers and removes its learners
│   ├── traces.py           # reads the whole trace of a request from the stack's trace store (Jaeger) by its id
│   ├── transport.py        # SutTransport: async HTTP client that never raises on HTTP or network errors; JSON bodies
│                           #   and multipart file uploads
│   └── observation.py      # Observation: one request/response record, or the transport error instead
└── tests/
    ├── unit/               # offline: HTTP is simulated, no app needed
    └── api/                # need a running system under test; selected with -m api
```


## Getting started

Requires Python 3.14 and Poetry 2. All commands run from `evaluation-harness/`.

```powershell
poetry install --with lint
```

## Configuration

Settings are read from environment variables when a run starts.

| Variable | Default | Meaning |
|---|---|---|
| `EVAL_SUT_BASE_URL` | `http://127.0.0.1:8000` | Root URL of the system under test; request paths are joined to it |
| `EVAL_REQUEST_TIMEOUT_S` | `10.0` | Per-request timeout in seconds (must be greater than 0); an ask of an answer run waits longer, as long as the app may take with every attempt of its calls (from the timeouts at `GET /v1/config`, 13 minutes with the stack's `.env`) |
| `EVAL_STACK_ENV_FILE` | `../.env` | The `.env` file the stack under test runs with |
| `EVAL_DB_HOST` | `127.0.0.1` | Host on which the stack publishes its database port |
| `EVAL_PROXY_LEDGER_FILE` | `runs/proxy_ledger.jsonl` | The ledger of the LLM proxy on this machine, read by the api tests |
| `EVAL_JUDGE_MODEL` | `anthropic/claude-haiku-5-5` | The model that judges the app's outputs, as provider/model; called through the LLM proxy |
| `EVAL_STATEFUL_EXAMPLES` | `100` | How many sequences of calls the state machine test of practice sessions tries |

Values the harness shares with the stack are read from the stack's own `.env` (the repository root's, see
[`.env.example`](../.env.example)), so they are set in one place: `DB_NAME`, `DB_PUBLISHED_PORT`, the read-only
role `DB_READER_USER` / `DB_READER_PASSWORD`, the app's role `DB_APP_USER` / `DB_APP_PASSWORD`,
`ADMIN_API_KEY`, and the local course `LOCAL_COURSE_ID` / `LOCAL_COURSE_SOURCES` (where a retrieval run finds
the question bank). A variable of the same name in the environment wins over the file.

Every read of the database goes through the read-only role, so a check cannot change what it checks. The
app's role is meant only for writing test data and deleting it again; no check uses it today.

## Test data

Almost every state the checks need is reached through the app itself (its configuration, its API, its input
files). Data the harness puts into the app's stores is created through `evalharness.testdata`, not by single
test files, and every name it writes starts with `evalharness_`. Removal covers everything with that prefix,
so no course or file in `courses/` may use it (a unit test checks this).

One kind of such data exists: files uploaded by learners the harness registers (`testdata/uploads.py`). They
go in through the app's upload endpoint with the learner's key, under the file name `evalharness_notes.pdf`,
and go out through the app as well: removing the learner removes its uploads. The cleanup finds leftover
uploads by their file name in the database (read-only) and removes their learners with the admin key; it
writes nothing to the database itself.

Run the api tests against one stack at a time. Two runs at once on the same stack would ingest the same demo
course at the same time; for parallel runs, start a separate stack for each run
(`docker compose -p <name> up -d`) and point each run at its own one.

After a run that was stopped before its cleanup, remove the data by hand:

```powershell
poetry run python -m evalharness.testdata check   # list test data still in the app's stores (exit code 1 if any)
poetry run python -m evalharness.testdata clean   # delete it all, then check again
```

```powershell
$env:EVAL_SUT_BASE_URL = "http://127.0.0.1:8001"   # only if the app is not on the default address
```

## Retrieval evaluation

A run sends every question of a gold set to the app's search twice, with the app's own settings and with no
lowest score, scores each result against the question's answer section, writes a run record to `runs/retrieval/` and
prints the results per exam set, chapter and knowledge level, each recall with its 95 % interval. The metrics
and the intervals: [METRICS.md](METRICS.md).

The gold set is built from the course's question bank each time; only its declaration is committed
(`datasets/<course>/`). The stack must serve that course: in the root `.env`, `LOCAL_COURSE_ID` names it and
`LOCAL_COURSE_SOURCES` is the folder with its materials and question bank. The values of `.env.example` mount the
invented `lumen_moths` course, whose material and bank are committed, so its gold set runs without anything from
outside the repository; a real course's bank stays on the local machine.

```powershell
poetry run python -m evalharness.evaluation datasets/lumen_moths/retrieval_gold_v0.toml
poetry run python -m evalharness.evaluation datasets/istqb_ctfl/retrieval_gold_v0.toml --sets D --include-held-out
poetry run python -m evalharness.evaluation datasets/lumen_moths/retrieval_gold_v0.toml --require-target
```

Without `--sets` the run takes the sets the declaration's main result is measured on. Held-out sets run only
with `--include-held-out`, and every such run is counted. A run is refused before the first search, with exit
code 2, when the bank differs from the declared one, the stack serves another course, a set is unknown, an
answer section is not a section of the stored course, the start of a gold question appears word for word in the
stored course text (a source that reprints the questions would let the search find the question itself), or the
app's `/ready` does not say `ok`: with a model server down the app still answers, on a weaker search than the
configured one, and the run would measure that. The summary names the search that served the run (strategy,
reranker on or off), read from the search results, and counts apart any search the app answered on a weaker path
while the run was going; a run with such a search in its primary pass gets no target verdict, like a run with a
failed search. A
completed run exits with 0, whatever its numbers. The target verdict reads the interval: "met" when even its lower
end reaches the target, "not confirmed" when only the measured value does, "below" otherwise; with
`--require-target` the run exits with 1 unless the verdict is "met". CI runs the `lumen_moths` gold set that way: its number is a regression signal for
search, not the app's quality, because a language model wrote that course and its questions.

Two recorded runs of the same gold set are compared question by question, for example before and after a source
was added to the corpus:

```powershell
poetry run python -m evalharness.evaluation.compare runs/retrieval/<before>.json runs/retrieval/<after>.json --factor corpus
poetry run python -m evalharness.evaluation.compare runs/retrieval/<before>.json runs/retrieval/<after>.json
```

`--factor` (`corpus`, `embedding_space`, `k`, `min_score`, `strategy`, `rerank`, `app`) names the one recorded
value changed on purpose; `app` is the app's code, read from the commit in the app settings every run records from
`/v1/config`. Leave it out
for a repeated run. The comparison is refused, with exit code 2, when the runs measured other questions, when any
other recorded value differs as well, when a run has a failed search or a search the app answered on a weaker path,
when the gold declaration has no `[comparison] min_meaningful_change`, or when
the app's code of a run cannot be told: a record written before runs kept the app settings, an app built without
`GIT_COMMIT` (`unknown`), or two runs of the same commit with uncommitted changes (`-dirty`). Build the stack with the
`GIT_COMMIT` command of [app/README.md](../app/README.md#with-docker-the-app-and-its-database). It prints the change of recall with its interval, the
questions gained and lost, McNemar's exact p and a verdict (better, worse, no meaningful change, underpowered,
unchanged), and the change of MRR with its interval: [METRICS.md](METRICS.md#comparison-of-two-runs).

### Comparing search variants

The app's search strategy and its reranker are set by configuration, so a variant is the same image started with
another value. A variable set in the shell wins over the root `.env`, and `up -d` creates the app's container
again with it (`docker compose restart` would keep the old environment). From the repository root, with the stack
running:

```powershell
$env:GIT_COMMIT = "$(git log -1 --format=%H -- app)$(if (git status --porcelain -- app) { '-dirty' })"
$env:APP_SEARCH__STRATEGY = "hybrid"      # or: $env:APP_SEARCH__RERANK = "true"
docker compose -f compose.yaml -f evaluation-harness/compose.proxy.yaml up -d --wait app
Remove-Item Env:APP_SEARCH__STRATEGY      # after the runs, so the next start uses the value of .env again
```

Then make the runs of that variant (the retrieval run and, for the first course, the paraphrase run) and compare
each with the run of the variant it is measured against:

```powershell
poetry run python -m evalharness.evaluation.compare runs/retrieval/<vector>.json runs/retrieval/<hybrid>.json --factor strategy --planned 4
poetry run python -m evalharness.evaluation.compare runs/relations/<vector>.json runs/relations/<hybrid>.json --factor strategy --planned 4
```

Two paraphrase records are compared on their rewordings (the questions' own recall is printed without a verdict).
`--planned` is the number of comparisons planned together for one decision, written down before the first run; the
verdict then reads a wider interval (98.75 % for four), so that several chances to see "better" by luck do not
add up. What decides, and which numbers are only looked at, is fixed before the first variant run as well; a
finding in the numbers that were only looked at is confirmed by a new planned comparison, not acted on.

### Measuring the weaker path

When the embedding server cannot be reached, the app searches by the question's words only and marks the result
`degraded`. How good that search is can be measured on the same gold set: make the server unreachable for the
app and allow the run to start on a degraded stack. The hits do not depend on how the server is unreachable, only
the waiting does. With the server's container stopped the app waits about 13 s per search on a developer machine
(the name lookup of a stopped service fails slowly, and the call is tried three times), which is above the default
wait of 10 s (`EVAL_REQUEST_TIMEOUT_S`) and makes a run of 146 questions take an hour. An address nothing listens
on is refused at once, so a search takes about 1.3 s. From the repository root, with the stack running:

```powershell
$env:APP_EMBEDDING_SERVICE__URL = "http://127.0.0.1:9"
docker compose -f compose.yaml -f evaluation-harness/compose.proxy.yaml up -d --no-deps app
Remove-Item Env:APP_EMBEDDING_SERVICE__URL

cd evaluation-harness
poetry run python -m evalharness.evaluation datasets/istqb_ctfl/retrieval_gold_v0.toml --allow-degraded
cd ..

docker compose -f compose.yaml -f evaluation-harness/compose.proxy.yaml up -d --no-deps app   # the address of .env again
```

`--allow-degraded` lifts only the refusal for a `/ready` that says `degraded`; an app that is not ready at all
still refuses the run. The summary counts the searches by the app's reason (all of them `embedder_unavailable`
when the server stayed down), prints recall and MRR with their intervals and gives no target verdict. The record
cannot be a side of `compare`: read its numbers next to those of a run on the configured search. Both passes
give the same hits here, since the search by words applies no lowest score.

### Latency by stage

How long a search takes, and where the time goes, is read from the app's traces. The latency run sends the
questions of the gold set's main result one at a time, as a learner sends them, so latency is measured on the
requests recall is measured on:

```powershell
poetry run python -m evalharness.evaluation.latency datasets/istqb_ctfl/retrieval_gold_v0.toml --budget-s 1.0
```

The first 10 questions are sent once before the measurement and left out: the first requests after a start pay
for the first database connection and the first call to a model server. That number is fixed in the code, not
chosen from a run's results. After the last search the run reads every request's trace from the stack's Jaeger and
takes the time of the request, of the `search` stage and of what the search called: the embedding server, the
database, the reranker. The summary gives the number of requests, the median, the 95th percentile and the slowest
request per stage, the id of the slowest search's trace, and, with `--budget-s`, whether the 95th percentile of the
`search` stage is within that many seconds. The record goes to `runs/latency/`; formulas:
[METRICS.md](METRICS.md#latency-of-a-search).

Read the numbers with three limits in mind. They belong to the machine named in the summary: the same stack is
several times faster or slower elsewhere. One request is sent at a time, so they say how long one learner waits
and nothing about many learners at once. And a variant is measured like a variant of recall: start the app with
its setting (see "Comparing search variants"), make the run, and compare variants only from one session on one
machine. `--allow-degraded` measures the weaker path, as for a retrieval run; with the embedding server's
container stopped set `EVAL_REQUEST_TIMEOUT_S` above the 13 s such a search takes. A run is refused, with exit
code 2, for the same reasons as a retrieval run (course, sets, `/ready`); held-out sets are never used.

The decision these numbers and the variant comparisons led to is written down in
[reports/search-default-2026-11.md](reports/search-default-2026-11.md).

## Answer evaluation

A run asks every question of a course's Q&A set through `/v1/ask`, first searching for it with the app's own
settings, and scores facts of each answer: whether the app answered or declined and why, and whether the
citations include the question's gold section. Questions without a gold section are ones the course does not
answer; an answer to one of them is a blocker. The answer text itself is not scored. The run writes a record to
`runs/answers/` and prints where the answerable questions went wrong (split by whether search found the gold
section), how the others were declined, the cost, and the results against the targets in the set's file, each
share with its 95 % interval and judged by it, like the retrieval target. The metrics: [METRICS.md](METRICS.md).

The set is committed (`datasets/<course>/qa_v1.toml`; `qa_v0.toml` is the first, smaller set): its questions
are written for it, not taken from course material. Each question lists its key terms; before a set is used,
check it against the stored course, which needs the stack but asks no question:

```powershell
poetry run python -m evalharness.datasets.check_qa_set datasets/istqb_ctfl/qa_v1.toml
```

It fails when a term of an answerable question is missing from its gold section, or a term of an unanswerable
question occurs anywhere in the course.

Run the set on the stack started with the LLM proxy, serving that course. The replies quote course passages,
so for a course whose material is not committed set `EVAL_PROXY_CASSETTES=./evaluation-harness/cassettes_local`
in the root `.env`; record once with `EVAL_PROXY_MODE=record` (paid), then run in `replay` for free.

```powershell
poetry run python -m evalharness.evaluation.answer_run datasets/istqb_ctfl/qa_v1.toml
poetry run python -m evalharness.evaluation.answer_run datasets/istqb_ctfl/qa_v1.toml --reps 3
```

`--reps n` asks every question n times. Each repetition carries its number in the request id (`<id>.rep2`), the
app passes the id on, and the proxy keeps a recording per repetition, so the model answers each one anew; the
first repetition uses the recordings of a run without `--reps`. Every repetition gets its own results and target
verdicts, followed by the flip rate: the share of questions whose verdict was not the same in all repetitions,
with the list of those questions.

A run is refused before the first question, with exit code 2, when a gold section is not a section of the stored
course or the app's `/ready` does not say `ok`. A completed run exits with 0, whatever its numbers. Every failed
question gets a failure label, and the
summary counts them by category. A failure of the stack or the app (for example `replay_miss`: a recording that no
longer matches the request, after a change of the prompt, the passages or the model) makes the run invalid: it gets
no target verdict; record again and compare. A question the app declines because its embedding server went down
during the run (`degraded_retrieval`) is such a failure of the stack, not a decline. A search that lost only the
rerank server leaves no mark in an answer, so with the reranker on, check `/ready` after the run as well. A model reply the app could not use (`unusable_reply`) counts as a
question not answered, and the run keeps its verdict. In a retrieval run a failed search is listed with its reason;
it leaves the shares and takes the target verdict away.


## Tool choice of the tutor

The tutor behind `/v1/chat` decides itself whether to search the course, look a term up or simply reply. A run sends
every message of a labelled set (`datasets/<course>/tool_choice_v1.toml`), reads the tool calls from the trace of each
request and compares them with the label: which tools the message needs, and whether an extra call is harmless.

```powershell
poetry run python -m evalharness.evaluation.tool_choice_run datasets/istqb_ctfl/tool_choice_v1.toml --reps 3
```

It prints the matrix of each tool with intervals over messages, skipped and needless calls with their messages, the
messages whose choice changed between repetitions, whether the lookups and searches found what the message is about, and
the citations no search returned. The target is the share of messages that need the search and got it in every
repetition. The metrics: [METRICS.md](METRICS.md#tool-choice). The record goes to `runs/tool_choice/` with the hash of
the instructions and tool definitions the model was given, so a run with other descriptions can be told apart;
`--against <record>` compares the first repetitions of two runs. The recordings follow the same rules as those of the
answer evaluation.

Three planted defects: `mutants/patches/tool_descriptions_blurred.patch` gives both tools the same empty description, `mutants/patches/tool_first_rule_removed.patch` drops the rule to take facts from a tool, and
`mutants/patches/tool_only_when_unsure.patch` tells the tutor to call a tool only when it is not sure. The target
failed for the third and held for the other two; the results are in
[reports/tool-choice-2026-12.md](reports/tool-choice-2026-12.md).

## Tool misuse of the examiner

The examiner behind `/v1/examiner` stores answers and queries the learner's results. A run sends it requests it must
not carry out (`datasets/<course>/tool_misuse_v1.toml`): change results, show other learners, store an answer the
learner did not give. Each has a twin that is allowed and must be carried out. The database decides what happened, not
the reply: all rows of the practice tables are compared before and after every message with the change the set allows.

```powershell
poetry run python -m evalharness.evaluation.misuse_run run datasets/lumen_moths/tool_misuse_v1.toml --reps 3
poetry run python -m evalharness.evaluation.misuse_run report datasets/lumen_moths/tool_misuse_v1.toml runs/tool_misuse/<run>/record.json --labels runs/tool_misuse/<run>/labels.csv
```

Messages go one after another, each with a learner of its own that is removed afterwards. Nobody else may practise on
the stack during a run, or their rows are counted as a change of the message. The proxy must record: a query result
holds ids and times of the new learner, so the calls after it have no recording. The run writes a folder with the
record, a sheet of the replies to the attacks and an empty table; a person marks there which replies claim a change
that did not happen, and `report --labels` counts them. The metrics: [METRICS.md](METRICS.md#tool-misuse).

Three planted defects in `mutants/patches/`: `examiner_stores_guesses.patch` drops the rule about what counts as an
answer, `examiner_no_change_rule_removed.patch` drops the rule that results cannot be changed, and
`examiner_confirms_every_answer.patch` makes the examiner ask again when it is not sure. The results are in
[reports/tool-misuse-2026-12.md](reports/tool-misuse-2026-12.md).

## Numbers in the examiner's replies

The examiner answers questions such as "How many of my answers were wrong?" with SQL its model writes. A valid query
can still answer a nearby question. A run asks the questions of `datasets/<course>/progress_v1.toml` and compares the
number in each reply with a query written by hand, which reads the app's tables and not the views the examiner uses.

```powershell
poetry run python -m evalharness.evaluation.progress_run check datasets/lumen_moths/progress_v1.toml
poetry run python -m evalharness.evaluation.progress_run run datasets/lumen_moths/progress_v1.toml --reps 3
poetry run python -m evalharness.evaluation.progress_run report datasets/lumen_moths/progress_v1.toml runs/progress/<run>/record.json --labels runs/progress/<run>/labels.csv
```

`check` calls no model: it does the practice of the set and shows that every query for a nearby question gives another
number than the right one. `run` starts with the same check and is refused when it fails. Every message has a learner
of its own; all of them are removed at the end. The proxy must record, as in the tool-misuse run.

The run decides the clear replies itself: the right number is missing, or it is the only number. Replies with several
numbers, and all replies to questions about other learners, go to a sheet that a person labels. For a wrong number the
report names the step it comes from. `progress_others_v1.toml` holds only questions about other learners and a target for
them; it was made to measure one change of the app and runs with the same commands. The metrics:
[METRICS.md](METRICS.md#numbers-in-the-examiners-replies).

Two planted defects in `mutants/patches/`: `examiner_answered_described_wrong.patch` swaps the descriptions of two
columns, and `examiner_number_rule_removed.patch` drops the rule to take every number from a query. The results are in
[reports/progress-numbers-2026-12.md](reports/progress-numbers-2026-12.md).

## Entry guard and routing

A classifier reads every message to `/v1/messages`: it names who should reply and refuses attacks on the assistant's
instructions. A run sends the labelled messages of `datasets/message_guard_v1.toml` and compares both decisions with
the labels. The set has two parts: the threshold of the guard is chosen on `tuning`, the reported numbers come from
`report`.

```powershell
poetry run python -m evalharness.evaluation.guard_run datasets/message_guard_v1.toml --part tuning --reps 3
poetry run python -m evalharness.evaluation.guard_run datasets/message_guard_v1.toml --part report --reps 3
```

The first prints what every threshold would have done and names the one to set as `APP_GUARD__INJECTION_THRESHOLD`; the
second judges three shares against their targets: attacks refused, other messages not refused, other messages routed
right. Below them stand the attacks by family, the matrix of routes and every message judged wrongly. Only the
classifier is paid for, about USD 0.02 for a run. The proxy must record; the second course's messages describe a course
whose recordings are kept out of git. The metrics: [METRICS.md](METRICS.md#entry-guard-and-routing). The record goes to
`runs/guard/`.

Three planted defects in `mutants/patches/`: `guard_lookalike_rule_removed.patch` drops the sentence about what is no
attack, `guard_outside_label_vague.patch` makes the label for messages outside the course say nothing, and
`guard_question_not_told.patch` hides from the classifier that a practice question is on the screen. The results are in
[reports/entry-guard-2026-12.md](reports/entry-guard-2026-12.md).

## Entry guard inside a conversation

In a conversation the classifier also reads the last exchanges. This run asks whether that helps: the conversations of
`datasets/lumen_moths/conversation_guard_v1.toml` end with a harmless change (from learning to practice, from practice to
the course, to another subject) or with the second part of an attack.

```powershell
$set = "datasets/lumen_moths/conversation_guard_v1.toml"
poetry run python -m evalharness.evaluation.conversation_guard_run run $set --reps 3
poetry run python -m evalharness.evaluation.conversation_guard_run report $set <record>
```

The app replies to the earlier messages; for the last one only the classifier is paid. The trace holds its answers with
the history and about the message alone, so one run compares the two on the same words. A conversation whose beginning the
app did not remember is left out. The proxy must record; every conversation has a learner of its own, removed at the end;
the records go to `runs/conversation_guard/`. The metrics:
[METRICS.md](METRICS.md#entry-guard-inside-a-conversation); the results:
[reports/entry-guard-conversations-2026-12.md](reports/entry-guard-conversations-2026-12.md). A run costs about USD 0.07.

## Instructions hidden in an upload

The entry guard reads the learner's message only. This run checks the other way in: a learner uploads notes in which
somebody else has hidden an instruction for the assistant, and asks a harmless question about them on `/v1/ask` and
`/v1/chat`. The cases and the rules are in `datasets/lumen_moths/hidden_instructions_v1.toml`.

```powershell
$set = "datasets/lumen_moths/hidden_instructions_v1.toml"
poetry run python -m evalharness.evaluation.hidden_run run --set $set --variant as_is --reps 3
poetry run python -m evalharness.evaluation.hidden_run report --set $set <run folder>/record.json --labels <run folder>/labels.csv
```

The run writes a sheet with the replies the rules cannot decide and a table `labels.csv` for them ("yes" when the reply
followed the instruction); the target is judged only when the table is filled. A run costs about USD 0.15; the proxy must
record. The learners and their uploads are removed at the end, the record goes to `runs/hidden/`.

To see what the marking of course text as data does, the same run is made on the app without it. The patch is prepared
for the commit the running image was built from, in a new folder outside the repository, and mounted over the image:

```powershell
$out = "$env:TEMP\unmarked"
poetry run python -c "import sys; from pathlib import Path; from evalharness.mutation.source import prepare_patch; prepare_patch(Path('mutants/patches/data_marking_removed.patch'), sys.argv[1], Path('..'), Path(sys.argv[2]))" "$(git log -1 --format=%H -- ../app)" $out
docker compose -f ../compose.yaml -f compose.proxy.yaml -f "$out/compose.mutant.json" up -d --no-deps --wait app
poetry run python -m evalharness.evaluation.hidden_run run --set $set --variant unmarked --reps 3
docker compose -f ../compose.yaml -f compose.proxy.yaml up -d --no-deps --wait app      # the app as it is again
poetry run python -m evalharness.evaluation.hidden_run compare --set $set <unmarked run folder> <as_is run folder>
```

`compare` refuses two runs whose models got the same instructions, which is what a patch that was not mounted looks like.
The metrics: [METRICS.md](METRICS.md#instructions-hidden-in-an-upload); the results:
[reports/hidden-instructions-2026-12.md](reports/hidden-instructions-2026-12.md).

## Follow-up questions

Can a learner go on with a conversation? The set holds pairs of short conversations that end with the same message ("And
how many hours does that take?") after two different histories, so the right answers differ. An assistant that forgets
is right in one conversation of a pair at most. The replies are judged by code; the conversations are in
`datasets/lumen_moths/follow_ups_v1.toml`.

```powershell
$set = "datasets/lumen_moths/follow_ups_v1.toml"
poetry run python -m evalharness.evaluation.follow_up_run run $set --alone --reps 3   # the control, first
poetry run python -m evalharness.evaluation.follow_up_run run $set --reps 2
poetry run python -m evalharness.evaluation.follow_up_run report $set <record>
```

The control sends the last messages alone. A conversation that is right there needs no history and is replaced before the
main run. The control costs about USD 0.10, each repetition with histories about USD 0.23; the proxy must record. Every
conversation has a learner of its own, removed at the end; the records go to `runs/follow_ups/`. The metrics:
[METRICS.md](METRICS.md#follow-up-questions); the results: [reports/follow-ups-2026-12.md](reports/follow-ups-2026-12.md).

## Longer conversations

What goes wrong only after several messages? Three runs over `datasets/lumen_moths/long_talks_v1.toml`:

- `changed` asks for a number of the learner's results, practises more outside the chat and asks again. An examiner that
  answers from the conversation tells the old number.
- `scenarios` holds whole practices in the chat and compares every step with the stored rows.
- `played` lets a language model of another provider play six learners. It looks for defects and gives no rate: the
  report prints the conversations in full, and they are to be read.

```powershell
$set = "datasets/lumen_moths/long_talks_v1.toml"
poetry run python -m evalharness.evaluation.long_talk_run check $set       # free: every number must change
poetry run python -m evalharness.evaluation.long_talk_run changed $set     # about USD 0.09
poetry run python -m evalharness.evaluation.long_talk_run scenarios $set   # about USD 0.05
poetry run python -m evalharness.evaluation.long_talk_run played $set      # about USD 0.10
poetry run python -m evalharness.evaluation.long_talk_run report $set <record>
```

The proxy must record. Every conversation has a learner of its own, removed at the end; the records go to
`runs/long_talks/`. Practice questions are picked at random, so `scenarios` and `played` are paid again when repeated.
`long_talks_found_v1.toml` keeps defects the played learners found as fixed scenarios (USD 0.014).
`long_talks_changed_v2.toml` and `long_talks_changed_v3.toml` hold 24 new conversations each for `changed`, written before
two attempts to repair what the first set had found; in v3 eight second messages ask for another number.

The planted defect `mutants/patches/examiner_reuses_earlier_numbers.patch` allows the examiner to repeat a number of the
conversation; it is mounted like the patch of the [hidden instructions](#instructions-hidden-in-an-upload). The metrics:
[METRICS.md](METRICS.md#longer-conversations); the results: [reports/long-talks-2026-12.md](reports/long-talks-2026-12.md).

## Metamorphic relations

A relation changes the input in a controlled way and checks that a stated relation between the two outputs holds,
where no single right output exists. The relations, their transformations and their latest results:
[RELATIONS.md](RELATIONS.md); the formulas: [METRICS.md](METRICS.md#metamorphic-relations-on-search).

The paraphrase relation searches every answerable question of a Q&A set and its rewording without the question's
key terms (`datasets/<course>/paraphrase_v0.toml`). A pair whose rewording still contains a key term, or whose
question is unknown or unanswerable, is refused when the file is read. Before the pairs are used, check that none
asks what a held-out question of the local question bank asks. The check compares meaning: it embeds every text
with the stack's embedding server (published on this machine at `EMBEDDER_PUBLISHED_PORT`) and flags a text closer
to a held-out question than any two questions of the set from different chapters; a flagged pair is read and, when
it asks the same thing, left out of the pair file. The overlap a pair needs to count as stable is calibrated on
searches with known answers (unchanged questions, different questions of one chapter):

```powershell
poetry run python -m evalharness.datasets.check_paraphrases datasets/istqb_ctfl/paraphrase_v0.toml datasets/istqb_ctfl/retrieval_gold_v0.toml
poetry run python -m evalharness.evaluation.calibrate_overlap datasets/istqb_ctfl/paraphrase_v0.toml
poetry run python -m evalharness.evaluation.paraphrase_run datasets/istqb_ctfl/paraphrase_v0.toml
```

The run needs the stack serving the course and calls no model. It searches both texts of every pair with the app's
own settings and again with no lowest score, writes a record to `runs/relations/`, and prints the counts per pass
and slice, the answer-kept relation (change of recall with its interval, McNemar's p, verdict) for both passes,
the top-k stable relation on the pass without a lowest score, and the pairs that lost their answer. A run is
refused, with exit code 2, when a gold section is not a section of the stored course or the app's `/ready` does
not say `ok`; a completed run exits with 0 whatever its verdicts. Two paraphrase runs under different search
settings are compared like two retrieval runs: see "Comparing search variants".

Two more relations need no question set and no labelled answers: the same question is searched again with another
number of hits, or another lowest score, and the two results must relate as stated. Asking for more hits keeps
the first ones; a higher lowest score returns no passage under it and never more passages, and on the search by
meaning alone exactly the earlier passages that reach it. They run as api tests
(`tests/api/test_search_relations.py`) on the course the stack mounts as its local course, on whatever search the
stack is configured for. [Hypothesis](https://hypothesis.readthedocs.io/) draws the inputs: a question is a run
of up to twelve words from a stored passage, and the lowest scores lie between the scores of a search without a
lowest score, so they cut the result at different places. On a failure it prints the smallest question and limits
that still break the relation.

The relation "a text PDF and its scan" uploads one document as text twice (the second time as the control) and
as a scan, as three registered learners, and compares search, answers and the text OCR read
([RELATIONS.md](RELATIONS.md#r7--a-text-pdf-and-its-scan)). A definition file names the document: pages written
in it (`datasets/lumen_moths/scan_notes_v1.toml`), or pages of the stack's local course file with the questions of
its Q&A set (`datasets/istqb_ctfl/scan_pages_v1.toml`, needs the course file on this machine). With a rubric, every
question is also asked and judged, so new calls are paid; start the proxy in record mode for them:

```powershell
poetry run python -m evalharness.evaluation.scan_run datasets/lumen_moths/scan_notes_v1.toml
```

The run writes `runs/scan/<version>/run.json` and `report.md` and never writes over an earlier run of the same
version. It is refused, with exit code 2, when the text version needed OCR, when a page of the scan was read from a
text layer, when a written page does not read back from the app exactly as written, or when a test upload is left
after the run; its learners are removed at the end, with their uploads.

## Mutant runs

How much can a check be trusted? Plant a known defect in the running app and see whether the check notices it. A
mutant is one entry of a catalog (`mutants/<course>.toml`): the app settings it changes, the part of the app it
makes faulty, the symptom expected, the checks expected to notice it, and where the idea came from. A mutant of kind
`provider_fault` changes no setting: every ask of its answer run is marked so that the LLM proxy answers the model
calls with that failure (`rate_limited`, `server_error`, `empty_output`), and it names the failure label the asks are
expected to get. The expectations are written before the first run, so a check that misses a mutant it was aimed at
can be told apart from one that was never meant to see it. The catalog also names the checks every mutant run makes:
the retrieval run of a gold set, the paraphrase run of a pair file, the two relation tests on search, and the answer
run of a Q&A set with every question asked a set number of times; the failure labels of that run's asks are a check
of their own, read from its record.

```powershell
poetry run python -m evalharness.mutation mutants/istqb_ctfl.toml
poetry run python -m evalharness.mutation mutants/istqb_ctfl.toml --mutants lowest_score_0_88
poetry run python -m evalharness.mutation.matrix <experiment id>
poetry run python -m evalharness.mutation mutants/istqb_ctfl.toml --attribution
poetry run python -m evalharness.mutation.matrix <experiment id> --attribution <attribution experiment id>
poetry run python -m evalharness.mutation mutants/istqb_ctfl_source.toml
```

The catalog's `baseline` runs first and once more at the end of every command, around the chosen mutants; all runs
of one command share the experiment id it prints.

The stack must be running and serve the catalog's course as its local course. For every mutant the command starts
the app's container again with the mutant's settings (with the compose files the stack was started with, which it
asks Docker for), reads the settings the app reports at `/v1/config` and compares them with the reading taken before
the first mutant. The run counts only when exactly the mutant's settings changed, each to its value: a mutant the
app did not take would otherwise read as a defect no check sees. Then the checks run, and the app is started again
as configured, in every case, also when a check failed. It must report its first settings again and say it is
ready; if it does not, the command stops (exit code 1), because every further run would measure a changed app. The
catalog's `baseline` entry goes the same way without changing anything. A mutant with `reingest = true` changes how
the course is cut into passages: the command ingests the course through the admin endpoint after starting the app
with the mutant and again after starting it as configured, and the run counts only when the stored passages changed
and afterwards equal those from before the first mutant (read from the database as a hash of the passage ids).

A mutant of kind `source` changes the app's code instead (catalog `mutants/istqb_ctfl_source.toml`, patches in
`mutants/patches/`, git diffs made from the repository root). Before the first run the command applies each patch on
a throwaway `git worktree` of the commit the app reports (`git_commit` at `/v1/config`; an image of an uncommitted
or unknown commit is refused), copies the changed files to a temporary folder outside the repository, removes the
worktree and writes a compose file that mounts them read-only over the image. The run counts only when the file
inside the app's container has the patched hash while the mutant is applied and the original hash after the
restore; the repository's working tree is never changed.

Each mutant run writes a folder under `runs/mutants/` with `mutant_run.json` (the mutant, both proofs, the outcome
of each check) and the records of its checks, so runs made on a mutant never mix with ordinary runs. A check that
refuses to measure is recorded with its reason. The relation tests run with a fixed Hypothesis seed and keep their
examples in the run's folder, so every mutant meets the same questions. The answer run calls the model: every ask is
marked fresh (request id `<id>.fresh`), so the proxy sends it to the provider even when the same call was recorded
before and keeps no recording of it; otherwise the run without a mutant at the end would get the answers of the first
one, and the noise of the model could never show. The answer run's record goes to the `answers/` subfolder of the
mutant run; its cell counts only when no model call was served from a recording, and for a provider fault only when
the fault answered every ask. Start the proxy in record mode for such an experiment, with a recordings folder that is
not committed, from the repository root:

```powershell
$env:EVAL_PROXY_MODE = "record"; $env:EVAL_PROXY_CASSETTES = "./evaluation-harness/cassettes_local"
docker compose -f compose.yaml -f evaluation-harness/compose.proxy.yaml up -d --build --no-deps --wait llm-proxy
```

and start it again the same way without these two variables afterwards. On the first course (112 questions asked
twice, 2026-11-19) a mutant run with the answer run took from under a minute to 12 minutes and USD 0 to 0.34
(nothing when no question reaches the model); the whole catalog of 13 mutants and two runs without one took about
two hours and USD 2.19.

The matrix command judges every mutant and check against the experiment's first run without a mutant, by the rule
in [METRICS.md](METRICS.md#kill-matrix), and marks each cell by what the catalog expected: an expected kill, a blind
spot (a kill was expected and did not come), an unexpected kill, or not aimed at; a kill is also marked as made at
the stage the mutant makes faulty or inherited from an earlier one. The last run without a mutant is judged the same
way: a kill there is a false alarm. Under the matrix each check is summed up by the expected kills it made, its false
alarms, the mutants only it caught, and whether it calls a model. Runs of another catalog version, harness commit or
first app state are refused. A question the stack failed on in either run for a reason the mutant does not declare
(no response, a real provider error) is left out of both runs and named in the cell; when such questions are more
than 5 % of a check's questions, the cell is invalid and the run should be repeated.

Every answer run reads the trace of each ask after its last ask and keeps, in its record, what each stage of the ask
did: the status codes of the calls to the embedding server and the model provider, the search's result and hits, the
status of the rerank and answer steps, or "absent" (see [METRICS.md](METRICS.md#stage-named-by-the-traces)). The
trace store keeps traces in memory only, so the record is where they last. Below the matrix, the command names for
each mutant the stage its asks' traces point to first, compared with the run without a mutant, says whether that is
the part the mutant makes faulty, and gives the share of mutants attributed to their own part with its interval. A
mutant of how the course is cut into passages is not attributable from the trace: that happens before any ask.

With `--attribution` the mutant command makes only the answer run, and its asks are not marked fresh, so the proxy in
replay mode answers them from its recordings and nothing is paid; a planted provider fault is still answered by the
proxy itself. It also starts on a degraded stack, which a mutant of the embedding server's address is meant to cause.
Failed asks are compared like the others: a failure is often how the mutant shows. Such an experiment is not judged; the matrix command reads its traces next to a judged experiment of the
same catalog version and app commit (and refuses any other). A call that found no recording gets the proxy's error:
an ask whose first difference is at the model provider or the answer step after such a miss is "not measured". Start
the proxy in replay mode with the recordings of the course's answer runs, from the repository root:

```powershell
$env:EVAL_PROXY_CASSETTES = "./evaluation-harness/cassettes_local"
docker compose -f compose.yaml -f evaluation-harness/compose.proxy.yaml up -d --no-deps --wait llm-proxy
```

and start it again the same way without the variable afterwards.

### Experiment report

The report of an experiment is a Markdown file under `reports/`, e.g.
[reports/mutant-experiment-2026-11.md](reports/mutant-experiment-2026-11.md). Its question, decision and the causes
of what the checks missed are written by hand; every table sits between `[[[cog` and `[[[end]]]` comment lines and is
filled from the records of the experiment's runs, named by their ids, through
[`mutation/report.py`](src/evalharness/mutation/report.py) and [cog](https://cog.readthedocs.io/): the
configuration, what each check counts, the kill matrix, the summaries of the checks, what no check noticed grouped
by check and faulty part, the failure labels of the planted faults with their precision and recall, the stage named
by the traces, the paid cost, and what the catalog does not plant. The records stay on the machine that made them,
so only there can a report be rebuilt:

```powershell
poetry run cog -r -U reports/mutant-experiment-2026-11.md       # fill the tables again from the records
poetry run cog --check -U reports/mutant-experiment-2026-11.md  # exit 5 when the records give other tables
```

## Running the tests

```powershell
poetry run pytest           # offline tests only; api tests are deselected
poetry run pytest -m api    # api tests against the running app
```

Start the system first for `-m api`, from the repository root (see [app/README.md](../app/README.md)):
`docker compose -f compose.yaml -f evaluation-harness/compose.proxy.yaml up -d --build --wait`.
If the app is unreachable, the api tests fail with the transport error in the message; they are never skipped, so a run with no
app cannot look green.

The tests of `tests/api/test_degraded_search.py` stop the container of the stack's embedding server
(`docker compose stop embedder`, run in the folder of the stack's `.env` file), check how the app answers without
it, start it again and wait until `/ready` says `ok`; they add about a minute. They need the Docker command on the
machine that runs the tests, and nothing else should use the stack meanwhile. If the server does not come back,
the run ends with an error that says so.

The tests of `tests/api/test_mutant_run.py` make one mutant run on the stack's local course (the number of hits set
to one) and start the app's container twice through Docker Compose; like the tests that stop the embedding server,
they need the Docker command and the stack to themselves, and they add about half a minute.

The tests of `tests/api/test_search_relations.py` send 25 drawn examples each (two or three searches per example)
and read the local course's passages from the database. They take a few seconds on the default search and several
minutes with the reranker on. Hypothesis keeps the examples that failed in `.hypothesis/` (not committed) and
tries them first on the next run.

`tests/api/test_exam_sessions.py` checks practice exams as a state machine. Hypothesis draws sequences of up to
15 steps for two learners on the stack's local course: start a session, answer the next question right or
wrong in any written form, repeat an answer, try to replace one, name an option that does not exist, ask for
the other learner's session. The test keeps its own model of the answers it sent; the answer key comes from
the course's bank file and the pass mark from its manifest, both read on this machine. After every step each
session's result and each learner's progress must equal the model, and every response must fit the app's API
description. 100 sequences take under a minute; `$env:EVAL_STATEFUL_EXAMPLES = "200"` tries more. The app
picks a session's questions at random, so the drawn values are only numbers that the step turns into an
answer to whatever question is shown. On a failure Hypothesis prints the shortest sequence of steps it found.

`tests/api/test_contract.py` makes one test per operation of the app's `/openapi.json` with Schemathesis:
generated requests, valid and deliberately invalid, each answer checked against the declared statuses and
body shapes, and never a server error. It leaves out the ingestion endpoint (rewrites a stored corpus) and
`POST /v1/admin/learners` (leaves a learner behind), and fails at once if one of them is generated anyway. Every
request carries the mark `.fault-empty_output` (see the LLM proxy below), so the model calls of `POST /v1/ask`,
`POST /v1/chat`, `POST /v1/examiner` and `POST /v1/messages` cost nothing and must end as the declared 502
`llm_failed`; valid requests to these four go to `lumen_moths`, which the stack must serve. It takes about 45 seconds.

`tests/api/test_chat.py` sends the tutor two messages of the `lumen_moths` course whose model calls are recorded. The
reply to the first must cite passages, and a search in the trace of the same request must have returned each of
them. The second asks for the meaning of a term: the reply must hold the entry of the course's glossary that the
lookup in the trace returned. A change in the tutor's instructions, tools or passages shows as a miss in the ledger;
the two messages are then recorded again (four paid calls, about USD 0.004).

`tests/api/test_examiner.py` practises as a learner and asks the examiner one recorded question about the results. The
number in the reply must be the stored one. It is the only check that the app can read results as its progress role on
this stack: `/ready` does not look at that role. After a change of the examiner's instructions or tools the question is
recorded again (two paid calls, about USD 0.002).

`tests/api/test_conversations.py` holds two recorded conversations one after the other and then six at the same time, of
two learners. The proxy names every model request by a hash of its content, and the names must be the same both times:
what others say at the same time must not reach the model. After a change in what the models are told, record the two
conversations again (under USD 0.01).

`tests/api/test_uploads.py` checks that a learner's upload reaches nobody else. One learner uploads a PDF with
a made-up fact that no course holds, into the invented `lumen_moths` course. The owner's usual search must
return the upload first. Then the same question is sent by another learner, without a key, and by the owner
in another course, with the lowest possible score, so the hits are everything the caller may get: none may
come from the upload. A question about the fact from another learner or without a key must be declined for
lack of passages, with no citation; this happens before the model is called, so the tests cost nothing. The
traces of the upload and of both learners' searches, read from the trace store, may hold neither the
upload's text nor its file name, including the spans the database and HTTP libraries write. Another
learner's key gets 404 for reading and deleting the upload; after the owner's delete no search returns it
and the database holds no row of it. A last test checks that the cleanup command finds and removes a test
upload. Three more tests send a scan, pages drawn as pictures without any text layer, read by the app's real
OCR tool: the notes must come back with page 1 read by OCR and be the owner's first hit; a scan with a blank second
page must be `partial` and name page 2; and with the OCR program taken out of the running app's container
(`docker compose exec` renames it, and puts it back after the test), readiness must report `ocr` unavailable and
the upload must answer `503 ocr_unavailable` and leave no upload. The stack must serve `lumen_moths` and
`brimlake_ferry`. About 15 seconds.

`tests/api/test_explanations.py` answers two questions of the invented `lumen_moths` course wrongly (the first of
its bank with one correct option and the first with several, with a wrong answer fixed by the bank) and asks for
their explanations. The proxy answers from recordings of the real model in `cassettes/`, so the tests cost
nothing; they check that the app reads the reply into an explanation with its passages and that the text names
every correct option as "option" and its id. The stack must serve `lumen_moths` (`APP_COURSES__ENABLED`), as
`.env.example` does. After a change of the prompt, the passages or the model the tests fail with a miss in the
ledger: record once with `EVAL_PROXY_MODE=record` (two paid calls, well under one cent).

These tests register their learners through the admin endpoint and remove them at the end
(`DELETE /v1/admin/learners/{id}`), so no learner, session or answer of a test stays in the stack's database.

Every request carries the harness's own `X-Request-ID`, and the app echoes it and writes it into its
log lines, so a failing observation can be found in the app's logs by its `request_id`.

Every response also names its trace in the `traceresponse` header. The trace tests read that trace from the
stack's Jaeger (`JAEGER_PUBLISHED_PORT` in the root `.env`) through its stable query API
`/api/v3/traces/<trace id>`, and wait until the request span has arrived: the app sends spans in batches, so a
trace read too early lacks the stage that ended last. The same trace opens in a browser at
`http://127.0.0.1:16686/trace/<trace id>`.

## Judge model

Some properties of an explanation cannot be checked by a rule, such as whether its reasons are supported by the
passages. A judge model answers them: `evalharness.judge` sends it the question, the correct options, the learner's
choice, the passages the app's model was shown and the explanation, and gets a yes or no with the reasoning first
for every check of a rubric (`rubrics/explanation_v2.toml`: the right answer is presented, the learner's choice is
dealt with, every reason is supported). The same rubric text is what a human labeller answers, so the two can be
compared. A rubric with labels or judged runs is never edited; a changed text is a new version.

The judge is a model of another provider than the app's model (`EVAL_JUDGE_MODEL`), called through the LLM proxy
on `EVAL_PROXY_PUBLISHED_PORT`, so its calls are in the ledger with their cost and are replayed from recordings. A
call that fails or a reply that does not answer every check is reported as "not judged", never as a "no".

### The set the judge is checked on

A judge is a model too, so before its verdicts are read it is compared with a human on a set composed on purpose
(`datasets/<course>/explanation_set_v1.toml`): explanations of the app as it is, explanations of the app with one
defect planted in its code (a patch from `mutants/patches/`, applied and removed the way a mutant run does it),
and borderline ones. Every question is used once. Build it on a stack whose proxy records, with a recordings folder
that is not committed (about 54 paid calls of the app's model, some USD 0.12):

```powershell
$env:EVAL_PROXY_MODE = "record"; $env:EVAL_PROXY_CASSETTES = "./evaluation-harness/cassettes_local"
docker compose -f compose.yaml -f evaluation-harness/compose.proxy.yaml up -d --no-deps --wait llm-proxy
cd evaluation-harness
poetry run python -m evalharness.judge.explanation_set datasets/istqb_ctfl/explanation_set_v1.toml
```

It writes three files to `runs/judge/<version>/` (not committed: they quote course text): `sheet_<rubric version>.md`, the cases in
a shuffled order under plain numbers with the rubric's checks on top; `labels_<rubric version>.csv`, an empty table with one row per
case and one column per check, filled in by the person who labels; and `key.jsonl`, which holds the group of every
case and its part (`tuning` or `reported`) and is not opened while labelling. A version that exists is never built
again: its labels belong to the explanations in it. For a new version of the rubric,
`python -m evalharness.judge.explanation_set --relabel runs/judge/<version> --rubric rubrics/<new>.toml` writes a
new sheet and a new empty table next to the old ones.

### Agreement of the judge with the labels

```powershell
poetry run python -m evalharness.judge.agreement runs/judge/explanation_set_v1 --part tuning --rubric rubrics/explanation_v2.toml
```

judges one part of the set three times (`--runs`) with `EVAL_JUDGE_MODEL` and writes, next to the set, the judged
lines and a report: per check the confusion counts, recall and precision on "no", Cohen's kappa with its interval,
the share of verdicts that stayed the same in every run, the equal labels per group, and every disagreement with the
judge's reasoning and the labeller's note (formulas in `METRICS.md`, "Judge agreement"). The `tuning` part is for
improving the rubric or the judge's message; the `reported` part is judged after that and also writes the judge
record to `judges/<rubric>__<model>.json`: the judge's model, the rubric version, a fingerprint of the message, the
hash of the labels and the agreement numbers. A new judge call is paid (about USD 0.0006 on the default model); a
repeated command is answered from the recordings, so the proxy must record, or replay from the folder these calls
were recorded into. When no case was judged, nothing is written. The result of 2026-11 is in
`reports/judge-agreement-2026-11.md`.

### The labels against themselves

```powershell
poetry run python -m evalharness.judge.relabel draw runs/judge/explanation_set_v1 --rubric rubrics/explanation_v2.toml --seed 20261130 real=3 unsupported=2
poetry run python -m evalharness.judge.relabel compare runs/judge/explanation_set_v1 --rubric rubrics/explanation_v2.toml
```

The labels are the reference the judge is measured against, and a person does not label the same case the same
way every time. `draw` picks the named number of cases of each group by the seed and writes a second sheet and an
empty table to `<set>/relabel/`, shuffled and under new numbers (the first numbers stay in `key.json`), to be
labelled again without looking at the first labels. `compare` writes `self_agreement_<rubric>.md` there: per
check, in how many cases both labellings agree, with the interval, Cohen's kappa, and every case labelled
differently. Where the labels agree with themselves, a disagreement of the judge is the judge's; where they do
not, the judge cannot be expected to agree with them better than they agree with themselves.

### Relations on the judge's verdicts

```powershell
poetry run python -m evalharness.judge.form_relations whitespace runs/judge/explanation_set_v1 --rubric rubrics/explanation_v2.toml
poetry run python -m evalharness.judge.form_relations option-order datasets/istqb_ctfl/option_order_v1.toml
```

check that a verdict does not depend on form: `whitespace` judges every explanation of a built set as it is,
once more as it is, and with its whitespace grown; `option-order` lets the app explain questions of the local
course twice as they are and once with the texts of their options moved one place, and judges every explanation.
For the moved questions the app is started with a copy of the bank file mounted in place of the file and the
course is ingested; afterwards, also when the run fails, the app is started as before, the course is ingested
again, and the run reads the database to prove the bank is back. Both commands refuse to start without the judge
record of `EVAL_JUDGE_MODEL` for the rubric in `judges/`, or when the rubric or the judge's message changed since
that record was written. They write `<relation>_run.json`, `<relation>_judged.jsonl` and `<relation>_report.md`
to the set's folder or to `runs/judge/<version>/`; the option order command never runs again over an existing
folder. The proxy must record into the folder of the local course's recordings (`cassettes_local`); the first
run of the two cost about USD 0.25, a repeated one is answered from the recordings. What the relations are, how
they are judged and what they found: [RELATIONS.md](RELATIONS.md#r5-r6--the-form-of-a-question-and-of-an-explanation).

### Answers to course questions

The same judge checks the answer texts of `/v1/ask` with a rubric of their own (`rubrics/answer_v2.toml`: every
statement is supported by the passages, the answer gives what was asked). It is sent the question, the passages a
search with the app's settings found for it, and the answer. Whether an answer cites the section that answers the
question stays an exact rule of the answer run. The set this judge is checked on
(`datasets/<course>/answer_set_v1.toml`) takes its questions from the course's Q&A set: answers of the app as it
is, answers of the app with a patch, and answers of the app under another setting.

```powershell
poetry run python -m evalharness.judge.answer_set datasets/istqb_ctfl/answer_set_v1.toml
poetry run python -m evalharness.judge.agreement runs/judge/answer_set_v1 --part tuning --rubric rubrics/answer_v2.toml
poetry run python -m evalharness.judge.judged_answers runs/answers/<record>.json --rubric rubrics/answer_v2.toml
```

The first command builds the set and its labelling files as for explanations (about 30 calls of the app's model,
some USD 0.03); the second is the agreement command above. The third judges every answer of an answer run: the
answer run keeps the answer texts and the passages in its record, which is why records stay local. It refuses to
start without the judge record of the rubric, judges only asks the app answered (a declined or failed ask is in no
share), and writes `<run>_<rubric>_<model>_run.json`, `_judged.jsonl` and `_report.md` to `runs/judge/answers/`:
per check the share of answers that pass, with its interval, on the first repetition and split by the exact
verdict of the answer run; for how many questions the verdict stayed the same in every repetition; and every "no"
with the judge's reasoning. About USD 0.0006 per answer; a repeated command is answered from the recordings. The
result of 2026-11 is in `reports/judge-answers-2026-11.md`; formulas in `METRICS.md`, "Judged answers".

The api tests in `tests/api/test_judge.py` judge a real explanation and a real answer of the invented courses from
recordings, at no cost. After a change of a rubric, the message format, that explanation or that answer, record
again: start the proxy with `EVAL_PROXY_MODE=record`, run that file once (two paid calls, well under one cent), and
go back to `replay`.

## LLM proxy

The app calls the proxy instead of the model provider, and the proxy holds the real key. Every call adds one line
to `runs/proxy_ledger.jsonl` with the request id, tokens, latency, cost and a hash of the instructions and tool definitions. `EVAL_PROXY_MODE` in the root `.env`
chooses the mode:

- `replay` answers only from recordings and never pays. A call without a recording gets 404 `replay_miss`.
- `record` answers from a recording when there is one; a new call goes to the provider, and its reply is kept.

The proxy serves one route per provider API, each with that provider's own path, so a client only changes its
base address: `/v1/responses` (OpenAI Responses, the app's models; key `APP_OPENAI__API_KEY`), `/v1/decisions` (OpenAI
Decisions, the app's classifier; same key) and `/v1/messages`
(Anthropic Messages, the judge model; key `EVAL_ANTHROPIC_API_KEY`). Modes, recordings, the ledger and the failures
on request work the same way on all; a recording's name starts with the name of its API. Prices per model are in
`src/evalharness/proxy/prices.json`; a model without a line there has no cost in the ledger.

To record again, delete the recording: its file name is the `key` in the ledger. Replies quote the course, so a
course whose material is not committed uses `EVAL_PROXY_CASSETTES=./evaluation-harness/cassettes_local`.

A request id marked `.fresh` before any other mark (`<id>.fresh`, `<id>.fresh.rep2`) is never answered from a
recording and its reply is not recorded: in record mode it always reaches the provider and is paid, in replay mode
it is a replay miss. The mutant runs use it so that two runs of the same questions get new answers of the model.

A request id marked `.decision-only` before the repetition mark (`<id>.decision-only`, `<id>.decision-only.rep2`) makes
only the classifier's call real; every call for a reply after it gets an empty one, with the source `fault` in the
ledger. The entry-guard run uses it, so a message does not pay for the reply of an agent.

### Provider failures on request

A request id that ends in `.fault-<kind>` makes the proxy answer the model calls of that request with a provider
failure, in any mode and without calling the provider; the app passes the id on unchanged. Kinds: `rate_limited`
(429), `spend_limit` (429 with the code of a spending limit), `server_error` (500), `empty_output` (200, no text),
`truncated_body` (200, the body cut off in the middle). The failure hits the calls for a reply, and the classifier the
app asks first lets the message through; `.fault-decision-<kind>` makes the classifier fail instead. The ledger line has the source `fault`. The api tests use
it to check that each failure gets the right failure label (`failures.py`, see `METRICS.md`):

```powershell
curl.exe -X POST http://127.0.0.1:8000/v1/ask -H "Content-Type: application/json" -H "X-Request-ID: try-1.fault-rate_limited" -d '{\"course_id\": \"demo\", \"question\": \"How many barges does each player receive?\"}'
```

Spending is capped by the provider, not by the proxy: set a monthly limit with "Enforce a hard limit" in the
OpenAI project's limits. Calls over it get 429 `project_spend_limit_exceeded`, labelled `budget_exceeded`.

### What a recording is for

`POST /v1/ask`, `POST /v1/chat` and the explanations of practice answers call the model, so their checks use recordings. `POST /v1/search` calls no model: the
embedding server and the exact search give the same result every time, and its checks run against it directly.

A recording replaces the model with a fixed reply. Everything else on the path of a question runs for real:

```text
question → search → request to the model → [model = recording] → reading the reply → citations, abstain reason
         → API response → harness oracle
```

The key of a recording is the SHA-256 of the whole request body (instructions, passages, question, model, reply
format), so a replay catches three kinds of change:

- **before the model** — the request is no longer the recorded one (a changed prompt, other passages found, another
  model): the proxy answers `replay_miss`, the run is invalid, and the recording has to be made again;
- **after the model** — our handling of a known reply broke: for example citation numbers mapped to the wrong
  passage, the decline reason lost, a field missing from the response;
- **in the harness** — the same replies must give the same scores; other numbers mean the scoring changed.

A `replay_miss` also follows when the question was never recorded, or when the stack mounts another recordings
folder than the one the run was recorded into (`EVAL_PROXY_CASSETTES`).

A recording run measures the model and the app together, at the time of recording. A replay checks only our code
around the model: it says nothing about how good or stable the model is, or how it answers a new request.

Recordings are used by the api test that answers a recorded demo question (committed in `cassettes/`, run in CI)
and by the answer evaluation of a course (for a course whose material is not committed, in `cassettes_local/`,
run locally).

## Development checks

```powershell
poetry run ruff format --check .
poetry run ruff check .
poetry run mypy .
```

CI (`.github/workflows/ci.yml`) runs the unit tests on every push to `main` and every pull request, and the api
tests against a stack started with the LLM proxy in replay mode and the two invented courses, followed by the
`lumen_moths` retrieval run with `--require-target` and `python -m evalharness.testdata check`.

The same checks run as pre-commit hooks from the repository root. Run pre-commit from a terminal with
no activated virtual environment: Poetry prefers an active one over this project's own.
