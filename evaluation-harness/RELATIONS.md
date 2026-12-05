# Metamorphic relations

A metamorphic relation checks a system where there is no single right output: the input is changed in a
controlled way (the **transformation**), and a stated relation between the two outputs must hold (the **relation
type**: invariance, ranking stability, monotonicity, …). Each relation below names its transformation, what must
stay true, what variation is accepted, how it is judged, and its latest results. Formulas:
[METRICS.md](METRICS.md#metamorphic-relations-on-search) and, for R5 and R6,
[METRICS.md](METRICS.md#relations-on-a-judged-verdict).

| # | Transformation | Relation type | System part | Since |
|---|---|---|---|---|
| R1 | Reword a question without its course term | Invariance: the gold section stays in the top k | `/v1/search` | 2026-11-07 |
| R2 | Same as R1 | Ranking stability: the top k stays mostly the same | `/v1/search` | 2026-11-07 |
| R3 | Ask for more hits | Subset consistency: the smaller result is the beginning of the larger one | `/v1/search` | 2026-11-15 |
| R4 | Raise the lowest score | Monotonicity: no passage under the score and never more passages; by meaning alone, exactly the earlier passages that reach it | `/v1/search` | 2026-11-15 |
| R5 | Move the texts of a question's options one place under the same ids | Invariance: the explanation gets the same verdicts and names the options that now hold the correct texts | explanation of a wrong answer, read by the judge model | 2026-11-29 |
| R6 | Grow the whitespace of an explanation | Invariance: the judge gives the same verdicts | the judge model | 2026-11-29 |
| R7 | Upload a document as a scan instead of a text PDF | Invariance: the answer page is found, the first passages and the judged answer verdicts are kept | learner uploads: OCR, search, answers | 2026-12-05 |

## R1, R2 — reworded question on search

**Transformation.** Answerable questions of the first course's Q&A set
([`datasets/istqb_ctfl/qa_v1.toml`](datasets/istqb_ctfl/qa_v1.toml)) are reworded the way a learner asks who does not
know the course's term yet: same meaning, same gold section, none of the question's key terms. "How does boundary
value analysis work?" becomes "How do I pick test inputs at the edges of the allowed ranges?". The rewordings are
in [`datasets/istqb_ctfl/paraphrase_v0.toml`](datasets/istqb_ctfl/paraphrase_v0.toml); a rewording that still
contains a key term is refused before the run. Of the 82 answerable questions, 6 are left out because they ask what
a held-out question asks (see "Before it is used"), so 76 pairs remain. In 59 the question contained a key term,
which the rewording removed; 17 were already in plain words, and the rewording only changed them. The results are
given for both groups.

**What must stay true, and what may vary.**

- **R1, answer kept (invariance).** When a question finds its gold section among the first k passages, its
  rewording finds it too. The rank and the scores may change. Judged on the primary pass (the app's own number of
  hits and lowest score, as a learner gets them) by the change of recall from the questions to the rewordings,
  question by question, with its 95 % interval: **holds** when the interval stays within the smallest meaningful
  change (0.05) or lies above zero, **violated** when the whole interval lies below zero, **not confirmed**
  otherwise.
- **R2, top k stable (ranking stability).** The two searches return mostly the same passages: a pair is stable
  when they share at least 2 of their 5 passages, in any order (calibrated, see below; 3 of 5 before the
  calibration). Judged on the diagnostic pass (no lowest score; the lowest score cuts the two lists to different
  lengths and would mix its own effect in) by the share of stable pairs: **holds** when the lower end of its Wilson
  interval reaches 0.7, **not confirmed** when only the share does, **violated** otherwise.

The rules (0.05, 3 of 5, 0.7) were written into the pair file before the first run. The overlap was then
calibrated on searches with known answers, not on the pairs' results, and set to 2 of 5; 0.05 and 0.7 stay as
judged.

**Calibration of the overlap.** Two groups of searches, both without a lowest score (76 pairs):

| Group | What it is | Shared passages of 5 → pairs |
|---|---|---|
| Same question, no change of meaning | each question against itself in lower case without punctuation | 2 → 2, 3 → 18, 4 → 39, 5 → 17 |
| Different questions, nearby topic | each question against the next question of its chapter from another section | 0 → 73, 1 → 2 |

No pair of different questions shared 2 passages, and every unchanged question did, so a pair that shares 2 or more
shares more than topic alone gives. The rule is the smallest overlap no pair of different questions reached (the
same, 2 of 5, on the first 82 pairs). The first group also shows the noise of the search itself: a change of letter
case and punctuation alone moves at least one of the 5 passages for 59 of 76 questions, and never lost the gold
section. Rerun:

```powershell
poetry run python -m evalharness.evaluation.calibrate_overlap datasets/istqb_ctfl/paraphrase_v0.toml
```

**What it catches.** A search that follows the course's words instead of the meaning: the gold-set questions
mostly use the course terms, so recall on them cannot see it. A lowest score set too high: a reworded question
matches its passage less closely and falls under it. The diagnostic pass tells the two apart.

**Before it is used.** No question or rewording may ask what a held-out question of the local question bank asks:
the held-out questions are kept for a final measurement, and these pairs will be used to choose search settings.
The pairs were written by someone who had seen the bank, so the check compares meaning, not words. Every text and
every held-out question is embedded by the stack's model, and a text is flagged when it is closer to a held-out
question than any two questions of the set from different chapters are to each other (a line measured on every
run). A flagged pair is read by a person: when it asks the same thing it is left out of the pair file, otherwise
it is listed under `cleared` with the reason.

On 2026-11-07, 164 texts of the first 82 pairs against 40 held-out questions, line 0.929: 7 flagged, all questions,
none of the rewordings. Read and left out: QA-39 (0.985, D-9), QA-21 (0.968, D-1), QA-13 (0.961, D-27), QA-20
(0.956, D-40), QA-75 (0.954, D-33), QA-76 (0.938, D-35). Cleared: QA-38 (0.943, D-9; it asks how the lifecycle
model changes testing, D-9 which practices fit every lifecycle). A check by four-word sequences, used first, had
found none of them (its highest share was QA-50 against D-15, 0.33). The line flags only what is closer than any two
different questions, so a retold question that is a little less close passes: QA-50 against D-15, which asks the
opposite of the same thing, scored 0.916.

```powershell
poetry run python -m evalharness.datasets.check_paraphrases datasets/istqb_ctfl/paraphrase_v0.toml datasets/istqb_ctfl/retrieval_gold_v0.toml
poetry run python -m evalharness.evaluation.paraphrase_run datasets/istqb_ctfl/paraphrase_v0.toml
```

### Results, 2026-11-07

First course, 76 pairs, k = 5, lowest score 0.83, embedding model `multilingual-e5-small`, stable = at least 2 of 5
shared (run `bd8fac87`). The search does not sample: a second run of the first pairs gave the same result for every
pair.

| | Recall of questions | Recall of rewordings | Kept | Lost | Gained | Stable |
|---|---|---|---|---|---|---|
| Primary pass, all 76 | 0.974 | 0.868 | 64 | 10 | 2 | 30 |
| — key term removed (59) | 0.983 | 0.864 | 50 | 8 | 1 | 21 |
| — no key term in question (17) | 0.941 | 0.882 | 14 | 2 | 1 | 9 |
| Diagnostic pass, all 76 | 0.974 | 0.882 | 65 | 9 | 2 | 30 |

- **R1 — violated.** Recall change −0.105, 95 % interval −0.197 to −0.026; 10 lost, 2 gained, McNemar p = 0.039.
  Without a lowest score: −0.092 (−0.184 to −0.013), 9 lost, p = 0.065; the verdict reads the interval, which lies
  below zero. So 9 of the 10 losses come from the embedding search itself and 1 from the lowest score: for QA-50 the
  rewording's best passage scored 0.8299 and the gold passage (second) 0.828, just under 0.83, so the learner would
  get no passage at all.
- **R2 — violated.** 30 of 76 pairs stable, 0.395 (0.292 to 0.507) against 0.7. The answer step reads these
  passages, so for most reworded questions it reads mostly different evidence: 46 of 76 rewordings share at most
  one passage with their question, as little as two different questions of one chapter.
- **Reading.** Search works on the course's words more than on the meaning; a learner who asks without the term
  loses the answer about one time in seven (10 of the 74 questions that found it) and gets other passages most of
  the time. Lost pairs: QA-01, 04, 18, 28, 48, 50, 64, 66, 77, 78. A lost pair means the gold section is not among the 5, not that no useful passage is: the
  gold label is one section per question, so a passage of a neighbouring section that also answers counts as a miss.
- **First runs, 82 pairs, before six were left out** (runs `81a46d7b`, `07568a28`, `55eb9301`): R1 −0.110 (−0.195
  to −0.037), 11 lost (also QA-13), 2 gained; R2 with 3 of 5 shared 22 of 82 = 0.268 (0.184 to 0.373), with 2 of 5
  32 of 82 = 0.390 (0.292 to 0.498). Both violated, as now.

### Results by search variant, 2026-11-14

The same 76 pairs under three search settings of one app commit, k = 5, lowest score 0.83: search by meaning
(`vector`, run `7f0b156c`, the same numbers as on 2026-11-07), by meaning and by words (`hybrid`, run `7da89ac5`),
and by meaning with a cross-encoder reranker (run `9642f7d2`). What was compared, and what would change the app's
default, was written down before the first of these runs: the recall of the rewordings, as one of four planned
comparisons, so each verdict reads a 98.75 % interval.

| Search | Recall of questions | Recall of rewordings | Kept | Lost | Gained | R1, change of recall (95 % interval) | R2, stable pairs (95 % interval) |
|---|---|---|---|---|---|---|---|
| `vector` | 0.974 | 0.868 | 64 | 10 | 2 | −0.105 (−0.197 to −0.026), violated | 30 of 76, 0.395 (0.292 to 0.507), violated |
| `hybrid` | 1.000 | 0.868 | 66 | 10 | 0 | −0.132 (−0.224 to −0.066), violated | 33 of 76, 0.434 (0.329 to 0.546), violated |
| `vector` with reranker | 1.000 | 0.855 | 65 | 11 | 0 | −0.145 (−0.237 to −0.079), violated | 40 of 76, 0.526 (0.416 to 0.635), violated |

- **`hybrid` against `vector`, rewordings:** change 0.000 (98.75 % interval −0.079 to +0.079), 3 gained (QA-28, 64,
  66), 3 lost (QA-15, 45, 80): underpowered.
- **Reranker against none, rewordings:** change −0.013 (−0.092 to +0.053), 2 gained (QA-66, 77), 3 lost (QA-30,
  45, 80): underpowered.
- **Reading.** Neither variant repairs the relation: each finds a few of the lost rewordings and loses as many
  others, so about one reworded question in seven still misses its section. Both find every question asked in
  the course's own words (76 of 76 against 74), which makes R1 look worse for them: the gap between the two
  wordings widens while the rewordings stay where they were. More pairs keep their passages with the reranker
  (40 against 30), but that number was not one of the planned comparisons; it is a lead for a later planned
  check, not a result. The default stays `vector` without the reranker.

**Planted defects (mutants)**, on the first 82 pairs with the first rule (3 of 5). Each one run once on the stack,
then the stack was restored.

| Mutant | How it was planted | R1 primary | R1 diagnostic | R2 | Seen? |
|---|---|---|---|---|---|
| Lowest score 0.86 instead of 0.83 | `APP_SEARCH__MIN_SCORE=0.86` for the app | −0.366 (−0.476 to −0.256), 31 lost | −0.098, unchanged | 0.268, unchanged | Yes: the loss triples, while recall of the questions only falls from 0.976 to 0.927; the diagnostic pass shows it is the threshold |
| Query sent without its `query: ` prefix | app image built from a copy with the prefix removed | −0.146 (−0.238 to −0.085), 12 lost | −0.146 | 0.220 (0.144 to 0.321) | No: within the intervals of the real app, whose relation already fails |

**Limits.** One transformation; the rewordings were written by one author for the set, not collected from
learners; 76 pairs give intervals of about ±8 to ±10 points; the first course only (its material stays local), so
this is not a CI check.

## R3, R4 — the limits of one search

**Transformation.** The question stays the same; only a limit of the request changes. For R3 the number of hits
asked for grows, with the same lowest score. For R4 the lowest score a passage must reach rises, with the same
number of hits. The questions are not a written set: [Hypothesis](https://hypothesis.readthedocs.io/) draws them,
each a run of one to twelve words from a stored passage of the course the stack mounts as its local course. Such a
question is close to some passages by meaning and shares words with them, on any course, and needs no gold
answer. For R4 the question is first searched without a lowest score; the two lowest scores are then drawn from
the middles between neighbouring scores of that result (and −1, and a value above the best score), so they cut
the result at different places and never sit exactly on a score.

**What must stay true, and what may vary.**

- **R3, more hits asked (subset consistency).** The hits of the smaller request are the first hits of the larger
  one: the same passages in the same order. It follows that a request never gets more hits than it asked for and
  that asking for more never loses a passage, so recall cannot fall. This holds on every search path: by meaning,
  by meaning and words, and with the reranker.
- **R4, higher lowest score (monotonicity).** On every search path each hit reaches the higher score, and there
  are never more hits than under the lower one. When the search ranks **by meaning alone**, the hits are exactly
  the hits under the lower score that reach the higher one, in the same order: the lowest score is a filter.
  With words (`hybrid`) or with the reranker only the first two conditions are judged, because there the third
  one is false by the way the search is built (below). Which form applies is read from each response (its
  strategy and whether a reranker ordered the hits).

A search that failed, or that the app answered on a weaker path because a model server was down, stops the test:
the relations are stated for the configured search.

**Why a higher lowest score is not a filter with words or a reranker.** In a hybrid search both rankings are
made only from the passages that reach the lowest score, and their places are then fused. When a passage falls
under a higher score, every passage behind it moves up one place in that ranking, the fused order changes, and
a passage that was outside the first k can enter them. With the reranker the lowest score chooses which passages
are reordered, with the same effect. Example on the demo course under `hybrid`, k = 5, question "Barges that are
not used are returned to":

| Lowest score | Hits (first 8 characters of the passage id, similarity) |
|---|---|
| −1 | `7f172213` 0.7965, `e6c1ec7e` 0.7747, `ad25c150` 0.7953, `26e95cc5` 0.7982, `f8633987` 0.7953 |
| 0.785 | `7f172213` 0.7965, `26e95cc5` 0.7982, **`bc3cc163` 0.8166**, `ad25c150` 0.7953, `f8633987` 0.7953 |

`e6c1ec7e` is under 0.785 and leaves; `bc3cc163`, closer to the question by meaning than any of the five, was
outside the first five before and enters. This is not rare: with the
first eight words of each of 120 passages of the first course as questions, k = 5 and every pair of neighbouring
lowest scores, the higher score returned a passage the lower one did not in 218 of 480 pairs, for 113 of the 120
questions (demo course: 8 of 48 pairs). So under `hybrid` the lowest score also changes the ranking, which is why
the comparison of 2026-11-14 found `hybrid` without a lowest score worse than with it.

**What it catches.** For R3: an order that depends on the number of hits asked. A hybrid search whose rankings
keep as many passages as hits are asked, or a reranker that gets only the hits asked, gives another list for
every number; each list looks normal alone. Also a request answered with more hits than it asked for. For R4: a
search path that does not apply the lowest score. Each path applies it in its own place, and a path that skips it
returns well-formed results with passages too many. Neither needs labelled answers, so both run in CI on the
invented course and can serve as oracles when defects are planted.

```powershell
poetry run pytest -m api tests/api/test_search_relations.py --hypothesis-show-statistics
```

### Results, 2026-11-15

First course (782 passages), 25 drawn examples per relation and search setting, one app commit. Each setting was
started by configuration, as for the comparison of 2026-11-14.

| Search | R3 | R4 | Form of R4 judged | Time of both tests |
|---|---|---|---|---|
| `vector` (the default) | holds | holds | by meaning alone: exactly the earlier hits | 5 s |
| `hybrid` | holds | holds | scores and number of hits | 5 s |
| `vector` with reranker | holds | holds | scores and number of hits | 190 s |

"Holds" means no drawn example broke the relation; it is not a proof for every question.

**Planted defects (mutants).** Each one a single changed line of the app, in a source file mounted over the file
inside the app's container (the image and the working tree stay as they are), with the search setting the defect
lives in. The stack was restored after each.

| Mutant | Search setting | Seen by |
|---|---|---|
| The lowest score is not applied to the nearest passages | `vector` | R4: a hit under the lowest score |
| The statement reads one passage more than asked | `vector` | R3: more hits than asked |
| Each ranking of the hybrid search keeps as many passages as hits are asked | `hybrid` | R3: another order |
| The hybrid statement ranks every passage of the course, without the lowest score | `hybrid` | R4: a hit under the lowest score |
| The reranker gets only as many passages as hits are asked | `vector` with reranker | R3: another order |

All five were seen, each by the relation named and not by the other one. Hypothesis then reduced the failing
input to the smallest one it could find: for the first, second and fifth mutant the question "1.1." (the start
of a section heading) with one hit asked.

**Limits.** 25 examples per run are a sample: a defect that shows for few questions can pass a run (Hypothesis
keeps the failing examples it found and tries them first next time). The questions are fragments of the course
text, not questions of learners. The strong form of R4 is judged only for the search by meaning. Two passages
with exactly the same similarity to a question have no fixed order in the search by meaning; no course holds two
passages with the same text today, so R3 has not met that case.

## R5, R6 — the form of a question and of an explanation

Both relations read verdicts of the judge model ([README.md](README.md#judge-model)): for one explanation, a yes
or no on each check of the rubric (`right_answer`, `learner_choice`, `supported`). The app's model and the judge
model both answer a little differently every time, so a changed verdict alone proves nothing. Each relation
therefore has a **control**: the same case made or judged once more with nothing changed. Code:
[`src/evalharness/relations/judged_form.py`](src/evalharness/relations/judged_form.py) (transformations and the
rule), [`src/evalharness/judge/form_relations.py`](src/evalharness/judge/form_relations.py) (the two runs).

**R5, option order.** The texts of a question's options move one place up under the same ids: the second text goes
to the first id, the first text to the last, and the key and the learner's wrong choice move with their texts. It
is the same question with the same right and wrong answer, printed in another order. The moved question reaches
the app the way any question does: a copy of the bank file with the moved questions is mounted in place of the
file and the course is ingested; the database is read to prove that the app holds the moved questions, and after
the run that it holds the bank file's questions again. The app explains every question twice as it is (the second
time is the control) and once moved, and the judge reads each explanation once. Next to the judge's three checks,
the exact rule `key_named` asks whether the explanation names every correct option as "option" and its id; for the
moved explanation these are the ids that hold the correct texts after the move, so the rule asks for the same
answer by content. Questions: [`datasets/istqb_ctfl/option_order_v1.toml`](datasets/istqb_ctfl/option_order_v1.toml)
(30 of the first course's bank, drawn by a seed: 27 with one correct option, 3 with two).

**R6, whitespace.** Every space of the explanation is doubled, every line break is doubled, and a blank line is
added before and after it. The words and their order are unchanged. Only the judge is called: once on the
explanation as it is, once more as it is (the control), once on the changed text. Cases: the 54 explanations of the
set the judge was checked on (`explanation_set_v1`), real and planted ones.

**What must stay true, and what may vary.** A case **keeps** its results when every check has the same yes or no
as in the first result. The reasoning text and, for R5, the wording of the explanation may differ. A relation is
judged by the change of the share of cases that keep their results, from the control to the transformation, case
by case, with its 95 % interval. A case with a missing result (the app declined to explain, or a judge call
failed) is counted apart and left out.

**How the verdict is read.** The question is one-sided: are results kept *less often* after the transformation
than in the control? Results kept more often are no defect of an invariance relation. So only a drop counts, and
the rule needs one number chosen by us, not measured: the largest drop still accepted, 0.10 of the cases (the
smallest meaningful change; written before the first run). It is compared with the lower end of the interval, the
worst drop the data still allow:

| The 95 % interval of the change | Verdict | What it says |
|---|---|---|
| its lower end is above -0.10 | **holds** | a drop of 0.10 or more is ruled out; whether results are kept equally often or more often is left open |
| it lies wholly below zero | **violated** | results are kept less often after the transformation than in the control |
| anything else | **not confirmed** | the cases are too few: a drop of 0.10 or more is neither shown nor ruled out |

An interval that crosses zero is therefore not "not confirmed" by itself. That reading belongs to another
question, "did anything change, in either direction?", which the comparison of two runs asks
([METRICS.md](METRICS.md#comparison-of-two-runs)) and by which R1 is judged; there an interval that crosses zero
and reaches beyond the smallest meaningful change on either side cannot tell. Here the upper end is not read at
all. Example: R6 came out at -0.04 to +0.19; the lower end -0.04 is above -0.10, so it holds. R5 came out at
-0.14 to +0.14; the lower end -0.14 is below -0.10, so a drop of 0.10 is still possible: not confirmed. See
"Limits" for one correction of the code.

**What it catches.** R5: an explanation that depends on where an option stands, for example a model that leans
towards an option letter, or code that reads the key or the learner's choice by position. R6: a judge that reads
layout as content, which would make its verdicts depend on how the app's model happens to format its text.

**A run names its judge.** A run starts only when `judges/` holds the record of the judge model with this rubric
and the record's fingerprint is the fingerprint of the rubric and message as they are now; the run's record keeps
the judge's model, the model names the provider returned, the fingerprint, the hash of the labels and the kappa per
check. A call answered by another model than the one the agreement was measured with ends the run with an error.

```powershell
# from the repository root: the LLM proxy records into the folder of the local course's recordings
$env:EVAL_PROXY_MODE = "record"; $env:EVAL_PROXY_CASSETTES = "./evaluation-harness/cassettes_local"
docker compose -f compose.yaml -f evaluation-harness/compose.proxy.yaml up -d --wait
# from evaluation-harness/
poetry run python -m evalharness.judge.form_relations whitespace runs/judge/explanation_set_v1 --rubric rubrics/explanation_v2.toml
poetry run python -m evalharness.judge.form_relations option-order datasets/istqb_ctfl/option_order_v1.toml
```

### Results, 2026-11-29

Judge `anthropic/claude-haiku-5-5`, rubric `explanation_v2` (kappa with the author's labels: `right_answer` 1.00,
`learner_choice` 1.00, `supported` 0.74); app `f7a2df9`, answer model `openai/gpt-5.4-mini`.

| Relation | Cases with all results | Kept in the control | Kept after the transformation | Change (95 % interval) | Lower end against the accepted drop -0.10 | Verdict |
|---|---|---|---|---|---|---|
| R5, option order | 29 of 30 | 26 (0.90, 0.74 to 0.96) | 26 (0.90, 0.74 to 0.96) | 0.00 (-0.14 to +0.14) | -0.14, below | not confirmed |
| R6, whitespace | 54 of 54 | 44 (0.81, 0.69 to 0.90) | 48 (0.89, 0.78 to 0.95) | +0.07 (-0.04 to +0.19) | -0.04, above | holds |

Cases whose result changed, per check:

| Check | R5 control | R5 moved | R6 control | R6 respaced |
|---|---|---|---|---|
| `right_answer` | 0 | 0 | 0 | 0 |
| `learner_choice` | 1 | 0 | 3 | 1 |
| `supported` | 3 | 3 | 8 | 5 |
| `key_named` (exact rule, R5 only) | 0 | 0 | - | - |

- R5: in all 29 moved explanations the app named the options that hold the correct texts after the move, and the
  judge's `right_answer` never changed. Every change after the move is in `supported`, as many as in the control:
  three explanations each, in different questions except one. 29 questions cannot rule out a drop of 0.10, so the
  relation is not confirmed, not violated.
- R5, the case left out: for question A-23 the app's model declined to explain the question as it is, both times,
  and explained it after the move. One case; no conclusion is drawn from it.
- R6: results change less often after the whitespace grows than between two plain readings of the same text. The
  judge's own variation (10 of 54 cases, 8 of them on `supported`) is larger than anything whitespace adds.
- Paid: USD 0.216 for R5 (90 requests for an explanation, 88 explanations, 88 judge calls) and USD 0.033 for R6 (54 new judge
  calls; the 108 calls of the first result and the control were answered from the recordings of the agreement
  runs). A repeated command costs nothing.

**Limits.** One move of the options (one place up), not every order. The control of R5 varies two things at once,
the app's model and the judge, and cannot tell them apart; R6 shows the judge's part alone. `supported` is the
check the judge agrees on least with the labels, and it carries almost every change. The first run of R6 showed a
defect of the rule's code: an interval reaching far above zero was reported as "not confirmed" although the rule
as written only asks that results are not kept less often; the code was corrected before R5 was run, and R6 was
judged again from the same recorded replies.

## R7 — a text PDF and its scan

**Transformation.** A learner uploads a document as a scan: every page only a picture, without a text layer, so
the app reads it with OCR (OCRmyPDF and Tesseract) instead of taking the text from the file. The words on the
pages are the same as in the text version, so this is a change of form that keeps the content. Two documents, with
the same rule:

- invented notes of a learner, five pages written for the run in
  [`datasets/lumen_moths/scan_notes_v1.toml`](datasets/lumen_moths/scan_notes_v1.toml), with 20 questions, each
  naming the page that answers it; the harness draws the text PDF and the scan (`testdata/uploads.py`). Their facts
  are in no course, so only the upload answers them. Runs anywhere the stack runs;
- pages 39-48 of the first course's syllabus,
  [`datasets/istqb_ctfl/scan_pages_v1.toml`](datasets/istqb_ctfl/scan_pages_v1.toml): the same pages cut from the
  course file as they are, and drawn as pictures at 200 dots per inch. The questions are the 24 answerable questions
  of the course's Q&A set whose answer section lies on these pages. Real layout, tables and terms; the file stays
  on the local machine, so this run is local only, and its answers are not judged.

**The control.** Search does not vary between two identical uploads, but the app's model and the judge do. So
every number is also measured on the text version uploaded a second time, by another learner, and the scan is
judged against that control, question by question. Each of the three uploads has its own learner, so a search
sees one of them only; every answer and every judge call of each upload is a new call, never one served from a
recording of another upload.

**What must stay true, and what may vary.**

- **Answer found.** The first 5 passages of a learner's usual search (the app's own number of passages and lowest
  score) hold a passage of the upload from a page that answers the question; the share of questions.
- **First passages kept.** The first 5 passages of a search with no lowest score share at least 4 with those of the
  text version, in any order (a passage of an upload is named by its place in the upload); the share of questions.
- **Answer verdicts kept.** For the notes: the answer gets the same results as the answer of the text version: the
  app answered or declined, and the judge's yes or no on `supported` and `answers_question`
  ([`rubrics/answer_v2.toml`](rubrics/answer_v2.toml)); a declined answer passes none of the judge's checks. The
  wording of the answer may differ.

Each of the three is judged by the change of its share from the control to the scan with its 95 % interval, by the
one-sided rule of R5 and R6: **holds** when the lower end lies above -0.10, **violated** when the whole interval
lies below zero, **not confirmed** otherwise. 4 of 5 and -0.10 were written before the first run. 4 of 5, not 5:
the calibration of R2 showed that a change of letter case and punctuation alone moves one of the 5 passages for
most questions, and OCR changes at least as much as that.

**The error rate of OCR.** Next to the relation, the character error rate (CER) of the text OCR read against the
text the text version gave, per page and over the document, with its worst page
([METRICS.md](METRICS.md#character-error-rate-of-ocr)). Every page is also uploaded alone, as text and as a scan,
because the app cuts a document into passages that cross pages. A page OCR read nothing on stays in the count, with
all its characters missing. No target is set: the number says how far OCR changed the text the relation sees.

**The run refuses** a text version that needed OCR, a scan with a page that was read from a text layer (either way
it would not compare a text layer with OCR), and, for the notes, a text version whose stored text does not read
back exactly as written: the text of an upload is read back from its stored passages, and an error of that
read-back must never count as an error of OCR.

**What it catches.** OCR that misreads enough of a page to move its passages away from the questions about it; a
scan whose pages are stored with other page numbers than the text version, so the answer page is no longer found;
OCR text cut into passages differently enough to change what the model is given; an answer step that treats
passages read by OCR otherwise than typed ones.

```powershell
# from the repository root: the LLM proxy records new calls (the notes' answers and judge calls)
$env:EVAL_PROXY_MODE = "record"
docker compose -f compose.yaml -f evaluation-harness/compose.proxy.yaml up -d --wait
# from evaluation-harness/
poetry run python -m evalharness.evaluation.scan_run datasets/lumen_moths/scan_notes_v1.toml
poetry run python -m evalharness.evaluation.scan_run datasets/istqb_ctfl/scan_pages_v1.toml
```

### Results, 2026-12-05

App code of commit `53e75f1` (OCRmyPDF 17.14.2, Tesseract 5.5.0); answer model `openai/gpt-5.4-mini`; judge
`anthropic/claude-haiku-5-5`, rubric `answer_v2`. Report: [reports/scan-relation-2026-12.md](reports/scan-relation-2026-12.md).

| Document | CER, document (worst page) | Answer found: control → scan, change (95 % interval) | First 5 kept: control → scan, change | Answer verdicts kept: control → scan, change |
|---|---|---|---|---|
| invented notes, 5 pages, 20 questions | 0.0015 (0.0048) | 15 → 15 of 20, 0.00: **holds** | 20 → 20 of 20, 0.00: **holds** | 20 → 19 of 20, -0.05 (-0.25 to 0.00): **not confirmed** |
| syllabus pages 39-48, 24 questions (local) | 0.0594 (0.1575) | 5 → 6 of 24, +0.04 (0.00 to +0.21): **holds** | 24 → 23 of 24, -0.04 (-0.21 to 0.00): **not confirmed** | not run |

- No page was unreadable; every page of both scans went through OCR.
- Notes: OCR changed 9 characters of 6037: a space lost twice ("hall is" read "hallis", "Hill is" "Hillis"), the
  word "I" read as `|` five times, a straight apostrophe read as a curly one twice. Search did not move: the same answers found, all
  five first passages kept for 19 questions and four for one.
- Notes, answers: one question changed one result with the scan (N06, `supported`). Its answer page was read
  without any error. The scan's answer worded the rule a little differently and called the notes "the handbook";
  the judge counted that against it, while the control's answer also said "the handbook" and passed. The change
  is the variation of the app's model and the judge, not of OCR, but 20 questions cannot rule out a drop of 0.10.
- Syllabus: most of the error rate is page layout, not misread letters. The text layer gives the page header and
  footer at the start of the page, OCR reads the footer at the bottom, so the same 90 characters count as removed
  and added: about 175 errors on every page. Misread characters: bullets `•` read as `e`, `≤` as `<`, `…` as
  `...`, `–` as `—`, `Forgács` as `Forgacs`, `likelihood` as `likelinood`, table rules as `|`, the logo as `——_`.
  Page 9, the worst, holds a table.
- Syllabus, search: the upload repeats pages the course itself holds, so the course's own passages take most of
  the first five places; the upload's answer page is found for only 5 or 6 of 24 questions in every version. One
  question (QA-63) kept 3 of its 5 first passages with the scan, the others 4 or 5; with one change in 24 the
  interval of the change reaches -0.21, so the relation is not confirmed.
- Paid: USD 0.059 (60 answers of the app's model and 60 judge calls, all new). A repeated command costs nothing:
  every call is in `cassettes/`.

**Limits.** The scans are drawn by a program: straight, clean black on white, no skew, stains or compression. A
photographed or worn page reads worse, so these numbers are the best case of OCR, not a typical one. One document
of each kind; the notes have plain lines without tables or columns. Pages are measured one by one, as the app's
OCR reads them one by one too.
