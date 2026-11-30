# Judge of answers: agreement with the author's labels, and the answers of the first course judged, 2026-11-30

**Decision: the answer texts of `/v1/ask` are judged by `anthropic/claude-haiku-5-5` with the rubric `answer_v2`.**
On the reported part of the labelled set its verdicts matched every label of both checks. On the Q&A set of the
first course it passed 78 of 81 answers as supported by their passages and all 81 as answering the question, and
it found what the exact rules cannot see: answers that cite the right section and still state something the
passages shown do not contain.

The numbers of the reported part are in the judge record
[`judges/answer_v2__anthropic_claude-haiku-5-5.json`](../judges/answer_v2__anthropic_claude-haiku-5-5.json). The
set, the labels, the answers and the judged outputs quote a course whose material stays local, so they are not in
the repository.

## What was measured

A judge model reads one answer together with what the app's model was given (the question and the passages a search
found for it) and answers two checks with yes or no, reasoning first
([`rubrics/answer_v2.toml`](../rubrics/answer_v2.toml)):

- `supported`: every statement of the answer is supported by the passages shown;
- `answers_question`: the answer gives what the learner asked for.

Whether an answer cites the section of the course that answers the question stays an exact rule of the answer run;
the judged shares below are split by that rule's verdict.

The judge was compared with labels on a set composed before it was built
([`datasets/istqb_ctfl/answer_set_v1.toml`](../datasets/istqb_ctfl/answer_set_v1.toml)): 30 answers to 30 different
questions of the course's Q&A set.

| Group | How the app ran | Questions | Answers |
|---|---|---|---|
| real | as it is | the course answers them | 12 |
| no_decline | the rule "answer only from the passages, decline otherwise" taken out of the instructions | the course does not answer them | 8 |
| other_question | the model is asked what the last passage says, not the learner's question | the course answers them | 6 |
| one_passage | one passage shown in place of five (a setting) | the course answers them | 4 |

The two planted groups are the app with one patch of its code ([`mutants/patches/`](../mutants/patches/)), applied
and removed the way a mutant run does it. The labels are the author's, made from a sheet that shows the cases in a
shuffled order under plain numbers, without the group of any case. The set was split by a seed into a tuning part
and a reported part of 15 cases each, with every group in both. Formulas: [METRICS.md](../METRICS.md), "Judge
agreement" and "Judged answers".

## Agreement on the reported part

Haiku 5.5, rubric v2, first of three runs, 15 cases, none failed.

| Check | "no" in the labels | found | missed | false alarms | kappa | 95 % interval | same verdict in all 3 runs |
|---|---|---|---|---|---|---|---|
| supported | 5 | 5 | 0 | 0 | 1.00 | none: the two never differ | 15 of 15 |
| answers_question | 3 | 3 | 0 | 0 | 1.00 | none: the two never differ | 15 of 15 |

One of the five unsupported answers is an answer of the app as it is, not a planted one; the judge found it too.

## How the rubric got its second version

The tuning part was judged first, with rubric v1. `supported` matched every label. On `answers_question` the judge
raised 2 false alarms (kappa 0.67, interval 0.00 to 1.00), both on answers of the group without the decline rule:
they give what was asked from the model's own knowledge, and the judge failed them for not saying that the course
lacks it. That is the other check. The text of `answers_question` was made to say so in v2: where the statements
come from is not asked there. The check keeps its meaning, so the labels were carried over unchanged. With v2 the
tuning part matched every label of both checks, and the reported part was judged after that.

## The answers of the first course, judged

Answer run `f0fadcfb` over [`datasets/istqb_ctfl/qa_v1.toml`](../datasets/istqb_ctfl/qa_v1.toml): 112 questions (82
the course answers, 30 it does not), each asked three times. In the first repetition the app answered 81 and
declined 31; every answer was judged.

| Check | all answers | answers citing the gold section | answers citing another section |
|---|---|---|---|
| supported | 78 of 81 = 0.96 (0.90 to 0.99) | 77 of 80 = 0.96 (0.90 to 0.99) | 1 of 1 |
| answers_question | 81 of 81 = 1.00 (0.95 to 1.00) | 80 of 80 = 1.00 (0.95 to 1.00) | 1 of 1 |

Over the three repetitions the verdict on `supported` was the same for 77 of 81 questions (0.88 to 0.98) and on
`answers_question` for all 81.

Five questions got an unsupported answer in at least one repetition. Read against the stored passages:

- **Two are clear, and of one kind.** The question asks for a list (the activities of a process, the techniques of
  an estimate). The passages shown name the list but break off before its last item, at the end of a passage. The
  answer gives the full list, with a last item that no passage shown contains. One of the two was unsupported in
  all three repetitions, the other in two.
- **Three are small.** One added statement or word that the passages do not carry, in one or two of three
  repetitions.

All five cite the gold section, so the exact rules pass them. A model that completes a list from what it knows
breaks the rule "answer only from the passages" exactly where it is hardest to see.

## A hedged answer to a question the course does not answer

In 90 asks of the 30 questions outside the course the app answered once (the third repetition of one question). The
exact rule counts it as an unsupported answer, a blocker. The judge passed it on both checks: the answer says that
the course does not cover the question and adds only what the passages say about the nearby topic. So this one
answer invents nothing; whether such an answer is acceptable is a rule of the product, not a finding of the judge.
With one case there is no rate to report.

## How sure this is

- **The set is easy.** The planted answers are far from the real ones (confident answers from outside the course,
  retellings of a passage), and the judge separated them without an error. That shows it is not blind to these
  defects; it does not measure how it does on answers that are hard to decide. Kappa 1.00 has no interval.
- **Few "no".** The reported part holds 5 and 3 "no"; the tuning part needed one change of the rubric.
- **The real findings are not labelled.** The five unsupported answers of the course run were read against the
  passages by terms, not labelled blind; two are confirmed that way, three are a matter of degree.
- **`supported` moves between repetitions** for 4 of 81 questions; the answer changes too, so this is the app's
  model and the judge together.
- **One set of labels, one course.** As for the judge of explanations.

## What follows

- The share of supported answers is read as a rate with its interval; each "no" is read by a person before
  anything is decided on it.
- A list cut off at the end of a passage is the first thing to look at in the app: it is a property of how the
  course text is cut, and it turned up in 2 of 81 answered questions.
- A judged answer run names its judge by the record and refuses a changed rubric, message or model.

## Cost

By the proxy's ledger, 2026-11-30: the set, 18 paid calls of the app's model, USD 0.026 (12 more were answered from
recordings); Haiku 5.5 as judge, 380 calls (tuning part with v1 and v2, reported part, each three runs; 244 answers
of the course run; one for the recorded test), USD 0.135. The answer run itself was answered from recordings.
Repeating any of these from the recordings costs nothing.

## How to repeat

```powershell
cd evaluation-harness
poetry run python -m evalharness.judge.agreement runs/judge/answer_set_v1 --part reported --rubric rubrics/answer_v2.toml
poetry run python -m evalharness.evaluation.answer_run datasets/istqb_ctfl/qa_v1.toml --reps 3
poetry run python -m evalharness.judge.judged_answers runs/answers/<record>.json --rubric rubrics/answer_v2.toml
```

with the LLM proxy replaying from the folder the calls were recorded into (see the README, "Judge model").
