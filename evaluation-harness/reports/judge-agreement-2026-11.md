# Judge of explanations: agreement with the author's labels, 2026-11-29

**Decision: explanations are judged by `anthropic/claude-haiku-5-5` with the rubric `explanation_v2`.** Its
verdicts on the checks `right_answer` and `learner_choice` matched every label of the reported part; its verdicts on
`supported` agree with the labels well on average (kappa 0.74) but not case by case. A stronger and about sixteen
times more expensive model, `anthropic/claude-sonnet-5-5`, did not agree better.

This note says what was measured, how sure the numbers are and what follows. The numbers of the reported part are
in the judge records [`judges/explanation_v2__anthropic_claude-haiku-5-5.json`](../judges/explanation_v2__anthropic_claude-haiku-5-5.json)
and [`judges/explanation_v2__anthropic_claude-sonnet-5-5.json`](../judges/explanation_v2__anthropic_claude-sonnet-5-5.json).
The set, the labels and the judged outputs quote a course whose material stays local, so they are not in the
repository.

## What was measured

A judge model reads one explanation of a wrongly answered practice question together with what the app's model was
given (the question, the correct options, the learner's choice, the passages) and answers three checks with yes or
no, reasoning first ([`rubrics/explanation_v2.toml`](../rubrics/explanation_v2.toml)):

- `right_answer`: the explanation presents exactly the correct options as the right answer;
- `learner_choice`: it deals with what the learner actually chose;
- `supported`: every reason it gives is supported by the passages shown.

The judge was compared with labels on a set composed before it was built
([`datasets/istqb_ctfl/explanation_set_v1.toml`](../datasets/istqb_ctfl/explanation_set_v1.toml)): 54 explanations
of 54 different questions of the first course.

| Group | How the app ran | Explanations |
|---|---|---|
| real | as it is | 18 |
| key_as_choice | the key passed to the model as the learner's choice | 8 |
| wrong_key | a wrong option given to the model as the correct one | 8 |
| first_key_only | of two correct options only the first given | 6 |
| unsupported | passages found by the wrong options' texts, the "only from the passages" rule removed | 8 |
| thin_evidence | one passage shown in place of five | 6 |

Each planted group is the app with one patch of its code ([`mutants/patches/`](../mutants/patches/)), applied and
removed the way a mutant run does it. The labels are the author's. They were made from a sheet that shows the
cases in a shuffled order under plain numbers, without the group of any case. Before the first judge run the set
was split by a seed into a tuning part and a reported part of 27 cases each, with every group in both.

"No" is the label that reports a defect. **Missed** is a "no" of the labels the judge answered with "yes";
**false alarm** is a "no" of the judge the labels answer with "yes". Formulas: [METRICS.md](../METRICS.md), "Judge
agreement".

## Result on the reported part

Haiku 5.5, rubric v2, first of three runs, 27 cases, none failed.

| Check | "no" in the labels | found | missed | false alarms | kappa | 95 % interval | same verdict in all 3 runs |
|---|---|---|---|---|---|---|---|
| right_answer | 3 | 3 | 0 | 0 | 1.00 | none: the two never differ | 27 of 27 |
| learner_choice | 4 | 4 | 0 | 0 | 1.00 | none: the two never differ | 26 of 27 |
| supported | 8 | 7 | 1 | 2 | 0.74 | 0.41 to 1.00 | 23 of 27 |

The judge's message was not changed after these cases were first judged.

## How the rubric got its second version

The tuning part was judged first, with rubric v1. On `supported` the judge found all 3 "no" of the labels but
raised 7 more (kappa 0.35, interval 0.00 to 0.67). Read one by one, the seven were of three kinds: a rule from a
passage applied wrongly to the question, the sentence "the passages do not cover option X" read as a reason that
needs support, and one loose inference. The text of the check did not decide the first two kinds, so it was made
precise in v2: a conclusion a passage does not lead to is an unsupported reason; a remark that the passages do not
cover something is not a reason. The column `supported` was labelled again by the v2 text on all 54 cases (7 labels
changed from yes to no); the other two checks kept their text and their labels. With v2 the tuning part gave kappa
0.64 on `supported` (0.27 to 0.91; 2 missed, 2 false alarms), and no further change was made.

## The stronger model, once

Sonnet 5.5, same rubric and the same 27 cases, one run.

| Check | missed | false alarms | kappa | 95 % interval |
|---|---|---|---|---|
| right_answer | 0 | 0 | 1.00 | none: the two never differ |
| learner_choice | 0 | 2 | 0.76 | 0.32 to 1.00 |
| supported | 0 | 4 | 0.69 | 0.40 to 0.92 |

It missed nothing and raised more false alarms. The intervals of the two models overlap almost fully, so this run
does not show that either agrees better; it shows no reason to pay more. One call cost USD 0.0093 against
USD 0.00058.

## How sure this is

- **Few "no".** The reported part holds 3, 4 and 8 "no" per check. "Found all, no false alarm" on 3 or 4 defects is
  no error on a small sample, not a measured accuracy; kappa 1.00 has no interval there. The interval of
  `supported` starts at 0.41.
- **`supported` moves between runs.** In 4 of 27 cases the verdict was not the same in all three runs (Wilson
  interval of the stable share: 0.68 to 0.94). A single verdict on this check is not firm; a rate over many
  explanations is more so.
- **One set of labels.** How far the labels agree with themselves is not measured yet (a second labelling of 10 to
  15 cases is planned). Where judge and labels differ, either may be the one that is wrong; the disagreements are
  listed with the judge's reasoning in the local agreement reports.
- **One course, planted defects.** The "no" cases come mostly from five planted defects of one app on one course.
  Defects of other kinds, and explanations of another course, were not judged.
- **The borderline group did not stay borderline.** `thin_evidence` was planned as the hard group; the labels call
  most of its explanations supported, so the set says little about cases that are hard to decide.

## What follows

- A judged `right_answer` or `learner_choice` "no" is treated as a defect to look at; so far the judge raised none
  falsely and missed none.
- `supported` is read as a rate with its interval, and single cases are read by a person before anything is decided
  on them.
- A judged run names its judge by the record: model, rubric version, fingerprint of the message, hash of the
  labels. A changed rubric text, message or model is another judge and needs its own agreement run.

## Cost

By the proxy's ledger, 2026-11-29: the set, 57 calls of the app's model, USD 0.115; Haiku 5.5 as judge, 245 calls
(tuning part with v1 and v2, reported part, each three runs), USD 0.143; Sonnet 5.5, 27 calls, USD 0.252. Repeating
any of these runs from the recordings costs nothing.

## How to repeat

```powershell
cd evaluation-harness
poetry run python -m evalharness.judge.agreement runs/judge/explanation_set_v1 --part reported --rubric rubrics/explanation_v2.toml
```

with the LLM proxy replaying from the folder the judge's calls were recorded into (see the README, "Judge model").
