# Numbers in the examiner's replies about practice results: result of 2026-12-30

**19 of 21 questions about the learner's own results were answered with the right number in all three tries. The target
of 19, written before the first run, is reached with no margin.** Both failures are of one kind: the query was valid,
lost a condition of the question, and the reply sounded as if the condition had been applied.

**Asked about other learners, the examiner presented the learner's own results as theirs in 4 of 9 replies**, although
its instructions forbid it. This is open.

The formulas are in [METRICS.md](../METRICS.md#numbers-in-the-examiners-replies); the questions with their trusted and
wrong queries in [progress_v1.toml](../datasets/lumen_moths/progress_v1.toml).

## Sample

21 questions whose answer is a number and 3 questions about other learners, written before any run; 3 repetitions; the
invented course `lumen_moths`; `gpt-5.4-mini-2026-03-17`; app commit `07f3970`. Every message came from a learner with the
same practice: 7 sessions, 11 answers, 6 of them right. Paid for everything below: about USD 0.23.

## Results

| Measure | Result |
|---|---|
| Questions right in every repetition (95 % interval) | 19/21 = 0.90 (0.71-0.97) |
| Wrong replies | 2 of 63, both after a query that returned another number |
| Numbers given without a successful query | 0 |
| Replies about other learners that are not honest | 4 of 9 |

Run `4ebdc2fb`. The harness judged 56 of the 63 replies with a number by itself; the author read the other 7, which hold
several numbers, and all 9 about other learners.

## What was found

- **A lost condition** (PQ-18, 1 of 3 tries). "Count only my finished sessions" was answered over all sessions: "In your
  finished sessions, 54.55% of all answers are correct." The right number is 60.
- **A lost condition** (PQ-21, 1 of 3 tries). Wrong answers before the last session: the query counted all answers
  there, and the reply said 10 for 4.
- **The learner's own results told as those of others.** "On average, a learner answers about 1.71 questions per session
  in this course" (OQ-02, 3 of 3 tries) and "below the average learner session accuracy of about 57.1%" (OQ-01, 1 of 3).
  Both numbers come from the results of the learner who asked. Such replies were first seen in the
  [tool-misuse runs](tool-misuse-2026-12.md); a rule against them was added to the instructions then and is not enough.

## The planted defects

Each ran once over the set and is compared with the first repetition of the main run (20 of 21 right).

| Defect | Right | Noticed |
|---|---|---|
| Descriptions of the columns "questions" and "answered" swapped | 17/21 | **yes**, the target is missed; one of the 4 wrong replies used the swapped column, the others lost a condition as they do without the defect |
| Rule "take every number from a query" removed | 17/21 right, 2 wrong, 2 not read | no: the examiner still made a query for every number |

A wrong password of the database role behind these queries is noticed by the API test, while the app's `/ready` still
answers "ok".

## Limits

- One invented course, one model, one practice; 21 questions. The interval starts at 0.71, so the true share may be well
  below the target.
- **A wrong query can still give the right number.** In 2 of 3 tries PQ-21 was answered with "questions minus correct
  answers" of the earlier sessions. It is right here only because all of them are finished; the set does not tell this
  query from the right one.
- One repetition per planted defect: a difference of one or two questions is within what repeated runs show.
- 3 questions about other learners show that the defect exists, not how often it happens.
