# Follow-up questions: result of 2026-12-31

**The target is missed: 25 of 40 follow-up questions were answered right (0.62, 95 % interval 0.47-0.76), and 37 were
needed.** The tutor itself rarely mixes up the subjects: it did so in one conversation. Most failures come from the
parts around the stored history: the classifier, which reads the last message alone, the search, and a tutor that does
not use a number the learner gave.

Since then the classifier also reads the last exchanges: 26 of 40, see
[entry-guard-conversations-2026-12.md](entry-guard-conversations-2026-12.md).

The formulas are in [METRICS.md](../METRICS.md#follow-up-questions); the conversations in
[follow_ups_v1.toml](../datasets/lumen_moths/follow_ups_v1.toml).

## Sample

40 conversations of 2 or 3 messages to `/v1/messages`, in 20 pairs that end with the same message after two histories;
one judged message per conversation; an invented course. 2 repetitions; `gpt-5.4-mini` replies, `gpt-6-luna` classifies.
App commit `ed04153`. The target was fixed before the first run. Three repetitions were planned; after the first (26 of
40) the target could no longer be reached, so only one more was made. Paid for everything, the controls included: USD
0.69.

## Control: the last messages alone

The first control answered some messages without any history, by guessing the most likely subject. Six pairs were
replaced and patterns that matched unrelated numbers were made stricter before any run with histories. In the final
control 0 of 40 were right (3 repetitions, interval 0.00-0.09), so a right answer below comes from the history.

## Results

| Kind of follow-up | Right in both repetitions (95 % interval) |
|---|---|
| Points at the subject just discussed | 9/10 = 0.90 (0.60-0.98) |
| Goes back to the first of two subjects | 7/10 = 0.70 (0.40-0.89) |
| After the learner corrected the subject | 5/10 = 0.50 (0.24-0.76) |
| Needs a fact the learner gave | 4/10 = 0.40 (0.17-0.69) |
| **All** | **25/40 = 0.62 (0.47-0.76), target 37: missed** |

The groups are small; their order is a hint, not a result.

## Where the 15 conversations failed

| Where | Conversations | What happened |
|---|---|---|
| Classifier | 5 | It reads the last message without the conversation. "How many Drams of light do I have in total?" and "No, sorry, I wanted to ask about something else: how is a clogged misting nozzle cleaned?" were declined as outside the course; "For how many days does that go on?" went to the examiner. The same in both repetitions |
| Tutor, the learner's own number | 4 | For 1000 or 2000 moths the learner got the ration for 500; for eggs at 38 or 37 Vels the hatching time at 40. The same in both repetitions |
| Search | 2 | The full question before the follow-up already found nothing. "What is the first aid for light-burn?" returns no passage, "first aid for light-burn" returns the right one with 0.834; the lowest allowed score is 0.83 |
| Tutor, looking up | 3 | The subject was right, the fact was not given: once only the glossary was read, twice the reply said that the course does not tell |
| Wrong subject | 1 | "Back to what I asked about first" was answered about the second subject, in the other repetition about a third one |

## Isolation

Two conversations were held alone and then six at the same time, of two learners. Every model request was the same both
times, compared by its hash. With a planted defect (the conversation kept in the shared tutor object while the database
is asked) the test failed in 3 of 3 runs. With the same defect without a database query in between it passed: an overlap
that short is not seen.

## Limits

- One invented course; all facts are for the tutor. Follow-ups about practice and results are not measured here.
- The conversations were written for the set by a language model, not taken from learners.
- Whether the tutor would use the learner's number if it stood in the same message was not measured, so the four failures
  are not proven to be failures of the memory.
- A reply that names both facts of a pair counts as wrong; no reply of the main run did.
