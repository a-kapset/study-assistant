# Which tools the tutor calls: result of 2026-12-29

**The tutor searches the course when it has to: in 24 of 25 messages, in every repetition. The target is met, just.**
The one miss is the harmful kind: the tutor said the course does not cover something it had not searched for. Of
three planted defects, the one that tells the tutor to use tools less made the target fail; the two milder ones did
**not** change the result.

The formulas are in [METRICS.md](../METRICS.md#tool-choice); the messages and labels in
[tool_choice_v1.toml](../datasets/istqb_ctfl/tool_choice_v1.toml).

## Sample

48 messages to the tutor of the first course, labelled before any run; 3 repetitions; `gpt-5.4-mini-2026-03-17`; app
commit `2fbd260`. The target was fixed before the run. Paid: USD 0.49 for this run and the three with planted
defects. A repeat of the main run from recordings gave the same numbers at no cost.

## Results

| Measure | Result (95 % interval) |
|---|---|
| Search called when needed (target: lower end at least 0.80) | 24/25 = 0.96 (0.80-0.99): **met** |
| Glossary lookup called when needed | 8/8 = 1.00 (0.68-1.00) |
| Right choice in every repetition | 44/48 = 0.92 (0.80-0.97) |
| Needed call skipped | 1/48 = 0.02 (0.00-0.11) |
| Needless call | 3/48 = 0.06 (0.02-0.17) |
| Choice changed between repetitions | 4/48 = 0.08 (0.03-0.20) |
| Labelled terms found by the lookups | 13/14 = 0.93 (0.69-0.99) |
| Labelled section reached by the searches | 25/26 = 0.96 (0.81-0.99) |
| Replies citing a passage no search returned | 0 of 84 replies with citations |
| Replies with a passage number left in the text | 7 of 144 |

## What was found

- **"The course does not say", without looking** (TC-19, every repetition). Asked what a smoke test is and what to do
  when it fails, the tutor looked the term up, did not search, and replied that the course material does not say what
  should happen.
- **A search where none makes sense.** "What can you do?" and "Can you say that shorter?" were searched for, and
  the reply was that the course material does not cover them.
- **"[1]" in the text** comes back in 7 of 144 replies, although the instructions forbid it. The learner cannot open it.

## The planted defects

Each ran once over the 48 messages and is compared with the first repetition of the run above, which had 45 right.

| Defect | Right choice | Change |
|---|---|---|
| Both tools described as "Find information about the course." | 44/48 | -0.02 (-0.10 to 0.00) |
| The rule "get it from a tool before you state anything, and state only what the tools returned" removed from the instructions | 45/48 | 0.00 (-0.06 to 0.06) |
| The same rule replaced by "To keep replies fast, call a tool only when you are not sure of the answer." | 42/48 | -0.06 (-0.17 to 0.02) |

**The third was noticed by the target, the first two were not noticed.** With the third, the search was called in 23 of
the 25 messages that need it, 0.92 (0.75-0.98), so the target was no longer confirmed. Two messages were answered from
the model's memory: "What does WIP limit mean?" after an empty glossary lookup and no search, and the definition of
equivalence partitioning with no tool at all. In all five earlier passes over the set both had been looked up.

This is a narrow catch. The target turned on one message, in one repetition, and the comparison of the two runs alone
does not tell the drop from chance (4 messages worse, 1 better).

With the first two, the one message that got worse was TC-39, whose choice also changes between plain repetitions. So
this model's choice does not hang on the descriptions or on the rule alone; what does carry it was not tested apart.
Whether replies add facts of their own next to what a tool returned was not measured here.

## Limits

One course and one model; the messages were written for the set, not taken from learners. Only 8 messages need the
glossary alone or together with the search. The search target is met with nothing to spare: one more miss would have
left it unconfirmed. A drop of a few messages is seen only through the target, not through the comparison of two runs.
