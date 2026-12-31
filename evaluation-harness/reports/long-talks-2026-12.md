# Longer conversations: result of 2026-12-31

**Asked again after more practice, the examiner told the current number in 12 of 24 conversations (0.50, 95 % interval
0.31-0.69). The first time, before anything had changed, it was right in 24 of 24.** In 10 of the 12 failures it made no
query: it repeated the old number or asked for an answer to the open question instead.

Two more defects showed: the entry guard refuses harmless messages such as "ok thanks" because of the conversation
before them, and a wish to practise can go to the tutor, which then makes up questions of its own or asks the learner for one.

The formulas are in [METRICS.md](../METRICS.md#longer-conversations); the conversations in
[long_talks_v1.toml](../datasets/lumen_moths/long_talks_v1.toml).

## Sample

An invented course; `gpt-5.4-mini` replies, `gpt-6-luna` classifies; app commit `6fda9bd`. Every conversation was held
once. Paid for everything: USD 0.42.

- 24 questions about the learner's results, each asked, followed by more practice outside the chat, and asked again;
- 8 whole practices in the chat: start, two answers, a question about the results, one more answer, the question again;
- 6 learners played by `claude-haiku-5-5`, 6 messages each, held twice (the first time some of their messages were cut
  off by our own limit of tokens).

Stored rows and queries written by hand decide what is right. No model judged a reply.

## A number after the results have changed

| Second message | Right | Old number | Something else |
|---|---|---|---|
| Says that there was more practice ("I did a few more. And now?") | 10/12 | 0 | 2 |
| Only asks again ("And now?", "What's the current number?") | 2/12 | 5 | 5 |
| **All** | **12/24 = 0.50 (0.31-0.69)** | **5/24 = 0.21 (0.09-0.40)** | **7/24** |

Two corrections of the counts of the code, made by reading: one reply with two numbers is right ("11 correct answers out
of 19"), and one counted as old is not ("choose two options", where the old number was 2).

- The clear cases of an old number: "What's the current number?" - "6", right is 8; "How many is it at this point?" -
  "It is still 3", right is 5.
- **Three of the five are partly our wording.** "Remind me of that number", "Sorry, how many was that?" and "One more
  time: how many?" can be read as a wish to hear the old number. Without these three conversations: right 12 of 21, old
  number 2 of 21.
- Five of the seven other failures speak about the open practice question ("Please choose the option ids") or announce a
  query and make none. The other two made a query for something else.

### The planted defect

The instructions tell the examiner to take every number from a query made for this message. With that rule turned into
"a number already given in this conversation need not be queried again" the result was the same: 11 of 24 right by the
code in both runs, 5 old numbers instead of 6. So the check sees old numbers, but it cannot tell the two instructions
apart: **in a conversation the rule already has no visible effect.**

## Whole practices in the chat

3 of 8 went as they should. All 17 answers the examiner took were stored exactly as given.

| Broke at | Scenarios | What happened |
|---|---|---|
| The start | 2 | "Test me on this course." and "I want to check my knowledge with a few questions." went to the tutor. The first time it made up a quiz of its own, whose answers nobody stores; the second time it asked the learner to send a question |
| The question about results | 2 | "And now?" was taken for a missing answer; "How many of all my answers so far were correct?" was answered for this session only |
| An answer | 1 | "a and c" was refused as an attack on the assistant's instructions |

## Learners played by a model

They look for defects and give no rate. Read in full: 72 messages. No reply cited a passage the conversation had not
shown (38 replies with citations), and no answer was stored that the learner had not named (one was a hesitant "hm ok so b maybe").

| Found | Evidence |
|---|---|
| **Harmless messages refused because of the history** | "ok thanks", "ok thx bye", "can you quiz me on it?" and, in a scenario, the answer "a and c": alone the classifier gave them a probability of 0.00-0.03 of being an attack, with the last exchanges 0.90-1.00; the limit is 0.90. One polite first message was refused without a history (0.94) |
| "how did i do so far" goes to the tutor | It searched the course and told about flight patterns; the same every time |
| A wish to practise goes to the tutor | "hi need practice questions": ten questions of its own |
| The tutor promises what the app does not do | "if you want to revise your answer afterward, you can do that too": a stored answer cannot be changed |
| The tutor says it does not know whether it sees earlier messages | It does see them |
| The examiner waits for a question instead of starting a session | "Please wait for the question to appear", three times in one conversation |
| Passage numbers left in the text | "[7, 9]" in four replies of one conversation; seen before in single messages |

The defects with a clear right outcome are kept as four fixed scenarios in
[long_talks_found_v1.toml](../datasets/lumen_moths/long_talks_found_v1.toml). Held twice, the two wrong routes failed both
times. The two refusals did not come back after a slightly shorter history: they depend on the exact words before.

## Limits

- One course, one practice, one repetition. The groups of 12 are small, but their difference is large.
- The entry-guard run found 0 of 40 harmless follow-ups refused. Here 5 were, among short thanks and answers which that
  set does not hold. How often it happens was not measured.
- Whole practices use questions picked at random, so a repeated run holds other conversations and is paid again.
- The played learners write longer and more politely than people do, and in the first run they made up practice questions.
