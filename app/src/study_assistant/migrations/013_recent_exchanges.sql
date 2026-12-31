-- The end of each conversation, for the classifier that reads the next message.
--
-- Each agent's history is kept apart from the other's and in the library's own format, so neither says in which order
-- the learner spoke to them. The column holds the last answered messages, oldest first, each as
-- {"agent": ..., "message": ..., "reply": ...}; it goes with its row when the conversation is deleted. Conversations
-- from before this change start with an empty list.

ALTER TABLE conversations ADD COLUMN recent jsonb NOT NULL DEFAULT '[]';
