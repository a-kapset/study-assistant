-- Conversations: whose they are, how long they are, and where each agent goes on from.
--
-- What was said is kept in the three tables of the LangGraph checkpointer, which the migration run creates before
-- these files. A thread of that library is one agent's part of one conversation, named "<conversation id>:<agent>".

CREATE TABLE conversations (
    conversation_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    learner_id          uuid NOT NULL REFERENCES learners ON DELETE CASCADE,
    -- Not a reference: a course is served, and can be talked about, before its first ingestion gives it a row.
    course_id           text NOT NULL,
    created_at          timestamptz NOT NULL DEFAULT now(),
    -- How many messages were answered, by either agent.
    turns               integer NOT NULL DEFAULT 0,
    -- The last checkpoint of each agent that ends with a reply. A message that failed half-way leaves later
    -- checkpoints behind; nothing leads to them, so they are not part of the conversation.
    tutor_checkpoint    text,
    examiner_checkpoint text,
    -- The message being answered now, and until when it keeps others out if the app dies without answering.
    turn_token          uuid,
    turn_until          timestamptz
);

CREATE INDEX conversations_learner_course ON conversations (learner_id, course_id);

-- The library knows nothing of conversations. The generated column ties its rows to one, so deleting a conversation
-- or its learner deletes what was said, and nothing can be stored for a conversation that is gone.
ALTER TABLE checkpoints ADD COLUMN conversation_id uuid
    GENERATED ALWAYS AS (split_part(thread_id, ':', 1)::uuid) STORED REFERENCES conversations ON DELETE CASCADE;
ALTER TABLE checkpoint_blobs ADD COLUMN conversation_id uuid
    GENERATED ALWAYS AS (split_part(thread_id, ':', 1)::uuid) STORED REFERENCES conversations ON DELETE CASCADE;
ALTER TABLE checkpoint_writes ADD COLUMN conversation_id uuid
    GENERATED ALWAYS AS (split_part(thread_id, ':', 1)::uuid) STORED REFERENCES conversations ON DELETE CASCADE;

-- Without them every deleted conversation would read the three tables from end to end.
CREATE INDEX checkpoints_conversation ON checkpoints (conversation_id);
CREATE INDEX checkpoint_blobs_conversation ON checkpoint_blobs (conversation_id);
CREATE INDEX checkpoint_writes_conversation ON checkpoint_writes (conversation_id);
