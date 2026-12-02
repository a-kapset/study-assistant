-- Learner uploads: a file a learner adds to a course is stored as a document of that course with its owner.
-- Course material has no owner. The owner is kept here and nowhere else: a chunk and its vector belong to whoever
-- owns their document, so the three can never disagree about it.

ALTER TABLE documents
    -- The learner the document belongs to; deleting the learner deletes the document with its chunks and vectors.
    ADD COLUMN learner_id uuid REFERENCES learners ON DELETE CASCADE,
    -- The id a learner reads and deletes an upload by. The key of a document stays (course_id, source_file); an
    -- upload's source_file is made from this id, never from the name the client sent.
    ADD COLUMN upload_id uuid UNIQUE,
    -- The file name the client sent, kept only to show it back to the learner.
    ADD COLUMN file_name text,
    -- Numbers of the pages that gave no text, in page order; empty when every page gave some.
    ADD COLUMN pages_without_text integer[],
    -- A row is either course material (none of the four set) or an upload (all four set).
    ADD CONSTRAINT documents_upload_fields CHECK (
        num_nulls(learner_id, upload_id, file_name, pages_without_text) IN (0, 4)
    );

-- The same file uploaded twice by one learner into one course is one document: a second insert of the same bytes
-- fails here instead of doubling the learner's passages.
CREATE UNIQUE INDEX documents_upload_once ON documents (course_id, learner_id, sha256) WHERE learner_id IS NOT NULL;
