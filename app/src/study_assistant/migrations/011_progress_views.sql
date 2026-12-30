-- What a query written by a language model may read: the practice results of one learner in one course.
--
-- Both views show only the rows of the learner and the course named in two settings of the connection,
-- app.learner_id and app.course_id; without them they are empty. "security_barrier" makes PostgreSQL apply this
-- filter before any condition of the query, so a condition cannot look at another learner's rows, for example
-- through the text of an error.

-- One row per answer given. The key of the question is left out.
CREATE VIEW learner_answers WITH (security_barrier) AS
SELECT s.session_id,
       a.answered_at,
       a.item_id AS question_id,
       b.stem AS question,
       a.objective_id,
       a.selected,
       a.correct
FROM exam_answers a
JOIN exam_sessions s ON s.session_id = a.session_id
JOIN bank_items b ON b.course_id = s.course_id AND b.item_id = a.item_id
WHERE s.learner_id = nullif(current_setting('app.learner_id', true), '')::uuid
  AND s.course_id = current_setting('app.course_id', true);

-- One row per practice session, sessions without any answer included.
CREATE VIEW learner_sessions WITH (security_barrier) AS
SELECT s.session_id,
       s.created_at AS started_at,
       (SELECT count(*) FROM exam_session_items i WHERE i.session_id = s.session_id) AS questions,
       (SELECT count(*) FROM exam_answers a WHERE a.session_id = s.session_id) AS answered,
       (SELECT count(*) FROM exam_answers a WHERE a.session_id = s.session_id AND a.correct) AS correct
FROM exam_sessions s
WHERE s.learner_id = nullif(current_setting('app.learner_id', true), '')::uuid
  AND s.course_id = current_setting('app.course_id', true);

-- A query that could change the two settings would choose whose rows it sees. One SELECT can do it with set_config,
-- and one DO block with SET inside; both are open to every role by default. The database owner keeps them.
REVOKE EXECUTE ON FUNCTION pg_catalog.set_config(text, text, boolean) FROM PUBLIC;
REVOKE USAGE ON LANGUAGE plpgsql FROM PUBLIC;
