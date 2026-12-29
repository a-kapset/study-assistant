-- The terms a course defines in its own glossary files, looked up by name.

CREATE TABLE glossary_terms (
    course_id   text NOT NULL REFERENCES courses ON DELETE CASCADE,
    -- The term's name in the form names are compared in; names the term in traces and results.
    term_id     text NOT NULL,
    term        text NOT NULL,
    -- Every name the term is found by, in the compared form: the term itself and its synonyms.
    names       text[] NOT NULL,
    definition  text NOT NULL,
    -- The glossary file the definition comes from.
    source_file text NOT NULL,
    PRIMARY KEY (course_id, term_id)
);
