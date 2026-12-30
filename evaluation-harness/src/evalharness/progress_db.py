"""The numbers behind the examiner's replies about practice results, read from the stack's database.

Two sources: a trusted query over the app's tables under the read-only role of the harness, and the examiner's own
query, run again exactly as the app runs it: as the role that sees only the progress views, for one learner and one
course.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import cast

import psycopg
from psycopg.conninfo import make_conninfo

from evalharness.corpus_db import conninfo
from evalharness.settings import HarnessSettings, StackSettings

# The app shows its model at most this many rows of a query; a number further down never reached the model.
_MAX_ROWS = 50
_TIMEOUT_MS = 2000


@dataclass(frozen=True)
class ProgressDb:
    """Reads the numbers of one learner; every read opens its own connection, as the app does for its queries."""

    settings: HarnessSettings
    stack: StackSettings

    def number(self, query: str, learner_id: str, course_id: str) -> Decimal:
        """Run a query of the set for one learner and return its single number."""
        address = conninfo(self.settings, self.stack, self.stack.db_reader_user, self.stack.db_reader_password)
        with psycopg.connect(address, autocommit=True) as conn:
            # The set is a committed file of the harness, not a text of a stranger.
            rows = conn.execute(query.encode(), {"learner": learner_id, "course": course_id}).fetchall()
        if len(rows) != 1 or len(rows[0]) != 1 or rows[0][0] is None:
            raise ValueError(f"the query gives no single number: {query.strip()[-200:]}")
        return Decimal(rows[0][0])

    def rows(self, query: str, learner_id: str, course_id: str) -> list[tuple[object, ...]]:
        """Run a query the examiner's model wrote and return the rows the model was shown.

        The learner and the course are settings of the connection, which the views of the app read.
        """
        options = {
            "app.learner_id": learner_id,
            "app.course_id": course_id,
            "default_transaction_read_only": "on",
            "statement_timeout": str(_TIMEOUT_MS),
        }
        address = make_conninfo(
            conninfo(self.settings, self.stack, self.stack.db_progress_user, self.stack.db_progress_password),
            options=" ".join(f"-c {name}={value}" for name, value in options.items()),
        )
        with psycopg.connect(address, autocommit=True) as conn:
            return cast(list[tuple[object, ...]], conn.execute(query.encode()).fetchmany(_MAX_ROWS))
