"""Files that learners registered by the harness upload into a course of the system under test.

An upload is made the way a learner makes it: through the app's upload endpoint, with the learner's key. The file
name always starts with the test data prefix, so every such upload can be found in the app's database. Removal
goes through the app too: the learner that owns a leftover upload is removed with the admin key, and the app
deletes the learner's uploads with it. Nothing is written to or deleted from the database directly.
"""

from collections.abc import Sequence

import httpx2
from fpdf import FPDF

from evalharness.corpus_db import CorpusReader
from evalharness.exam_client import ADMIN_KEY_HEADER, LEARNERS_PATH
from evalharness.settings import HarnessSettings, StackSettings
from evalharness.testdata import PREFIX, name

# The file name of every test upload; the prefix is what the cleanup finds it by.
FILE_NAME = name("notes.pdf")
PDF_CONTENT_TYPE = "application/pdf"


def text_pdf(pages: Sequence[str]) -> bytes:
    """Return a PDF with one page per string, each line of it drawn as real text; an empty string gives a page
    without any text, as a scanned page is before it is read."""
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
    return bytes(pdf.output())


def leftovers(settings: HarnessSettings, stack: StackSettings) -> list[str]:
    """List the test uploads still stored, as "course/upload id"; read through the read-only role."""
    with CorpusReader(settings, stack) as reader:
        return [f"{course_id}/{upload_id}" for course_id, upload_id, _learner in reader.uploads_named(PREFIX)]


def remove_all(settings: HarnessSettings, stack: StackSettings) -> int:
    """Remove every learner that owns a test upload, through the app's admin endpoint, and return how many uploads
    went with them. A refused removal is an error, so leftover test data never stays unnoticed."""
    with CorpusReader(settings, stack) as reader:
        found = reader.uploads_named(PREFIX)
    owners = sorted({learner_id for _course, _upload, learner_id in found})
    headers = {ADMIN_KEY_HEADER: stack.admin_api_key.get_secret_value()}
    # Proxy variables from the environment must not silently reroute requests to the system under test.
    with httpx2.Client(
        base_url=str(settings.sut_base_url), timeout=settings.request_timeout_s, trust_env=False
    ) as client:
        for learner_id in owners:
            response = client.delete(f"{LEARNERS_PATH}/{learner_id}", headers=headers)
            if response.status_code != 204:
                raise RuntimeError(f"removing learner {learner_id} answered {response.status_code}")
    return len(found)
