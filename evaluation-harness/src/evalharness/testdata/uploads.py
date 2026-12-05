"""Files that learners registered by the harness upload into a course of the system under test.

An upload is made the way a learner makes it: through the app's upload endpoint, with the learner's key. The file
name always starts with the test data prefix, so every such upload can be found in the app's database. Removal
goes through the app too: the learner that owns a leftover upload is removed with the admin key, and the app
deletes the learner's uploads with it. Nothing is written to or deleted from the database directly.
"""

import io
from collections.abc import Sequence

import httpx2
import pypdfium2
from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFont

from evalharness.corpus_db import CorpusReader
from evalharness.exam_client import ADMIN_KEY_HEADER, LEARNERS_PATH
from evalharness.settings import HarnessSettings, StackSettings
from evalharness.testdata import PREFIX, name

# The file name of every test upload; the prefix is what the cleanup finds it by.
FILE_NAME = name("notes.pdf")
PDF_CONTENT_TYPE = "application/pdf"
# A scanned page as a picture: an A4 page at 200 dots per inch, with letters about 13 points high, as an office
# scanner makes it. Clean black on white, so OCR reads it well; how OCR copes with poor scans is not tested here.
_SCAN_SIZE_PX = (1654, 2339)
_SCAN_FONT_PX = 36
_SCAN_LEFT_PX, _SCAN_TOP_PX, _SCAN_LINE_PX = 150, 150, 60
_SCAN_DPI = 200
# PDF sizes are in points, 72 to the inch.
_POINTS_PER_INCH = 72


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


def scan_pdf(pages: Sequence[str]) -> bytes:
    """Return a PDF with one page per string, each page only a picture of its lines and without any text layer, as
    a scanned document is; an empty string gives a blank page, which OCR can read nothing on."""
    font = ImageFont.load_default(size=_SCAN_FONT_PX)
    pdf = FPDF(format="A4")
    for text in pages:
        image = Image.new("L", _SCAN_SIZE_PX, color=255)
        draw = ImageDraw.Draw(image)
        for number, line in enumerate(text.split("\n") if text else []):
            draw.text((_SCAN_LEFT_PX, _SCAN_TOP_PX + number * _SCAN_LINE_PX), line, fill=0, font=font)
        pdf.add_page()
        pdf.image(image, x=0, y=0, w=pdf.w, h=pdf.h)
    return bytes(pdf.output())


def scan_misfit(text: str) -> str | None:
    """Say why ``text`` does not fit on one page of ``scan_pdf``, or return None when it fits.

    ``scan_pdf`` draws every line as it is and never wraps it: a line wider than the picture, or more lines than
    the page holds, would be cut off in the scan while the text PDF keeps it, and the cut text would be counted as
    an error of OCR.
    """
    font = ImageFont.load_default(size=_SCAN_FONT_PX)
    width, height = _SCAN_SIZE_PX
    lines = text.split("\n")
    room = (height - 2 * _SCAN_TOP_PX) // _SCAN_LINE_PX
    if len(lines) > room:
        return f"{len(lines)} lines, a scanned page holds {room}"
    for line in lines:
        if font.getlength(line) > width - 2 * _SCAN_LEFT_PX:
            return f"the line {line!r} is wider than a scanned page"
    return None


def pdf_pages(source: bytes, pages: Sequence[int]) -> bytes:
    """Return a PDF made of the given pages of ``source`` (numbered from 1), in that order, as they are: a page
    with a text layer keeps it."""
    original = pypdfium2.PdfDocument(source)
    copy = pypdfium2.PdfDocument.new()
    copy.import_pages(original, pages=[page - 1 for page in pages])
    out = io.BytesIO()
    copy.save(out)
    return out.getvalue()


def rendered_scan(source: bytes, pages: Sequence[int]) -> bytes:
    """Return a scan of the given pages of ``source`` (numbered from 1): every page drawn into a grey picture at
    the resolution of ``scan_pdf`` and put on a page of the same size, without any text layer."""
    original = pypdfium2.PdfDocument(source)
    pdf = FPDF(unit="pt")
    for number in pages:
        page = original[number - 1]
        width, height = page.get_size()
        image = page.render(scale=_SCAN_DPI / _POINTS_PER_INCH, grayscale=True).to_pil()
        pdf.add_page(format=(width, height))
        pdf.image(image, x=0, y=0, w=width, h=height)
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
