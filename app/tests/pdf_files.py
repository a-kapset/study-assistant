"""PDF files made in memory for tests: each page holds the given lines as a real text layer, or nothing at all."""

import ctypes
import io
from collections.abc import Sequence

import pikepdf
import pypdfium2
import pypdfium2.raw as pdfium_c

_PAGE_WIDTH = 595
_PAGE_HEIGHT = 842
_FONT_SIZE = 11
_LINE_HEIGHT = 16
_LEFT = 50
_TOP = 780


def pdf_bytes(pages: Sequence[str]) -> bytes:
    """Return a PDF with one page per string; a page's lines are drawn top down as text, an empty string gives a
    page without a text layer, as a scanned page has."""
    pdf = pypdfium2.PdfDocument.new()
    try:
        font = pdfium_c.FPDFText_LoadStandardFont(pdf, b"Helvetica")
        for text in pages:
            page = pdf.new_page(_PAGE_WIDTH, _PAGE_HEIGHT)
            for number, line in enumerate(text.split("\n") if text else []):
                _draw_line(pdf, page, font, line, _TOP - number * _LINE_HEIGHT)
            pdfium_c.FPDFPage_GenerateContent(page)
            page.close()
        buffer = io.BytesIO()
        pdf.save(buffer)
    finally:
        pdf.close()
    return buffer.getvalue()


def _draw_line(pdf: pypdfium2.PdfDocument, page: pypdfium2.PdfPage, font: object, line: str, height: int) -> None:
    """Put one line of text on the page at ``height`` points from the bottom."""
    text_object = pdfium_c.FPDFPageObj_CreateTextObj(pdf, font, _FONT_SIZE)
    # The engine takes UTF-16LE text that ends with a zero character.
    encoded = (line + "\x00").encode("utf-16-le")
    characters = (ctypes.c_ushort * (len(encoded) // 2)).from_buffer_copy(encoded)
    pdfium_c.FPDFText_SetText(text_object, characters)
    pdfium_c.FPDFPageObj_Transform(text_object, 1, 0, 0, 1, _LEFT, height)
    pdfium_c.FPDFPage_InsertObject(page, text_object)


def encrypted_pdf_bytes(pages: Sequence[str], password: str = "secret") -> bytes:
    """Return the PDF of ``pages`` locked with a password that is needed to open it, as a protected file is."""
    with pikepdf.open(io.BytesIO(pdf_bytes(pages))) as pdf:
        buffer = io.BytesIO()
        pdf.save(buffer, encryption=pikepdf.Encryption(user=password, owner=password))
    return buffer.getvalue()
