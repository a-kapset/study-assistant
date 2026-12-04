"""Reading pages that have no text layer, such as scanned pages, with OCR.

The OCR tool is OCRmyPDF with Tesseract. It runs as a child process for each file: OCRmyPDF keeps settings in
the Python process it runs in, and a Tesseract that hangs or crashes then takes only that child down, never the
server. Only the pages the app names are read; the other pages keep the text layer they have.

Tesseract gives up on a page that takes longer than the page time limit and leaves the page without text, saying so
only in its log. The caller therefore checks every page it sent and lists those that still have no text.
"""

import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from functools import cached_property
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

from ocrmypdf.exceptions import ExitCode

# Time a file takes in OCRmyPDF besides Tesseract: rendering the pages to images and writing the result.
_FILE_OVERHEAD_S = 60.0


class OcrUnavailableError(Exception):
    """The OCR tool cannot read a file at all: it is missing, it failed or it did not finish in time."""


class PageReader(Protocol):
    """Reads chosen pages of a PDF with OCR."""

    @property
    def engine(self) -> str:
        """The OCR tool and its version, as stored with every document it read."""
        ...

    def available(self) -> bool:
        """Say whether the OCR tool is installed, without reading anything."""
        ...

    def read_pages(self, data: bytes, pages: Sequence[int]) -> bytes:
        """Return the PDF ``data`` with a text layer made by OCR on ``pages`` (numbered from 1); other pages are
        left as they are. A page OCR cannot read comes back without text. Raise ``OcrUnavailableError`` when the
        tool cannot read the file at all."""
        ...


class OcrmypdfReader:
    """OCRmyPDF with Tesseract in a child process, with a time limit for each page and one for the whole file."""

    def __init__(self, languages: Sequence[str], page_timeout_s: float, tesseract: str = "tesseract") -> None:
        """Keep the Tesseract languages, the time limit of one page and the name of the Tesseract program; nothing
        is started yet."""
        self._languages = tuple(languages)
        self._page_timeout_s = page_timeout_s
        self._tesseract = tesseract

    def available(self) -> bool:
        """Say whether the Tesseract program can be found; OCRmyPDF itself is a dependency of the app."""
        return shutil.which(self._tesseract) is not None

    @cached_property
    def engine(self) -> str:
        """Name OCRmyPDF and Tesseract with their versions, e.g. "ocrmypdf 17.14.2, tesseract 5.5.0"; Tesseract
        is asked once, on the first use."""
        try:
            answer = subprocess.run(
                [self._tesseract, "--version"], capture_output=True, text=True, timeout=30, check=True
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise OcrUnavailableError(f"Tesseract did not report its version: {type(exc).__name__}") from exc
        first_line = (answer.stdout or answer.stderr).splitlines()[0].strip()
        return f"ocrmypdf {version('ocrmypdf')}, {first_line}"

    def read_pages(self, data: bytes, pages: Sequence[int]) -> bytes:
        """Run OCRmyPDF on ``pages`` of ``data`` and return the PDF it wrote.

        The chosen pages are rendered to images and read whatever text they had, so a page with only stray
        characters is read too. A missing Tesseract, any exit code but success, or a run that outlasts the limit
        of the whole file raises ``OcrUnavailableError``; the message names the reason, never text of the file.
        """
        if not self.available():
            raise OcrUnavailableError(f"the OCR program '{self._tesseract}' is not installed")
        with tempfile.TemporaryDirectory(prefix="ocr-") as folder:
            source, result = Path(folder) / "in.pdf", Path(folder) / "out.pdf"
            source.write_bytes(data)
            command = [
                sys.executable,
                "-m",
                "ocrmypdf",
                "--mode",
                "force",
                "--pages",
                ",".join(str(page) for page in pages),
                "--language",
                "+".join(self._languages),
                "--tesseract-timeout",
                f"{self._page_timeout_s:g}",
                # Plain PDF output needs no Ghostscript; the file is only read back for its text, so it is not
                # optimised either.
                "--output-type",
                "pdf",
                "--optimize",
                "0",
                "--quiet",
                str(source),
                str(result),
            ]
            limit = self._page_timeout_s * len(pages) + _FILE_OVERHEAD_S
            try:
                done = subprocess.run(command, capture_output=True, timeout=limit, check=False)
            except subprocess.TimeoutExpired as exc:
                raise OcrUnavailableError(f"OCR did not finish within {limit:.0f} seconds") from exc
            if done.returncode != ExitCode.ok:
                raise OcrUnavailableError(
                    f"OCR stopped with exit code {done.returncode} ({_exit_name(done.returncode)})"
                )
            return result.read_bytes()


def _exit_name(code: int) -> str:
    """Name an OCRmyPDF exit code, e.g. "missing_dependency"; an unknown one is "unknown"."""
    try:
        return ExitCode(code).name
    except ValueError:
        return "unknown"
