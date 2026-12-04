"""The OCR tool as the app runs it: what it is asked to do and how each way it can fail becomes one typed error.

The child process is replaced here, so these tests need no Tesseract; reading a real scan with the real tool is
checked on the running stack, whose image has Tesseract.
"""

import subprocess
import sys
from collections.abc import Sequence

import pytest

from study_assistant.uploads.ocr import OcrmypdfReader, OcrUnavailableError

# A program that exists on every machine the tests run on, standing in for Tesseract where it only has to be found.
FOUND = sys.executable


class FakeRun:
    """Stands in for ``subprocess.run``: records each command and answers with an exit code or a time-out."""

    def __init__(self, returncode: int = 0, *, times_out: bool = False) -> None:
        """Keep the answer every run gets."""
        self.returncode = returncode
        self.times_out = times_out
        self.commands: list[Sequence[str]] = []
        self.timeouts: list[float] = []

    def __call__(self, command: Sequence[str], **kwargs: float | bool) -> subprocess.CompletedProcess[bytes]:
        """Record the command and its time limit, then time out or return the exit code."""
        self.commands.append(command)
        self.timeouts.append(kwargs["timeout"])
        if self.times_out:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, self.returncode, b"", b"")


@pytest.mark.covers("US-023", "AC-12")
def test_a_missing_tesseract_is_an_ocr_error_before_anything_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configures a Tesseract program name that exists nowhere and asks for one page.

    Expects ``OcrUnavailableError`` naming the program, and no child process started. Catches an image without
    Tesseract whose failure would surface as a vague error of OCRmyPDF, or as pages that silently gave no text.
    """
    run = FakeRun()
    monkeypatch.setattr(subprocess, "run", run)
    reader = OcrmypdfReader(["eng"], page_timeout_s=10, tesseract="no-such-ocr-program")

    with pytest.raises(OcrUnavailableError, match="no-such-ocr-program"):
        reader.read_pages(b"%PDF-", [1])

    assert run.commands == [], f"a child process was started although Tesseract is missing: {run.commands}"


@pytest.mark.covers("US-023", "AC-12")
def test_a_failed_ocr_run_is_an_ocr_error_naming_its_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lets the OCR child process end with OCRmyPDF's exit code 3, "a dependency is missing", as when a language's
    data is not installed.

    Expects ``OcrUnavailableError`` whose message names the code and its meaning. Catches a failed run whose missing
    output file would be read as an empty PDF, or a failure reported without the reason an operator needs.
    """
    monkeypatch.setattr(subprocess, "run", FakeRun(returncode=3))
    reader = OcrmypdfReader(["deu"], page_timeout_s=10, tesseract=FOUND)

    with pytest.raises(OcrUnavailableError, match=r"exit code 3 \(missing_dependency\)"):
        reader.read_pages(b"%PDF-", [1])


@pytest.mark.covers("US-023", "AC-12")
def test_an_ocr_run_past_its_time_limit_is_an_ocr_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lets the OCR child process run past its limit for three pages with ten seconds each.

    Expects ``OcrUnavailableError`` and a limit of the three pages' time plus one minute for the whole file. Catches
    a hung OCR run that holds a worker thread for ever, and a limit that does not grow with the number of pages, so
    long scans would always fail.
    """
    run = FakeRun(times_out=True)
    monkeypatch.setattr(subprocess, "run", run)
    reader = OcrmypdfReader(["eng"], page_timeout_s=10, tesseract=FOUND)

    with pytest.raises(OcrUnavailableError, match="did not finish"):
        reader.read_pages(b"%PDF-", [1, 4, 5])

    assert run.timeouts == [90.0], f"the whole run had the limit {run.timeouts}, expected 3 x 10 s + 60 s"


@pytest.mark.covers("US-023", "AC-10")
def test_ocr_is_asked_for_the_chosen_pages_only_and_reads_them_whatever_text_they_had(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Asks for pages 2 and 5 of a file with the page limit of 30 seconds and two languages.

    Expects one OCRmyPDF command with exactly those pages, the mode that reads a page even when it carries stray
    text, the page time limit and both languages. Catches the whole file sent to OCR, a page with a few stray
    characters skipped by OCRmyPDF and so never read, and a time limit or language setting that is not passed on.
    """
    run = FakeRun(returncode=1)
    monkeypatch.setattr(subprocess, "run", run)
    reader = OcrmypdfReader(["eng", "deu"], page_timeout_s=30, tesseract=FOUND)

    with pytest.raises(OcrUnavailableError):
        reader.read_pages(b"%PDF-", [2, 5])

    command = list(run.commands[0])
    options = {
        name: command[command.index(name) + 1] for name in ("--pages", "--mode", "--tesseract-timeout", "--language")
    }
    expected = {"--pages": "2,5", "--mode": "force", "--tesseract-timeout": "30", "--language": "eng+deu"}
    assert options == expected, f"OCRmyPDF was called with {options}"
