"""Compares pypdf and pdfplumber on the two sample PDFs, on both fidelity and speed.

Two libraries were chosen rather than one, because the whole point of this lab is that "a PDF
parsing library" is not a single decision - different libraries make different tradeoffs between
extraction accuracy, table handling, and raw speed, and a RAG ingestion pipeline that commits to
only one without measuring both can end up blind to data it is silently failing to extract.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

HERE = Path(__file__).parent


@dataclass(frozen=True)
class ExtractionResult:
    library: str
    pdf_name: str
    text: str
    seconds: float

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def looks_empty(self) -> bool:
        return not self.text.strip()


def extract_with_pypdf(path: Path) -> ExtractionResult:
    start = time.perf_counter()
    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return ExtractionResult("pypdf", path.name, text, time.perf_counter() - start)


def extract_with_pdfplumber(path: Path) -> ExtractionResult:
    start = time.perf_counter()
    with pdfplumber.open(str(path)) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    return ExtractionResult("pdfplumber", path.name, text, time.perf_counter() - start)


def compare(pdf_paths: list[Path]) -> list[ExtractionResult]:
    results = []
    for path in pdf_paths:
        results.append(extract_with_pypdf(path))
        results.append(extract_with_pdfplumber(path))
    return results


def format_comparison(results: list[ExtractionResult]) -> str:
    lines = [
        "| pdf | library | chars extracted | looks empty | time (ms) |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.pdf_name} | {r.library} | {r.char_count} | {r.looks_empty} | {r.seconds * 1000:.2f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    from make_sample_pdfs import make_scanned_like_pdf, make_text_pdf

    text_pdf = HERE / "sample_text.pdf"
    scanned_pdf = HERE / "sample_scanned.pdf"
    make_text_pdf(text_pdf)
    make_scanned_like_pdf(scanned_pdf)

    results = compare([text_pdf, scanned_pdf])
    print(format_comparison(results))
    print()
    print("Extracted text from sample_text.pdf via pypdf:")
    print("-" * 60)
    print(
        next(
            r
            for r in results
            if r.library == "pypdf" and r.pdf_name == "sample_text.pdf"
        ).text
    )
