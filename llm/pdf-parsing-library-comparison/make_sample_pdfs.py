"""Builds the two sample PDFs this lab compares extraction on. Kept separate from the comparison
itself so the fixtures are reproducible and inspectable on their own, and so the comparison script
never has to care how a PDF is produced, only how one is read back.
"""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfWriter
from reportlab.lib.pagesizes import LETTER  # type: ignore[import-untyped]
from reportlab.pdfgen import canvas  # type: ignore[import-untyped]

HERE = Path(__file__).parent


def make_text_pdf(path: Path) -> None:
    """A normal, text-layer PDF: a paragraph plus a simple table, as most generated reports are."""
    c = canvas.Canvas(str(path), pagesize=LETTER)
    c.setFont("Helvetica", 11)
    lines = [
        "Quarterly retrieval benchmark",
        "",
        "This report summarises retrieval latency across three corpus sizes, measured in-process",
        "with no network calls. Figures are medians over 50 labelled questions.",
        "",
        "chunks     mode      p50 (ms)",
        "40         bm25      0.10",
        "400        hybrid    0.87",
        "4000       dense     3.33",
    ]
    y = 750
    for line in lines:
        c.drawString(72, y, line)
        y -= 16
    c.showPage()
    c.save()


def make_scanned_like_pdf(path: Path) -> None:
    """A PDF with no text layer at all: an empty page, standing in for a scanned image.

    A real scanned PDF embeds a raster image of a page with no selectable text; reportlab can't
    easily rasterise text into an image without extra dependencies, so this fixture instead
    models the property that actually matters for this comparison - a page a text extractor finds
    nothing in - by writing a page with no text operations on it at all.
    """
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as f:
        writer.write(f)


if __name__ == "__main__":
    make_text_pdf(HERE / "sample_text.pdf")
    make_scanned_like_pdf(HERE / "sample_scanned.pdf")
    print("wrote sample_text.pdf and sample_scanned.pdf")
