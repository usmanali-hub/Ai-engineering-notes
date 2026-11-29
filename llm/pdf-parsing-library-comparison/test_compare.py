from pathlib import Path

from compare import (
    compare,
    extract_with_pdfplumber,
    extract_with_pypdf,
    format_comparison,
)
from make_sample_pdfs import make_scanned_like_pdf, make_text_pdf


def _sample_pdfs(tmp_path: Path) -> tuple[Path, Path]:
    text_pdf = tmp_path / "sample_text.pdf"
    scanned_pdf = tmp_path / "sample_scanned.pdf"
    make_text_pdf(text_pdf)
    make_scanned_like_pdf(scanned_pdf)
    return text_pdf, scanned_pdf


def test_both_libraries_extract_the_paragraph_from_the_text_pdf(tmp_path: Path):
    text_pdf, _ = _sample_pdfs(tmp_path)
    for extractor in (extract_with_pypdf, extract_with_pdfplumber):
        result = extractor(text_pdf)
        assert "Quarterly retrieval benchmark" in result.text
        assert not result.looks_empty


def test_both_libraries_find_nothing_in_the_scanned_like_pdf(tmp_path: Path):
    _, scanned_pdf = _sample_pdfs(tmp_path)
    for extractor in (extract_with_pypdf, extract_with_pdfplumber):
        result = extractor(scanned_pdf)
        assert result.looks_empty
        assert result.char_count == 0


def test_compare_runs_both_libraries_against_every_given_pdf(tmp_path: Path):
    text_pdf, scanned_pdf = _sample_pdfs(tmp_path)
    results = compare([text_pdf, scanned_pdf])
    pairs = {(r.pdf_name, r.library) for r in results}
    assert pairs == {
        ("sample_text.pdf", "pypdf"),
        ("sample_text.pdf", "pdfplumber"),
        ("sample_scanned.pdf", "pypdf"),
        ("sample_scanned.pdf", "pdfplumber"),
    }


def test_elapsed_time_is_recorded_and_non_negative(tmp_path: Path):
    text_pdf, _ = _sample_pdfs(tmp_path)
    result = extract_with_pypdf(text_pdf)
    assert result.seconds >= 0.0


def test_format_comparison_produces_a_markdown_table_with_one_row_per_result(
    tmp_path: Path,
):
    text_pdf, _ = _sample_pdfs(tmp_path)
    results = compare([text_pdf])
    table = format_comparison(results)
    lines = table.splitlines()
    assert lines[0].startswith("| pdf | library |")
    assert len(lines) == 2 + len(results)  # header + separator + one row per result
