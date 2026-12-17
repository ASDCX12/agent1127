import subprocess
import sys
from pathlib import Path

import pytest

from evals.corpus import write_pdf
from paper_agent.pdfs import PageText, read_pages
from paper_agent.search import search_pages


def test_read_pages_keeps_file_order_and_blank_page_numbers(tmp_path: Path) -> None:
    write_pdf(tmp_path / "B.PDF", [["Another paper"]])
    write_pdf(tmp_path / "a.pdf", [["Introduction"], [], ["Results"]])
    (tmp_path / "notes.txt").write_text("Local notes", encoding="utf-8")

    pages = list(read_pages(tmp_path))

    assert [(page.source.name, page.page_number, page.text.strip()) for page in pages] == [
        ("a.pdf", 1, "Introduction"),
        ("a.pdf", 2, ""),
        ("a.pdf", 3, "Results"),
        ("B.PDF", 1, "Another paper"),
    ]


def test_extract_command_labels_the_original_pdf_pages(tmp_path: Path) -> None:
    paper = tmp_path / "paper.pdf"
    write_pdf(paper, [[], ["Results"]])

    result = subprocess.run(
        [sys.executable, "-m", "paper_agent", "extract", str(paper)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "[paper.pdf | PDF page 1]\n(No extractable text)" in result.stdout
    assert "[paper.pdf | PDF page 2]\nResults" in result.stdout


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("EXTERNAL validation", "[paper.pdf | PDF page 2]\nWe ran an external validation."),
        ("missing phrase", "No matches found."),
    ],
)
def test_search_command_returns_a_snippet_or_reports_no_match(
    tmp_path: Path, query: str, expected: str
) -> None:
    write_pdf(tmp_path / "paper.pdf", [["Overview"], ["We ran an external", "validation."]])

    result = subprocess.run(
        [sys.executable, "-m", "paper_agent", "search", str(tmp_path), query],
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == expected


def test_search_keeps_the_phrase_inside_a_bounded_snippet() -> None:
    page = PageText(Path("paper.pdf"), 4, f"{'before ' * 40}基于 C++ 的方法 {'after ' * 40}")

    hit, = search_pages([page], "C++ 的方法")

    assert hit.source == page.source
    assert hit.page_number == 4
    assert "基于 C++ 的方法" in hit.snippet
    assert hit.snippet.startswith("...") and hit.snippet.endswith("...")
    assert len(hit.snippet) < len(page.text)


def test_search_rejects_a_blank_phrase() -> None:
    with pytest.raises(ValueError, match="non-empty search phrase"):
        list(search_pages([], " \t"))
