from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class PageText:
    source: Path
    page_number: int
    text: str


def read_pages(source: Path) -> Iterator[PageText]:
    """Read a PDF or the PDFs directly inside a directory in page order."""
    for path in _pdf_paths(source):
        try:
            with path.open("rb") as stream:
                reader = PdfReader(stream)
                for page_number, page in enumerate(reader.pages, start=1):
                    yield PageText(path, page_number, page.extract_text())
        except PdfReadError as error:
            raise ValueError(f"Could not read {path}: {error}") from error


def _pdf_paths(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.casefold() == ".pdf":
        return [source]

    if source.is_dir():
        paths = [
            path for path in source.iterdir()
            if path.suffix.casefold() == ".pdf" and path.is_file()
        ]
        if not paths:
            raise ValueError(f"No PDF files found in {source}")
        return sorted(paths, key=lambda path: (path.name.casefold(), path.name))

    raise ValueError(f"Expected a PDF file or directory: {source}")
