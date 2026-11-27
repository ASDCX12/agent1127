import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .pdfs import PageText

SNIPPET_CONTEXT_CHARS = 75


@dataclass(frozen=True)
class SearchHit:
    source: Path
    page_number: int
    snippet: str


def search_pages(pages: Iterable[PageText], query: str) -> Iterator[SearchHit]:
    """Yield a snippet around the first literal phrase match on each page."""
    phrase = " ".join(query.split())
    if not phrase:
        raise ValueError("Enter a non-empty search phrase.")

    pattern = re.compile(re.escape(phrase), re.IGNORECASE)
    for page in pages:
        text = " ".join(page.text.split())
        match = pattern.search(text)
        if match is None:
            continue

        start = max(0, match.start() - SNIPPET_CONTEXT_CHARS)
        end = min(len(text), match.end() + SNIPPET_CONTEXT_CHARS)
        snippet = text[start:end].strip()
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet += "..."
        yield SearchHit(page.source, page.page_number, snippet)
