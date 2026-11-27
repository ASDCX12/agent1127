import argparse
from pathlib import Path

from .pdfs import read_pages
from .search import search_pages


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m paper_agent", description="Read and search local research papers."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="Print text for each PDF page.")
    extract.add_argument("source", type=Path, help="A PDF file or a directory of PDFs.")
    search = commands.add_parser("search", help="Find a phrase and show its context.")
    search.add_argument("source", type=Path, help="A PDF file or a directory of PDFs.")
    search.add_argument("query", help="The phrase to find.")
    args = parser.parse_args()

    try:
        pages = read_pages(args.source)
        if args.command == "extract":
            for page in list(pages):
                print(f"[{page.source.name} | PDF page {page.page_number}]")
                print(page.text.strip() or "(No extractable text)", end="\n\n")
        else:
            hits = list(search_pages(pages, args.query))
            if not hits:
                print("No matches found.")
            for hit in hits:
                print(f"[{hit.source.name} | PDF page {hit.page_number}]")
                print(hit.snippet, end="\n\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
