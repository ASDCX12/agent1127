import argparse
from pathlib import Path

from .pdfs import read_pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Read local research papers.")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="Print text for each PDF page.")
    extract.add_argument("source", type=Path, help="A PDF file or a directory of PDFs.")
    args = parser.parse_args()

    try:
        pages = list(read_pages(args.source))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    for page in pages:
        print(f"[{page.source.name} | PDF page {page.page_number}]")
        print(page.text.strip() or "(No extractable text)", end="\n\n")


if __name__ == "__main__":
    main()
