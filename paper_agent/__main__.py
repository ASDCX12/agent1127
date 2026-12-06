import argparse
import logging
import os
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
    ask = commands.add_parser("ask", help="Ask the model a question about the papers.")
    ask.add_argument("source", type=Path, help="A PDF file or a directory of PDFs.")
    ask.add_argument("question", help="The research question to answer.")
    ask.add_argument("--model", help="Override the default OpenAI model.")
    ask.add_argument("--trace", action="store_true", help="Show tool calls and results on stderr.")
    args = parser.parse_args()

    try:
        pages = read_pages(args.source)
        if args.command == "extract":
            for page in list(pages):
                print(f"[{page.source.name} | PDF page {page.page_number}]")
                print(page.text.strip() or "(No extractable text)", end="\n\n")
        elif args.command == "search":
            hits = list(search_pages(pages, args.query))
            if not hits:
                print("No matches found.")
            for hit in hits:
                print(f"[{hit.source.name} | PDF page {hit.page_number}]")
                print(hit.snippet, end="\n\n")
        else:
            if not os.environ.get("OPENAI_API_KEY", "").strip():
                parser.error("Set OPENAI_API_KEY before using the ask command.")

            from openai import OpenAI, OpenAIError

            from .agent import DEFAULT_MODEL, ask_question

            if args.trace:
                logging.basicConfig(format="%(message)s")
                logging.getLogger("paper_agent.agent").setLevel(logging.INFO)

            paper_pages = list(pages)
            try:
                with OpenAI(timeout=30.0) as client:
                    print(ask_question(client, args.model or DEFAULT_MODEL, paper_pages, args.question))
            except OpenAIError as error:
                parser.error(f"OpenAI API request failed ({type(error).__name__}).")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
