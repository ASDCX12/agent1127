import argparse
import os
import re
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from openai import OpenAI, OpenAIError

from paper_agent.agent import DEFAULT_MODEL, INSUFFICIENT_EVIDENCE, PaperAnswer, answer_question
from paper_agent.pdfs import read_pages

from .cases import CASES, Case
from .corpus import write_corpus
from .replay import replay_client


def grade(case: Case, result: PaperAnswer) -> tuple[bool, bool, bool]:
    if not case.evidence:
        return result.answer == INSUFFICIENT_EVIDENCE, not result.citations, not result.citations

    answer = " ".join(result.answer.casefold().split())
    answer_ok = all(
        re.search(rf"(?<!\w){re.escape(term.casefold())}(?!\w)", answer)
        for term in case.answer_terms
    )
    expected_pages = {(cite.file, cite.page_number) for cite in case.evidence}
    cited_pages = {(cite.file, cite.page_number) for cite in result.citations}
    quotes_ok = all(
        any(
            actual.file == expected.file
            and actual.page_number == expected.page_number
            and expected.quote in actual.quote
            for actual in result.citations
        )
        for expected in case.evidence
    )
    return answer_ok, cited_pages == expected_pages, quotes_ok


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals", description="Evaluate the paper agent on ten fixed questions."
    )
    parser.add_argument("--live", action="store_true", help="Use the live OpenAI API.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Select the OpenAI model.")
    args = parser.parse_args()
    if args.live and not os.environ.get("OPENAI_API_KEY", "").strip():
        parser.error("Set OPENAI_API_KEY before running the live evaluation.")

    mode = f"live ({args.model})" if args.live else "scripted offline replay"
    print(f"Evaluation mode: {mode}")
    passed = 0
    totals = [0, 0, 0]
    live_context = OpenAI(timeout=30.0) if args.live else nullcontext()
    with live_context as live_client, TemporaryDirectory() as temporary:
        directory = Path(temporary)
        write_corpus(directory)
        pages = list(read_pages(directory))
        for case in CASES:
            client_context = (
                nullcontext(live_client) if live_client else replay_client(case, args.model)
            )
            try:
                with client_context as client:
                    result = answer_question(client, args.model, pages, case.question)
                scores = grade(case, result)
                labels = ("answer", "pages", "quotes")
                details = ", ".join(
                    f"{label}={'ok' if score else 'fail'}" for label, score in zip(labels, scores)
                )
            except OpenAIError as error:
                scores = (False, False, False)
                details = type(error).__name__
            except ValueError as error:
                scores = (False, False, False)
                details = str(error)
            success = all(scores)
            passed += success
            for index, score in enumerate(scores):
                totals[index] += score
            print(f"{'PASS' if success else 'FAIL'} {case.name} ({details})")

    total_cases = len(CASES)
    print(f"Passed {passed}/{total_cases}")
    print(
        f"Answer {totals[0]}/{total_cases} | pages {totals[1]}/{total_cases} "
        f"| quotes {totals[2]}/{total_cases}"
    )
    return int(passed != total_cases)


if __name__ == "__main__":
    raise SystemExit(main())
