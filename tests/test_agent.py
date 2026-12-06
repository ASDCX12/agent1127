import json
from pathlib import Path

import httpx
from openai import OpenAI

from paper_agent.agent import DEFAULT_MODEL, INSUFFICIENT_EVIDENCE, MAX_TOOL_CALLS, ask_question
from paper_agent.pdfs import PageText


def mock_responses(responses: list[list[dict]], requests: list[dict]) -> OpenAI:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        output = responses[len(requests)]
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": f"resp_{len(requests)}",
            "object": "response",
            "created_at": 0,
            "model": DEFAULT_MODEL,
            "status": "completed",
            "output": output,
        })

    return OpenAI(
        api_key="test-key",
        base_url="https://example.test/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )


def tool_call(name: str, call_id: str, arguments: dict) -> dict:
    return {
        "type": "function_call",
        "name": name,
        "call_id": call_id,
        "arguments": json.dumps(arguments),
        "status": "completed",
    }


def answer_message(text: str) -> dict:
    return {
        "type": "message",
        "id": "msg_answer",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def test_ask_searches_then_reads_the_full_page_before_answering() -> None:
    page_text = "We ran an external validation.\n" + "Study details. " * 20 + "We used Sample B."
    pages = [PageText(Path("paper.pdf"), 2, page_text)]
    answer = 'The study used Sample B [paper.pdf, PDF p. 2]. "We used Sample B."'
    requests = []
    responses = [
        [tool_call("search_papers", "call_search", {"query": "external validation"})],
        [tool_call("read_page", "call_read", {"file": "paper.pdf", "page_number": 2})],
        [answer_message(answer)],
    ]
    with mock_responses(responses, requests) as client:
        assert ask_question(client, DEFAULT_MODEL, pages, "Did they validate externally?") == answer

    assert requests[0]["tool_choice"]["name"] == "search_papers"
    assert requests[0]["store"] is False
    output = requests[1]["input"][-1]
    assert output["type"] == "function_call_output"
    assert output["call_id"] == "call_search"
    hit, = json.loads(output["output"])["hits"]
    assert hit["file"] == "paper.pdf" and hit["page_number"] == 2
    assert "external validation" in hit["snippet"]
    assert "Sample B" not in hit["snippet"]
    assert [tool["name"] for tool in requests[1]["tools"]] == ["search_papers", "read_page"]
    assert requests[1]["tool_choice"] == "required"

    output = requests[2]["input"][-1]
    assert output["type"] == "function_call_output"
    assert output["call_id"] == "call_read"
    assert json.loads(output["output"]) == {"file": "paper.pdf", "page_number": 2, "text": page_text}
    assert requests[2]["tool_choice"] == "auto"
    assert all(request["parallel_tool_calls"] is False for request in requests)


def test_ask_retries_after_a_search_without_matches() -> None:
    pages = [PageText(Path("paper.pdf"), 2, "We ran an external validation.")]
    answer = "The study ran an external validation [paper.pdf, PDF p. 2]."
    requests = []
    responses = [
        [tool_call("search_papers", "call_miss", {"query": "cross-dataset check"})],
        [tool_call("search_papers", "call_hit", {"query": "external validation"})],
        [tool_call("read_page", "call_read", {"file": "paper.pdf", "page_number": 2})],
        [answer_message(answer)],
    ]
    with mock_responses(responses, requests) as client:
        assert ask_question(client, DEFAULT_MODEL, pages, "Did they validate externally?") == answer

    assert json.loads(requests[1]["input"][-1]["output"]) == {"hits": []}


def test_ask_requires_a_successful_page_read_to_answer() -> None:
    pages = [PageText(Path("paper.pdf"), 2, "We ran an external validation.")]
    requests = []
    responses = [
        [tool_call("search_papers", "call_search", {"query": "external validation"})],
        [tool_call("read_page", "call_read", {"file": "other.pdf", "page_number": 2})],
        [answer_message("An unsupported answer.")],
    ]
    with mock_responses(responses, requests) as client:
        assert ask_question(client, DEFAULT_MODEL, pages, "Did they validate externally?") == INSUFFICIENT_EVIDENCE

    assert json.loads(requests[2]["input"][-1]["output"]) == {
        "error": "Page not found in the supplied papers.",
    }


def test_ask_stops_at_the_tool_limit_without_evidence() -> None:
    pages = [PageText(Path("paper.pdf"), 2, "We ran an external validation.")]
    requests = []
    responses = [
        [tool_call("search_papers", f"call_{index}", {"query": "unmatched phrase"})]
        for index in range(MAX_TOOL_CALLS)
    ]
    with mock_responses(responses, requests) as client:
        assert ask_question(client, DEFAULT_MODEL, pages, "Which sample was used?") == INSUFFICIENT_EVIDENCE

    assert len(requests) == MAX_TOOL_CALLS
    repeated = json.loads(requests[2]["input"][-1]["output"])
    assert repeated == {"error": "This phrase was already searched. Choose a different phrase."}


def test_ask_synthesizes_with_no_tools_at_the_limit_when_evidence_is_available() -> None:
    pages = [PageText(Path("paper.pdf"), 2, "We ran an external validation.")]
    answer = "The study ran an external validation [paper.pdf, PDF p. 2]."
    requests = []
    responses = [
        [tool_call("search_papers", "call_search", {"query": "external validation"})],
        [tool_call("read_page", "call_read", {"file": "paper.pdf", "page_number": 2})],
    ]
    responses.extend(
        [tool_call("search_papers", f"call_more_{index}", {"query": f"sample {index}"})]
        for index in range(MAX_TOOL_CALLS - 2)
    )
    responses.append([answer_message(answer)])
    with mock_responses(responses, requests) as client:
        assert ask_question(client, DEFAULT_MODEL, pages, "Did they validate externally?") == answer

    assert len(requests) == MAX_TOOL_CALLS + 1
    assert requests[2]["tool_choice"] == "auto"
    assert not requests[-1].get("tools")
    assert "budget is exhausted" in requests[-1]["instructions"]
