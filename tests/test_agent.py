import json
from pathlib import Path

import httpx
from openai import OpenAI

from paper_agent.agent import DEFAULT_MODEL, INSUFFICIENT_EVIDENCE, ask_question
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


def test_ask_sends_real_search_hits_back_to_the_model() -> None:
    pages = [PageText(Path("paper.pdf"), 2, "We ran an external validation.")]
    answer = "The study ran an external validation [paper.pdf, PDF p. 2]."
    requests = []
    responses = [
        [tool_call("search_papers", "call_search", {"query": "external validation"})],
        [answer_message(answer)],
    ]
    with mock_responses(responses, requests) as client:
        assert ask_question(client, DEFAULT_MODEL, pages, "Did they validate externally?") == answer

    assert requests[0]["tool_choice"]["name"] == "search_papers"
    assert requests[0]["store"] is False
    output = requests[1]["input"][-1]
    assert output["type"] == "function_call_output"
    assert output["call_id"] == "call_search"
    assert json.loads(output["output"])["hits"] == [
        {"file": "paper.pdf", "page_number": 2, "snippet": pages[0].text},
    ]


def test_ask_stops_after_a_search_without_matches() -> None:
    pages = [PageText(Path("paper.pdf"), 2, "We ran an external validation.")]
    requests = []
    responses = [[tool_call("search_papers", "call_search", {"query": "missing phrase"})]]
    with mock_responses(responses, requests) as client:
        assert ask_question(client, DEFAULT_MODEL, pages, "Did they use it?") == INSUFFICIENT_EVIDENCE

    assert len(requests) == 1
