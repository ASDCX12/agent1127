import json

import httpx
from openai import OpenAI

from .cases import Case


def replay_client(case: Case, model: str) -> OpenAI:
    """Replay fixed model decisions through the SDK while checking tool results."""
    pages = dict.fromkeys((cite.file, cite.page_number) for cite in case.evidence)
    if case.related_page is not None:
        pages[case.related_page] = None

    steps = [("search_papers", {"query": query}) for query in case.searches]
    steps.extend(("read_page", {"file": file, "page_number": page}) for file, page in pages)
    remaining = iter(steps)
    search_hits: set[tuple[str, int]] = set()
    previous_call = None
    response_count = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal previous_call, response_count
        payload = json.loads(request.content)
        if previous_call is not None:
            tool_output = payload["input"][-1]
            if tool_output.get("call_id") != previous_call["call_id"]:
                raise ValueError("Replay did not receive the preceding tool result.")
            result = json.loads(tool_output["output"])
            if previous_call["name"] == "search_papers":
                search_hits.update((hit["file"], hit["page_number"]) for hit in result["hits"])
            elif not result.get("text"):
                raise ValueError("Replay did not receive readable page text.")

        response_count += 1
        step = next(remaining, None)
        if step is None:
            output = [{
                "type": "message",
                "id": "msg_answer",
                "role": "assistant",
                "status": "completed",
                "content": [{
                    "type": "output_text",
                    "text": json.dumps({
                        "answer": case.replay_answer,
                        "citations": [vars(cite) for cite in case.evidence],
                    }),
                    "annotations": [],
                }],
            }]
        else:
            name, arguments = step
            if name == "read_page" and (arguments["file"], arguments["page_number"]) not in search_hits:
                raise ValueError("The expected PDF page was missing from search results.")
            previous_call = {
                "type": "function_call",
                "name": name,
                "call_id": f"call_{response_count}",
                "arguments": json.dumps(arguments),
                "status": "completed",
            }
            output = [previous_call]

        return httpx.Response(200, json={
            "id": f"resp_{response_count}",
            "object": "response",
            "created_at": 0,
            "model": model,
            "status": "completed",
            "output": output,
        })

    return OpenAI(
        api_key="offline-evaluation",
        base_url="https://evaluation.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
