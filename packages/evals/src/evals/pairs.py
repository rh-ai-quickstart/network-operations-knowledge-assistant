"""Build RAGAS evaluation pairs from the BFF.

For each fixture question: stream one chat answer and collect the retrieved
contexts via /api/retrieve, producing (question, answer, contexts,
ground_truth) records ready for RAGAS. Split from the RAGAS runner so the
pair-building is testable without the heavy ragas dependency.
"""

import json
import os

import httpx

CHAT_ENDPOINT = "/api/chat"
RETRIEVE_ENDPOINT = "/api/retrieve"
SSE_DATA_PREFIX = "data: "
# httpx applies this as a per-read gap, not a total duration: the BFF's
# SSE keepalive pings (15s) keep reads flowing while a CPU-served model
# thinks for minutes, so this is a ceiling over a fully silent stream.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 1800.0


class BffClient:
    """Minimal synchronous client for the two BFF endpoints the runner uses."""

    def __init__(self, base_url: str, transport: httpx.BaseTransport | None = None) -> None:
        self._base_url = base_url.rstrip("/")
        timeout = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT_SECONDS))
        # Auth-enabled BFF trusts X-Forwarded-User only from the pod's
        # loopback hop, so a port-forward caller must present it explicitly.
        forwarded_user = os.environ.get("EVAL_BFF_FORWARDED_USER")
        headers = {"X-Forwarded-User": forwarded_user} if forwarded_user else {}
        self._client = httpx.Client(timeout=timeout, transport=transport, headers=headers)

    def chat(self, message: str) -> dict:
        """Stream one chat completion; returns {"answer", "citations", "deps"}."""
        response = self._client.post(f"{self._base_url}{CHAT_ENDPOINT}", json={"message": message})
        response.raise_for_status()
        answer_parts: list[str] = []
        citations: list[dict] = []
        deps = {"status": "ok"}
        for event in _parse_sse(response.text):
            if event.get("type") == "delta":
                answer_parts.append(event.get("text", ""))
            elif event.get("type") == "citations":
                citations.extend(event.get("citations", []))
            elif event.get("type") == "done":
                deps = event.get("deps", deps)
        return {"answer": "".join(answer_parts), "citations": citations, "deps": deps}

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        """Retrieved context chunks for a query."""
        response = self._client.post(
            f"{self._base_url}{RETRIEVE_ENDPOINT}", json={"query": query, "top_k": top_k}
        )
        response.raise_for_status()
        body = response.json()
        return [chunk["content"] for chunk in body.get("chunks", []) if chunk.get("content")]


def _parse_sse(response_text: str) -> list[dict]:
    events = []
    for line in response_text.splitlines():
        if line.startswith(SSE_DATA_PREFIX):
            events.append(json.loads(line[len(SSE_DATA_PREFIX) :]))
    return events


def build_eval_pairs(questions: list[dict], bff: BffClient) -> list[dict]:
    """One RAGAS record per fixture question."""
    records = []
    for question in questions:
        chat = bff.chat(question["question"])
        contexts = bff.retrieve(question["question"])
        records.append(
            {
                "user_input": question["question"],
                "response": chat["answer"],
                "retrieved_contexts": contexts,
                "reference": question["ground_truth"],
            }
        )
    return records
