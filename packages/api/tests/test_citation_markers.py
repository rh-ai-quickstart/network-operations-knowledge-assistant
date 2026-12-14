"""Fabricated citation markers (APPENG-7234).

The OSFT fine-tune emits ``<|[A-Za-z0-9]{18,32}|>`` citation markers that
reference nothing. They must never reach clients: stripped on sight,
whether complete, split across stream deltas, or truncated at stream
end — while real ``<|uuid|>`` markers keep converting to ``[n]``
anchors and short ``<|example|>``-style text passes through untouched.
"""

import json
from types import SimpleNamespace

import respx
from httpx import Response
from noka_bff.services.ogx_client import OgxClient, _convert_uuid_markers, _flush_pending

VECTOR_STORES_URL = "http://ogx-test:8321/v1/vector_stores"
RESPONSES_URL = "http://ogx-test:8321/v1/responses"


def make_settings(**overrides) -> SimpleNamespace:
    settings = dict(
        ogx_base_url="http://ogx-test:8321",
        ogx_responses_path="/v1/responses",
        ogx_model="test-model",
        ogx_vector_store_name="noc-corpus",
        ogx_vector_store_id="",
        ogx_api_key="",
        ogx_max_output_tokens=32768,
        ogx_reasoning_effort="",
        guardrails_enabled=False,
        model_timeout_seconds=60.0,
        ogx_vector_store_ttl_seconds=300.0,
        max_file_search_calls=1,
    )
    settings.update(overrides)
    return SimpleNamespace(**settings)


def collect_visible(chunks: list[str]) -> str:
    """Push chunks through the delta pipeline the way _parse_sse does."""
    visible_parts: list[str] = []
    pending = ""
    anchors: dict[str, int] = {}
    for chunk in chunks:
        visible, pending = _convert_uuid_markers(pending + chunk, anchors)
        visible_parts.append(visible)
    visible_parts.append(_flush_pending(pending))
    return "".join(visible_parts)


def test_complete_bogus_marker_is_stripped_with_leading_space():
    assert (
        collect_visible(
            [
                "8 hours if the site carries a 24-hour standby generator"
                " <|rbvlMQ999mKXfTiplGback|> at all times."
            ]
        )
        == "8 hours if the site carries a 24-hour standby generator at all times."
    )


def test_bogus_marker_split_across_deltas_is_stripped():
    assert (
        collect_visible(
            [
                "hasn't drifted during that time ",
                "<|aHr06iLQY2",
                "vLshLufL66Id5",
                "|>. Verify routing.",
            ]
        )
        == "hasn't drifted during that time . Verify routing."
    )


def test_bogus_marker_split_mid_id_is_stripped():
    assert collect_visible(["Gate <|", "aHr06iLQY2v", "LshLufL66Id5|> seal"]) == "Gate  seal"


def test_truncated_bogus_marker_is_dropped_at_stream_end():
    assert collect_visible(["Check drain on A-318 <|aHr06iLQY2vLshLufL66I"]) == (
        "Check drain on A-318 "
    )


def test_short_marker_like_text_passes_through():
    assert collect_visible(["Keep <|example|>."]) == "Keep <|example|>."


def test_real_uuid_marker_still_becomes_an_anchor():
    visible = collect_visible(
        [
            "See <|5e93c309-5b1a-447d-ac96-13eceb33d5be|>"
            " and <|6f04d419-6c2b-558e-bd97-24fdf44e6ecf|>.",
            "",
        ]
    )
    assert visible == "See [1] and [2]."


def test_flush_pending_keeps_non_marker_text():
    assert _flush_pending(" ordinary tail.") == " ordinary tail."
    assert _flush_pending("Keep <|example") == "Keep <|example"
    assert _flush_pending("<|aHr06iLQY2vLshLufL66Id5|") == ""


@respx.mock
async def test_stream_chat_never_emits_bogus_markers():
    # End to end through _parse_sse: one complete marker, one split across
    # SSE deltas, then the response completes.
    ogx = OgxClient(make_settings())
    try:
        respx.get(VECTOR_STORES_URL).mock(
            return_value=Response(200, json={"data": [{"id": "vs-1", "name": "noc-corpus"}]})
        )
        deltas = [
            "Recoverable traffic <|",
            "aHr06iLQY2vLshLufL66Id5",
            "|> has not drifted. <|rbvlMQ999mKXfTiplGback|> done",
        ]
        body = "\n".join(
            [
                *(
                    f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': delta})}"
                    for delta in deltas
                ),
                "data: [DONE]",
                f"data: {json.dumps({'type': 'response.completed', 'response': {}})}",
                "",
            ]
        )
        respx.post(RESPONSES_URL).mock(return_value=Response(200, text=body))

        events = [event async for event in ogx.stream_chat([{"role": "user", "content": "q"}])]

        answer = "".join(event["text"] for event in events if event["type"] == "delta")
        # The space before the split marker was already streamed with the
        # first delta, so a double space remains — cosmetic, token-free.
        assert answer == "Recoverable traffic  has not drifted. done"
    finally:
        await ogx.aclose()
