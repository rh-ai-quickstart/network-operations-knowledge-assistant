"""Guarded-path retry when the fine-tuned model self-refuses an on-topic reply.

The served gpt-oss-20b intermittently answers legitimate NOC questions with
"I'm sorry, I can't help with that." — distinct from the guardrails' off-topic
rejection. These tests pin the BFF behavior: detect the self-refusal in the
buffered reply, regenerate, and only degrade when every attempt refuses.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


def _guarded_service(ogx, **settings_overrides):
    from noka_bff.config import Settings
    from noka_bff.services.chat_service import ChatService
    from noka_bff.services.sessions import SessionStore

    settings = Settings(guardrails_enabled=True, ogx_model="test-model", **settings_overrides)
    moderator = SimpleNamespace(
        healthy=AsyncMock(return_value=(True, "")),
        moderate_with_rail=AsyncMock(return_value=("BGP flap?", None)),
    )
    return ChatService(
        settings=settings,
        sessions=SessionStore(max_sessions=2, max_messages=2),
        ogx=ogx,
        guardrails=moderator,
        owner="tester",
    )


def _ogx_with_replies(replies):
    """stream_chat yields replies[i] as one delta on the i-th call."""
    state = {"calls": 0}

    async def stream_chat(messages, *_args, **_kwargs):
        index = min(state["calls"], len(replies) - 1)
        state["calls"] += 1
        yield {"type": "delta", "text": replies[index]}

    return SimpleNamespace(
        vector_store_ready=AsyncMock(return_value=True), stream_chat=stream_chat
    ), state


async def _run_chat(service, message):
    return [event async for event in service.stream_chat_events(message, None)]


REFUSAL_REPLIES = [
    "I'm sorry, I can't help with that.",
    "I'm sorry, but I cannot assist you with this.",
    "I can't help with that.",
    "**I'm sorry — I can't assist with that.**",
]


@pytest.mark.parametrize("refusal_text", REFUSAL_REPLIES)
async def test_chat_regenerates_after_model_self_refusal(refusal_text):
    ogx, state = _ogx_with_replies([refusal_text, "Check the BGP flap runbook."])
    events = await _run_chat(_guarded_service(ogx), "q")

    deltas = [event for event in events if event["type"] == "delta"]
    assert "".join(event["text"] for event in deltas) == "Check the BGP flap runbook."
    assert state["calls"] == 2
    assert events[-1]["deps"]["status"] == "ok"


async def test_chat_degrades_when_model_keeps_self_refusing():
    ogx, state = _ogx_with_replies(["I'm sorry, I can't help with that."])
    service = _guarded_service(ogx, self_refusal_max_retries=2)
    events = await _run_chat(service, "q")

    # 1 initial generation + 2 configured retries, all refused.
    assert state["calls"] == 3
    deltas = [event for event in events if event["type"] == "delta"]
    assert "unavailable" in deltas[0]["text"]
    done = events[-1]
    assert done["model"] is None
    assert done["deps"]["status"] == "degraded"
    assert "model" in done["deps"]["unavailable"]


async def test_chat_no_refusal_retry_when_retries_disabled():
    ogx, state = _ogx_with_replies(["I'm sorry, I can't help with that."])
    service = _guarded_service(ogx, self_refusal_max_retries=0)
    events = await _run_chat(service, "q")

    assert state["calls"] == 1
    assert events[-1]["deps"]["status"] == "degraded"


@pytest.mark.parametrize(
    "answer",
    [
        "I'm sorry to hear the BGP session keeps flapping; check dampening.",
        "The runbook says to escalate the 'cannot help with that' phase.",
        "I can help with that: reset the neighbor in the maintenance window.",
        "I apologize for the delay. Here is the triage procedure.",
    ],
)
async def test_chat_legitimate_replies_are_not_treated_as_refusals(answer):
    ogx, state = _ogx_with_replies([answer])
    events = await _run_chat(_guarded_service(ogx), "q")

    assert state["calls"] == 1
    deltas = [event for event in events if event["type"] == "delta"]
    assert "".join(event["text"] for event in deltas) == answer
    assert events[-1]["deps"]["status"] == "ok"
