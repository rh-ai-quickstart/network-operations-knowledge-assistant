from types import SimpleNamespace

import pytest

pytest.importorskip("sdg_hub")

import pandas as pd
from bootstrap import sdg_budget
from bootstrap.sdg_run import SdgError
from sdg_hub.core.blocks import LLMChatBlock

MESSAGES = [{"role": "user", "content": "What is the runbook threshold?"}]
MODEL = "hosted_vllm/gpt-oss-120b"


@pytest.mark.parametrize("async_mode", [False, True])
def test_budgeted_block_preserves_prompt_and_caps_completion(monkeypatch, async_mode):
    sent = []

    def complete(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Check the runbook."))],
            usage=SimpleNamespace(total_tokens=1200),
        )

    async def acomplete(**kwargs):
        return complete(**kwargs)

    monkeypatch.setattr(sdg_budget, "token_counter", lambda **kwargs: 900)
    monkeypatch.setattr(sdg_budget, "completion", complete)
    monkeypatch.setattr(sdg_budget, "acompletion", acomplete)
    budget = sdg_budget.TeacherBudget(context_tokens=4096, total_tokens=5000)
    original = LLMChatBlock(
        block_name="teacher",
        input_cols="prompt",
        output_cols="answer",
        model=MODEL,
        async_mode=async_mode,
        max_tokens=4096,
    )
    block = sdg_budget.BudgetedChatBlock.from_block(original, budget)

    output = block.generate(pd.DataFrame({"prompt": [MESSAGES]}), _flow_max_concurrency=1)

    assert output["answer"].iloc[0] == [{"content": "Check the runbook."}]
    assert sent[0]["messages"] == MESSAGES
    assert sent[0]["max_tokens"] == 4096 - 900 - sdg_budget.CHAT_TEMPLATE_HEADROOM
    assert sent[0]["num_retries"] == 0
    assert budget.used_tokens == 1200


def test_budget_reserves_all_completions_before_sending(monkeypatch):
    monkeypatch.setattr(sdg_budget, "token_counter", lambda **kwargs: 300)
    budget = sdg_budget.TeacherBudget(context_tokens=4096, total_tokens=5000)
    options = {"model": MODEL, "max_completion_tokens": 2048, "n": 2}
    _, reserved = budget.reserve(MESSAGES, options, "summaries")
    assert reserved == 300 + sdg_budget.CHAT_TEMPLATE_HEADROOM + 2 * 2048
    with pytest.raises(SdgError, match="token budget exhausted"):
        budget.reserve(MESSAGES, options, "summaries")


def test_oversized_teacher_prompt_fails_before_reserving_budget(monkeypatch):
    monkeypatch.setattr(sdg_budget, "token_counter", lambda **kwargs: 3000)
    budget = sdg_budget.TeacherBudget(context_tokens=4096, total_tokens=5000)
    with pytest.raises(SdgError, match="leaves too little room for completion"):
        budget.reserve(MESSAGES, {"model": MODEL, "max_tokens": 4096}, "summaries")
    assert budget.used_tokens == 0
