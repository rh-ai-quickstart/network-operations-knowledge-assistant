"""Apply token limits to rendered SDG chat requests."""

import asyncio
from dataclasses import dataclass

from litellm import acompletion, completion, token_counter
from pydantic import PrivateAttr
from sdg_hub.core.blocks import LLMChatBlock

from bootstrap.sdg_run import MIN_LLM_COMPLETION_TOKENS, SdgError

CHAT_TEMPLATE_HEADROOM = 64


@dataclass
class TeacherBudget:
    context_tokens: int
    total_tokens: int
    used_tokens: int = 0

    def reserve(self, messages: list[dict], options: dict, block_name: str) -> tuple[dict, int]:
        request = options.copy()
        field = "max_completion_tokens" if request.get("max_completion_tokens") else "max_tokens"
        desired = request.get(field) or MIN_LLM_COMPLETION_TOKENS
        prompt_tokens = (
            token_counter(model=request["model"], messages=messages) + CHAT_TEMPLATE_HEADROOM
        )
        allowance = desired
        if self.context_tokens:
            allowance = min(allowance, self.context_tokens - prompt_tokens)
            if allowance < min(desired, MIN_LLM_COMPLETION_TOKENS):
                raise SdgError(
                    f"{block_name}: estimated teacher prompt needs {prompt_tokens} tokens; "
                    f"the {self.context_tokens}-token context leaves too little room for completion"
                )
        request[field] = allowance
        reserved = prompt_tokens + allowance * request.get("n", 1)
        if self.total_tokens and self.used_tokens + reserved > self.total_tokens:
            raise SdgError(
                f"{block_name}: SDG teacher token budget exhausted "
                f"({self.used_tokens} used or reserved of {self.total_tokens}; next request needs {reserved})"
            )
        self.used_tokens += reserved
        if self.total_tokens:
            request["num_retries"] = 0
        return request, reserved

    def record(self, response, reserved: int) -> None:
        total = getattr(getattr(response, "usage", None), "total_tokens", None)
        if isinstance(total, int) and total > 0:
            self.used_tokens += total - reserved


class BudgetedChatBlock(LLMChatBlock):
    _budget: TeacherBudget = PrivateAttr()

    @classmethod
    def from_block(cls, block: LLMChatBlock, budget: TeacherBudget):
        budgeted = cls(**{name: getattr(block, name) for name in block.model_fields_set})
        budgeted._budget = budget
        return budgeted

    def _messages(self, response) -> list[dict]:
        return [self._message_to_dict(choice.message) for choice in response.choices]

    def _generate_sync(self, messages_list: list[list[dict]], completion_kwargs: dict) -> list:
        responses = []
        for messages in messages_list:
            request, reserved = self._budget.reserve(messages, completion_kwargs, self.block_name)
            response = completion(messages=messages, **request)
            self._budget.record(response, reserved)
            responses.append(self._messages(response))
        return responses

    async def _make_acompletion(
        self,
        messages: list[dict],
        completion_kwargs: dict,
        semaphore: asyncio.Semaphore | None = None,
    ) -> list[dict]:
        if semaphore is not None:
            async with semaphore:
                return await self._complete(messages, completion_kwargs)
        return await self._complete(messages, completion_kwargs)

    async def _complete(self, messages: list[dict], completion_kwargs: dict) -> list[dict]:
        request, reserved = self._budget.reserve(messages, completion_kwargs, self.block_name)
        response = await acompletion(messages=messages, **request)
        self._budget.record(response, reserved)
        return self._messages(response)
