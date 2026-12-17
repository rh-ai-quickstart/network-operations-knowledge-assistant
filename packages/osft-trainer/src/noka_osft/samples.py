"""SDG training data (JSONL) as chat samples.

The trainer accepts the row shapes the fine-tuning chain produces: the
serving-shaped tool-conversation ``messages`` arrays (what ``bootstrap
run-sdg`` writes for the QA flow — system prompt, user question,
assistant ``file_search`` tool call, tool result, grounded answer), the
plain single-turn ``messages`` arrays, and the classic SFT pairs
(``instruction``/``response``, ``question``/``answer``,
``question``/``response``, ``prompt``/``completion``). Anything else is a
hard ``SampleError``: this loader used to silently fall back to
``document``/``response``, dropping the generated question and training
the student on raw document chunks as user prompts (audit S-01), so an
unrecognized schema now fails the run instead of corrupting it.
"""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# (user field, assistant field) pairs, tried in order.
PAIR_FIELDS = (
    ("instruction", "response"),
    ("question", "answer"),
    ("question", "response"),
    ("prompt", "completion"),
)

# The serving-shaped tool conversation: system?, user, assistant tool call,
# tool result, assistant final answer — in exactly this order.
TOOL_CONVERSATION_ROLES = ("system", "user", "assistant", "tool", "assistant")


class SampleError(Exception):
    """Training data is empty or a row matches no known schema."""


@dataclass(frozen=True)
class ChatSample:
    """One supervised chat turn (system prompt optional).

    Empty user/assistant content is rejected here (an invariant covering
    every construction site): an empty turn trains nothing and a parse
    that produced one is a data bug, not a sample.
    """

    user: str
    assistant: str
    system: str | None = None

    def __post_init__(self) -> None:
        if not self.user:
            raise ValueError("user content must not be empty")
        if not self.assistant:
            raise ValueError("assistant content must not be empty")

    def to_messages(self) -> list[dict]:
        """The OpenAI messages array for this sample."""
        turns = (
            ("system", self.system),
            ("user", self.user),
            ("assistant", self.assistant),
        )
        return [{"role": role, "content": content} for role, content in turns if content]


@dataclass(frozen=True)
class ToolConversationSample:
    """One serving-shaped RAG tool conversation.

    Exactly the shape the live chat path serves: a system prompt, the
    user question, an assistant turn carrying one ``file_search`` tool
    call, the tool result turn, and the grounded final assistant answer.
    The fine-tune is trained on precisely this shape because a
    checkpoint trained only on single-turn pairs loses
    its harmony channel discipline on the untrained tool turns and leaks
    analysis text into the visible answer.
    """

    messages: list[dict]

    def __post_init__(self) -> None:
        _validate_tool_conversation(self.messages)


def sample_from_row(row: dict) -> ChatSample | ToolConversationSample:
    """One JSONL row as a training sample.

    ``messages`` rows are used verbatim (system prompt included when
    present); a tool-conversation array parses to a
    ToolConversationSample. Plain pair rows get no system prompt.
    """
    if not isinstance(row, dict):
        raise SampleError(f"row must be a JSON object, got {type(row).__name__}")
    messages = row.get("messages")
    if isinstance(messages, list):
        return _from_messages(messages)
    for user_field, assistant_field in PAIR_FIELDS:
        user, assistant = row.get(user_field), row.get(assistant_field)
        if isinstance(user, str) and isinstance(assistant, str) and user and assistant:
            return ChatSample(user=user, assistant=assistant)
    raise SampleError(f"row matches no known schema (tried messages, {PAIR_FIELDS}): {row!r}")


def _from_messages(messages: list) -> ChatSample | ToolConversationSample:
    """An OpenAI messages array as a training sample.

    Two supported shapes, decided structurally:

    * tool conversation — roles exactly ``TOOL_CONVERSATION_ROLES`` with
      a tool call on the first assistant turn (validated by
      ``_validate_tool_conversation``);
    * single-turn pair — one user and one assistant turn (plus an
      optional single system turn). Keying content by role would
      silently keep only the LAST exchange while ``sample_count`` still
      counted the row, so any other multi-turn shape is rejected loudly.
    """
    parsed = [message for message in messages if isinstance(message, dict)]
    roles = tuple(message.get("role") for message in parsed)
    if "tool" in roles or any(message.get("tool_calls") for message in parsed):
        return ToolConversationSample(messages=parsed)
    if roles.count("user") != 1 or roles.count("assistant") != 1:
        raise SampleError(
            f"messages need exactly one user and one assistant turn "
            f"(or a tool-conversation array): {messages!r}"
        )
    counts = Counter(roles)
    duplicated = sorted(role for role in ("system", "user", "assistant") if counts[role] > 1)
    if duplicated:
        raise SampleError(
            f"messages have more than one {('/'.join(duplicated))} turn — multi-turn "
            "conversations are not a supported training shape and all but the last "
            f"turn would be silently dropped: {messages!r}"
        )
    # Truthy content only: empty turns are rejected (as in ChatSample).
    texts = {
        message.get("role"): message.get("content")
        for message in parsed
        if message.get("role") in ("system", "user", "assistant")
        and isinstance(message.get("content"), str)
        and message.get("content")
    }
    if "user" not in texts or "assistant" not in texts:
        raise SampleError(f"messages have empty user or assistant content: {messages!r}")
    return ChatSample(user=texts["user"], assistant=texts["assistant"], system=texts.get("system"))


def _validate_tool_conversation(messages: list[dict]) -> None:
    """Structural validation of a tool-conversation messages array.

    Also normalizes the tool-call arguments from the OpenAI wire-format
    string into the parsed dict: the gpt-oss chat template renders
    ``arguments|tojson``, which would double-encode the string, and the
    fine-tuned model would then emit a string where serving parses an
    object.
    """
    roles = tuple(message.get("role") for message in messages)
    if roles != TOOL_CONVERSATION_ROLES:
        raise SampleError(
            "tool conversations must carry exactly the serving shape "
            f"{TOOL_CONVERSATION_ROLES} (system, user, assistant tool call, "
            f"tool result, assistant answer), got roles {roles}"
        )
    system, user, tool_call_turn, tool_result, answer = messages

    def _non_empty(message: dict, label: str) -> str:
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise SampleError(f"{label} must be non-empty text")
        return content

    _non_empty(system, "the system turn")
    _non_empty(user, "the user turn")
    tool_calls = tool_call_turn.get("tool_calls")
    if not isinstance(tool_calls, list) or len(tool_calls) != 1:
        raise SampleError("the first assistant turn must carry exactly one tool call")
    call = tool_calls[0]
    function = call.get("function") if isinstance(call, dict) else None
    arguments = function.get("arguments") if isinstance(function, dict) else None
    if (
        not isinstance(call, dict)
        or not isinstance(call.get("id"), str)
        or not call["id"]
        or not isinstance(function.get("name"), str)
        or not function["name"]
        or not isinstance(arguments, str)
    ):
        raise SampleError("malformed tool call on the first assistant turn")
    try:
        parsed_arguments = json.loads(arguments)
    except json.JSONDecodeError as error:
        raise SampleError(f"tool call arguments are not valid JSON: {error}") from error
    if not isinstance(parsed_arguments, dict) or not parsed_arguments:
        raise SampleError("tool call arguments must be a non-empty JSON object")
    function["arguments"] = parsed_arguments
    if tool_result.get("tool_call_id") != call["id"]:
        raise SampleError("the tool result turn must address the tool call id")
    _non_empty(tool_result, "the tool result turn")
    _non_empty(answer, "the final assistant answer")


def parse_samples(lines: Iterable[str]) -> list[ChatSample | ToolConversationSample]:
    """Every non-blank JSONL line as a training sample; empty input is an error."""
    samples: list[ChatSample | ToolConversationSample] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise SampleError(f"line {number} is not valid JSON: {error}") from error
        try:
            samples.append(sample_from_row(row))
        except SampleError as error:
            raise SampleError(f"line {number}: {error}") from error
    if not samples:
        raise SampleError("no training samples in input")
    return samples


def write_samples(samples: Iterable[ChatSample | ToolConversationSample], path: Path) -> None:
    """Write validated samples as OpenAI messages JSONL."""
    with path.open("w", encoding="utf-8") as output:
        for sample in samples:
            if isinstance(sample, ToolConversationSample):
                messages = sample.messages
            else:
                messages = sample.to_messages()
            output.write(json.dumps({"messages": messages}) + "\n")
