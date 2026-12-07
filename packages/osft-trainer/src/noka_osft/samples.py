"""SDG training data (JSONL) as chat samples.

The trainer accepts the row shapes the fine-tuning chain produces: OpenAI
``messages`` arrays (what ``bootstrap run-sdg`` writes — the generated
question as the user turn) and the classic SFT pairs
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


def sample_from_row(row: dict) -> ChatSample:
    """One JSONL row as a ChatSample.

    ``messages`` rows are used verbatim (system prompt included when
    present). Plain pair rows get no system prompt — the serving stack's
    system prompt is applied at inference time, not baked into training.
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


def _from_messages(messages: list) -> ChatSample:
    """An OpenAI messages array (system? + user + assistant) as a ChatSample.

    Exactly one user and one assistant turn (plus an optional single
    system turn): a multi-turn conversation is not a training shape this
    trainer supports, and keying content by role would silently keep
    only the LAST exchange while ``sample_count`` still counted the row
    — so duplicates are rejected loudly instead.
    """
    parsed = [message for message in messages if isinstance(message, dict)]
    roles = {message.get("role") for message in parsed}
    if not {"user", "assistant"} <= roles:
        raise SampleError(f"messages need at least user and assistant roles: {messages!r}")
    counts = Counter(message.get("role") for message in parsed)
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


def parse_samples(lines: Iterable[str]) -> list[ChatSample]:
    """Every non-blank JSONL line as a ChatSample; empty input is an error."""
    samples: list[ChatSample] = []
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


def write_samples(samples: Iterable[ChatSample], path: Path) -> None:
    """Write validated samples as OpenAI messages JSONL."""
    with path.open("w", encoding="utf-8") as output:
        for sample in samples:
            turns = (
                ("system", sample.system),
                ("user", sample.user),
                ("assistant", sample.assistant),
            )
            messages = [{"role": role, "content": content} for role, content in turns if content]
            output.write(json.dumps({"messages": messages}) + "\n")
