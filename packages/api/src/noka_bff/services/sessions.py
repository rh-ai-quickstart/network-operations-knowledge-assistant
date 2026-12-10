"""In-memory chat session store with bounded history, scoped per user.

Every session records its owner; callers pass the current user on each
operation, and a session owned by someone else is indistinguishable from an
unknown one (both read as missing), so one user cannot list, read, or delete
another user's conversations.

Sufficient for single-process demo deployments; swap for a persistent store
for multi-replica production use.
"""

from collections import OrderedDict
from time import time
from uuid import uuid4

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
PREVIEW_MAX_LENGTH = 60


class SessionStore:
    """Bounded store mapping session id -> owner, creation time, and history."""

    def __init__(self, max_sessions: int, max_messages: int) -> None:
        self._max_sessions = max_sessions
        self._max_messages = max_messages
        # session id -> {"owner": str, "created_at": float, "messages": list[dict]}
        self._sessions: OrderedDict[str, dict] = OrderedDict()

    def create(self, owner: str) -> str:
        session_id = uuid4().hex
        self._sessions[session_id] = self._new_entry(owner)
        self._evict_oldest()
        return session_id

    def exists(self, owner: str, session_id: str) -> bool:
        return self._owned_entry(owner, session_id) is not None

    @staticmethod
    def _new_entry(owner: str) -> dict:
        return {"owner": owner, "created_at": time(), "messages": []}

    def _owned_entry(self, owner: str, session_id: str) -> dict | None:
        """Live entry when the id exists and belongs to the owner, else None."""
        entry = self._sessions.get(session_id)
        if entry is None or entry["owner"] != owner:
            return None
        self._sessions.move_to_end(session_id)
        return entry

    def history(self, owner: str, session_id: str) -> list[dict]:
        """Stored history for an owned session; unknown or foreign ids yield []."""
        entry = self._owned_entry(owner, session_id)
        return entry["messages"] if entry else []

    def append(self, owner: str, session_id: str, message: dict) -> None:
        """Append to an owned session. Callers create or verify ownership first."""
        entry = self._owned_entry(owner, session_id)
        if entry is None:
            raise KeyError(session_id)
        entry["messages"].append(message)
        if len(entry["messages"]) > self._max_messages:
            del entry["messages"][: len(entry["messages"]) - self._max_messages]

    def summary(self, owner: str) -> list[dict]:
        """List the owner's sessions (oldest first) with id, preview, time, count."""

        def preview(messages: list[dict]) -> str:
            first_user = next(
                (message["content"] for message in messages if message["role"] == ROLE_USER), ""
            )
            return first_user[:PREVIEW_MAX_LENGTH]

        return [
            {
                "id": session_id,
                "preview": preview(entry["messages"]),
                "created_at": entry["created_at"],
                "message_count": len(entry["messages"]),
            }
            for session_id, entry in self._sessions.items()
            if entry["owner"] == owner
        ]

    def get(self, owner: str, session_id: str) -> list[dict] | None:
        """Stored history copy, or None when the session is unknown or foreign."""
        entry = self._owned_entry(owner, session_id)
        return list(entry["messages"]) if entry else None

    def delete(self, owner: str, session_id: str) -> bool:
        """Remove an owned session; False when unknown or owned by someone else."""
        if self._owned_entry(owner, session_id) is None:
            return False
        del self._sessions[session_id]
        return True

    def _evict_oldest(self) -> None:
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
