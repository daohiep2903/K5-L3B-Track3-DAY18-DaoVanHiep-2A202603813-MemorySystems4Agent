from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _answer_from_facts(message: str, facts: dict[str, str]) -> str | None:
    """Answer recall-style questions using only facts available in the current scope."""

    lower = normalize_text(message).casefold()
    is_query = (
        lower.endswith("?")
        or any(
            cue in lower
            for cue in (
                "tên gì",
                "tên mình",
                "là ai",
                "ở đâu",
                "nơi ở",
                "còn ở",
                "nghề",
                "style",
                "kiểu trả lời",
                "đồ uống",
                "món ăn",
                "nuôi con gì",
                "mối quan tâm",
                "nhắc lại",
                "tóm tắt",
            )
        )
    )
    if not is_query:
        return None

    parts: list[str] = []
    if any(k in lower for k in ("tên", "là ai", "tóm tắt")):
        if "name" in facts:
            parts.append(f"Tên: {facts['name']}")
    if any(k in lower for k in ("ở đâu", "nơi ở", "còn ở", "sống ở")):
        if "location" in facts:
            parts.append(f"Nơi ở hiện tại: {facts['location']}")
    if any(k in lower for k in ("nghề", "công việc", "tóm tắt")):
        if "profession" in facts:
            parts.append(f"Nghề nghiệp hiện tại: {facts['profession']}")
    if any(k in lower for k in ("style", "kiểu trả lời")):
        if "response_style" in facts:
            parts.append(f"Style trả lời: {facts['response_style']}")
    if any(k in lower for k in ("đồ uống",)):
        if "favorite_drink" in facts:
            parts.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
    if any(k in lower for k in ("món ăn",)):
        if "favorite_food" in facts:
            parts.append(f"Món ăn yêu thích: {facts['favorite_food']}")
    if any(k in lower for k in ("nuôi", "thú cưng", "con gì")):
        if "pet" in facts:
            parts.append(f"Thú cưng: {facts['pet']}")
    if any(k in lower for k in ("mối quan tâm", "quan tâm", "là ai", "tóm tắt")):
        if "interests" in facts:
            parts.append(f"Mối quan tâm: {facts['interests']}")

    if parts:
        return "; ".join(parts) + "."
    return "Mình chưa có thông tin đó trong cuộc hội thoại hiện tại."


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return deterministic offline response (or live response if configured)."""

        del user_id  # Baseline intentionally does not share memory across threads for a user.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        del thread_id
        return 0

    def memory_file_size(self, user_id: str) -> int:
        del user_id
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt context includes full uncompacted thread history + current user message once.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        # Gather facts ONLY from messages in this single thread.
        thread_facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                thread_facts.update(extract_profile_updates(item["content"]))

        reply_text = _answer_from_facts(message, thread_facts)
        if reply_text is None:
            reply_text = "Mình đã ghi nhận nội dung trong cuộc hội thoại hiện tại."

        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """Optional bonus live mode helper."""

        _ = build_chat_model
        raise NotImplementedError
