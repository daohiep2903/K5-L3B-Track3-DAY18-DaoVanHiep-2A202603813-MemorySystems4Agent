from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with 3 memory layers:
    1. within-session recent messages
    2. persistent per-user `User.md`
    3. compact rolling summary for long threads
    """

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        *,
        enable_decay: bool = False,
        decay_max_age_steps: int = 20,
        decay_min_hits_to_pin: int = 3,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

        # Bonus B2: controlled deterministic memory decay (opt-in, off by default for core).
        self.enable_decay = enable_decay
        self.decay_max_age_steps = decay_max_age_steps
        self.decay_min_hits_to_pin = decay_min_hits_to_pin
        self.user_steps: dict[str, int] = {}
        self.last_pruned_facts: dict[str, list[str]] = {}
        self.last_rejected_low_confidence: dict[str, dict[str, tuple[str, float]]] = {}

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to deterministic offline path (or live path if configured)."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        step = self.user_steps.get(user_id, 0) + 1
        self.user_steps[user_id] = step

        # 1. Extract stable profile facts with confidence scores (Bonus B1).
        scored = extract_profile_updates_with_confidence(message)
        threshold = float(self.config.confidence_threshold)
        updates = {key: val for key, (val, conf) in scored.items() if conf >= threshold}
        rejected = {key: (val, conf) for key, (val, conf) in scored.items() if conf < threshold}
        if rejected:
            self.last_rejected_low_confidence[user_id] = rejected

        # 2. Persist accepted facts into per-user `User.md` (with step metadata if decay enabled).
        if updates:
            self.profile_store.upsert_facts(
                user_id,
                updates,
                step=step if self.enable_decay else None,
            )

        # Bonus B2: apply deterministic memory decay after updating current turn facts.
        if self.enable_decay:
            pruned = self.profile_store.apply_memory_decay(
                user_id,
                current_step=step,
                max_age_steps=self.decay_max_age_steps,
                min_hits_to_pin=self.decay_min_hits_to_pin,
            )
            if pruned:
                self.last_pruned_facts[user_id] = pruned

        # 3. Append user message into compact memory (may trigger compaction).
        self.compact_memory.append(thread_id, "user", message)

        # 4. Estimate prompt context load (User.md + summary + recent messages, user msg counted once).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        # 5. Generate deterministic response using persisted profile + thread context.
        reply_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update cumulative agent token counter.
        self.compact_memory.append(thread_id, "assistant", reply_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context carried into one turn: User.md + summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx["summary"])
        messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]

        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary)
            + sum(estimate_tokens(m["content"]) for m in messages)
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic answer grounded in persisted `User.md` facts."""

        del thread_id  # Persisted profile facts live in User.md across threads/instances.
        facts = self.profile_store.facts(user_id)
        lower = normalize_text(message).casefold()

        is_query = lower.endswith("?") or any(
            cue in lower
            for cue in (
                "tên gì",
                "tên mình",
                "là ai",
                "ở đâu",
                "nơi ở",
                "nơi mình",
                "đang sống",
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

        if not is_query:
            return "Mình đã cập nhật và ghi nhớ thông tin vào hồ sơ của bạn."

        parts: list[str] = []
        if any(k in lower for k in ("tên", "là ai", "tóm tắt")):
            if "name" in facts:
                parts.append(f"Tên: {facts['name']}")
        if any(k in lower for k in ("ở đâu", "nơi ở", "nơi mình", "đang sống", "còn ở", "sống ở")):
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
        if facts:
            return "Mình đã lưu hồ sơ nhưng chưa có đúng thông tin bạn hỏi."
        return "Mình chưa có thông tin đó trong hồ sơ hiện tại."

    def _maybe_build_langchain_agent(self):
        """Optional bonus live mode helper."""

        _ = build_chat_model
        raise NotImplementedError
