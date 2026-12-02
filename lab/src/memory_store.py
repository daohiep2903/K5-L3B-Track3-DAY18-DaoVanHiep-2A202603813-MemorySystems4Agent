from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SAFE_USER_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_PROFILE_LINE_RE = re.compile(r"^- \*\*([a-z0-9_]+)\*\*:\s*(.+)$")

_QUESTION_CUES = (
    "phải không",
    "đúng không",
    "là gì",
    "ở đâu",
    "tên gì",
    "làm nghề gì",
    "nuôi con gì",
    "có biết",
    "có thể nhắc lại",
    "nhắc lại giúp",
    "thử nhớ lại",
    "bạn thử nhớ",
    "nếu ai đó nhắc",
    "có sống ở",
)

_LOCATION_NEG_CUES = (
    "không còn",
    "không sống",
    "không ở",
    "không phải nơi ở",
    "chỉ là nơi đi họp",
    "đi họp",
    "ra họp",
    "lúc đầu",
    "trước đó",
    "ví dụ cũ",
    "đừng lấy",
    "đừng nói",
    "nếu ai đó nhắc",
)

_LOCATION_POS_CUES = (
    "sống ở",
    "đang ở",
    "hiện ở",
    "mình ở",
    "tôi ở",
    "vẫn ở",
    "chuyển sang sống ở",
    "chuyển sang ở",
    "chuyển về",
    "chuyển tới",
    "làm việc ở",
    "nơi ở hiện tại là",
    "nơi ở hiện tại:",
    "ở hiện tại là",
)

_PROFESSION_NEG_CUES = (
    "không còn làm",
    "không còn là",
    "không phải",
    "câu đùa",
    "đùa",
    "đừng nói",
    "thông tin cũ",
    "giống case",
    "nếu ai đó nhắc",
)

_HEDGE_CUES = (
    "có lẽ",
    "chắc là",
    "hình như",
    "chưa chắc",
    "có thể sẽ",
    "đang cân nhắc",
    "dự định",
    "chắc sẽ",
    "tạm thời nghĩ",
    "nghĩ là sẽ",
)

_CORRECTION_CUES = (
    "đính chính",
    "không còn",
    "chuyển sang",
    "cập nhật từ",
    "chuyển từ",
)

_CLAUSE_SPLIT_RE = re.compile(r"[,;:]|\b(?:nhưng|chứ|dù|tuy)\b", re.IGNORECASE)
_NAME_PATTERNS = (
    re.compile(
        r"(?i:(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?)([A-ZÀ-ỴĐ][\wÀ-ỹĐđ]*(?:\s+[A-ZÀ-ỴĐ][\wÀ-ỹĐđ]*){0,3})"
    ),
    re.compile(
        r"(?i:tên\s+(?:mình|tôi)\s+(?:là\s+)?)([A-ZÀ-ỴĐ][\wÀ-ỹĐđ]*(?:\s+[A-ZÀ-ỴĐ][\wÀ-ỹĐđ]*){0,3})"
    ),
    re.compile(
        r"(?i:(?:^|[,:;]\s*)tên\s+)([A-ZÀ-ỴĐ][\wÀ-ỹĐđ]*(?:\s+[A-ZÀ-ỴĐ][\wÀ-ỹĐđ]*){0,3})(?=\s*(?:[,.;]|$))"
    ),
)
_NAME_STOP_WORDS = {"và", "hiện", "đang", "ở", "làm", "gì", "nào", "là", "của", "cho"}

_PROFESSION_PATTERNS = (
    re.compile(
        r"(?:đang làm|và làm|chuyển sang(?:\s+làm)?|nghề nghiệp hiện tại(?:\s+của mình)?(?:\s+vẫn)?\s+là|"
        r"nghề nghiệp(?:\s+vẫn)?\s+là|nghề(?:\s+của mình)?(?:\s+vẫn)?\s+là|"
        r"(?:^|[,:;]\s*)nghề(?!\s+nghiệp)\s+|mình làm|tôi làm)\s*"
        r"([A-Za-zÀ-ỹĐđ0-9][A-Za-zÀ-ỹĐđ0-9 /+-]{1,45})",
        re.IGNORECASE,
    ),
)
_PROFESSION_TRIM_RE = re.compile(
    r"\s+(?:cho|tại|ở|nữa|nhé|vì|để|không đổi|nhưng|chứ|và)\b.*$",
    re.IGNORECASE,
)
_PROFESSION_INVALID_PREFIXES = (
    "việc",
    "sạch",
    "bài",
    "gì",
    "nhiều",
    "thêm",
    "lại",
    "đẹp",
    "rõ",
    "sai",
    "đúng",
    "nghiệp",
    "cũ",
    "mới",
    "hiện",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length.

    - Returns 0 for empty or whitespace-only text.
    - Returns a positive int approximated as ceil(len(text) / 4) for non-empty text.
    """

    if not text:
        return 0
    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw:
            raise ValueError("user_id must not be empty.")
        if raw in {".", ".."} or any(bad in raw for bad in ("/", "\\", "..", ":", "\x00")):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if _SAFE_USER_RE.fullmatch(raw) and not raw.startswith("."):
            folder_name = raw
        else:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            folder_name = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        target = self.root_dir / folder_name / "User.md"
        if not target.resolve().is_relative_to(root_resolved):
            raise ValueError(f"Resolved path escapes root_dir for user_id: {user_id!r}")
        return target

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured `- **key**: value` facts from `User.md`."""

        result: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            match = _PROFILE_LINE_RE.match(line.strip())
            if match:
                key, value = match.group(1).strip(), match.group(2).strip()
                if key and value:
                    result[key] = value
        return result

    def upsert_facts(
        self, user_id: str, updates: dict[str, str], step: int | None = None
    ) -> Path | None:
        """Merge extracted facts into `User.md` and persist to disk.

        When `step` is provided (Bonus B2), updates per-fact recency/frequency metadata
        for deterministic memory decay.
        """

        if not updates:
            return None
        current = self.facts(user_id)
        changed = False
        touched_keys: list[str] = []
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if not key or not clean_val:
                continue
            touched_keys.append(key)
            if key == "interests" and key in current:
                merged = _merge_comma_items(current[key], clean_val)
                if merged != current[key]:
                    current[key] = merged
                    changed = True
            elif key == "response_style" and key in current:
                merged = _merge_style(current[key], clean_val)
                if merged != current[key]:
                    current[key] = merged
                    changed = True
            else:
                if current.get(key) != clean_val:
                    current[key] = clean_val
                    changed = True

        if step is not None and touched_keys:
            self.record_fact_activity(user_id, touched_keys, step)

        if not changed and self.path_for(user_id).exists():
            return self.path_for(user_id)
        return self.write_text(user_id, render_profile_markdown(current))

    def _decay_meta_path(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name("decay_meta.json")

    def read_decay_meta(self, user_id: str) -> dict[str, dict[str, int]]:
        """Read deterministic recency/frequency metadata for Bonus B2."""

        path = self._decay_meta_path(user_id)
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_decay_meta(self, user_id: str, meta: dict[str, dict[str, int]]) -> None:
        path = self._decay_meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def record_fact_activity(self, user_id: str, keys: list[str], step: int) -> None:
        """Record a deterministic turn step and increment access/reinforcement count."""

        meta = self.read_decay_meta(user_id)
        for key in keys:
            entry = meta.get(key, {"last_step": step, "hits": 0})
            entry["last_step"] = max(int(entry.get("last_step", step)), step)
            entry["hits"] = int(entry.get("hits", 0)) + 1
            meta[key] = entry
        self._write_decay_meta(user_id, meta)

    def apply_memory_decay(
        self,
        user_id: str,
        current_step: int,
        max_age_steps: int,
        min_hits_to_pin: int = 3,
        protected_keys: tuple[str, ...] = ("name",),
    ) -> list[str]:
        """Prune stale, infrequently reinforced facts from `User.md` (Bonus B2).

        A fact is kept if:
        - its key is in `protected_keys`, OR
        - its reinforcement count `hits >= min_hits_to_pin`, OR
        - its age `current_step - last_step <= max_age_steps`.

        Returns the list of pruned fact keys.
        """

        current = self.facts(user_id)
        if not current:
            return []
        meta = self.read_decay_meta(user_id)
        pruned: list[str] = []
        retained: dict[str, str] = {}

        for key, value in current.items():
            info = meta.get(key, {"last_step": 0, "hits": 1})
            age = current_step - int(info.get("last_step", 0))
            hits = int(info.get("hits", 1))
            if key in protected_keys or hits >= min_hits_to_pin or age <= max_age_steps:
                retained[key] = value
            else:
                pruned.append(key)
                meta.pop(key, None)

        if pruned:
            self.write_text(user_id, render_profile_markdown(retained))
            self._write_decay_meta(user_id, meta)
        return pruned


def render_profile_markdown(facts: dict[str, str]) -> str:
    """Format profile facts into a clean, readable markdown document."""

    lines = ["# User Profile", ""]
    ordered_keys = [k for k in PROFILE_FIELDS if k in facts] + [
        k for k in sorted(facts) if k not in PROFILE_FIELDS
    ]
    for key in ordered_keys:
        lines.append(f"- **{key}**: {facts[key]}")
    return "\n".join(lines) + "\n"


def _merge_comma_items(existing: str, incoming: str) -> str:
    items: list[str] = []
    seen: set[str] = set()
    for raw in (*re.split(r"[,;]|(?:\bvà\b)", existing), *re.split(r"[,;]|(?:\bvà\b)", incoming)):
        part = normalize_text(raw).strip(" .")
        if not part:
            continue
        key = part.casefold()
        if key not in seen:
            seen.add(key)
            items.append(part)
    return ", ".join(items)


def _merge_style(existing: str, incoming: str) -> str:
    ex_cf = existing.casefold()
    in_cf = incoming.casefold()
    if in_cf in ex_cf:
        return existing
    if ex_cf in in_cf:
        return incoming
    return _merge_comma_items(existing, incoming)


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    lower = s.casefold()
    return any(cue in lower for cue in _QUESTION_CUES)


def _extract_name(sentence: str) -> str | None:
    for pattern in _NAME_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        tokens = match.group(1).strip().split()
        kept: list[str] = []
        for token in tokens:
            if token.casefold() in _NAME_STOP_WORDS:
                break
            kept.append(token)
        candidate = " ".join(kept).strip(" .,;:!?")
        if candidate:
            return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    # Handle explicit "từ <old> sang <new>" transitions first.
    locs = find_known_locations(sentence)
    if not locs:
        return None
    lower = sentence.casefold()
    if len(locs) >= 2 and ("cập nhật từ" in lower or "chuyển từ" in lower):
        m_transition = re.search(r"(?:cập nhật|chuyển)\s+từ\s+.+?\s+sang\s+(.+)", sentence, re.IGNORECASE)
        if m_transition:
            target_locs = find_known_locations(m_transition.group(1))
            if target_locs:
                return target_locs[0][0]

    for clause in _CLAUSE_SPLIT_RE.split(sentence):
        c_norm = normalize_text(clause)
        if not c_norm:
            continue
        c_lower = c_norm.casefold()
        if any(neg in c_lower for neg in _LOCATION_NEG_CUES):
            continue
        c_locs = find_known_locations(c_norm)
        if not c_locs:
            continue
        if any(pos in c_lower for pos in _LOCATION_POS_CUES):
            return c_locs[-1][0]
    return None


def _extract_profession(sentence: str) -> str | None:
    for clause in _CLAUSE_SPLIT_RE.split(sentence):
        c_norm = normalize_text(clause)
        if not c_norm:
            continue
        c_lower = c_norm.casefold()
        if any(neg in c_lower for neg in _PROFESSION_NEG_CUES):
            continue
        for pattern in _PROFESSION_PATTERNS:
            match = pattern.search(c_norm)
            if not match:
                continue
            cand = _PROFESSION_TRIM_RE.sub("", match.group(1)).strip(" .,;:!?")
            if not cand:
                continue
            first_word = cand.casefold().split()[0]
            if first_word in _PROFESSION_INVALID_PREFIXES:
                continue
            # Avoid extracting pure locations when clause says "chuyển sang sống ở Huế"
            if cand.casefold().startswith(("sống ở", "ở ")):
                continue
            return cand
    return None


def _extract_response_style(sentence: str) -> str | None:
    lower = sentence.casefold()
    if any(skip in lower for skip in ("hỏi lại về style", "nhắc lại style", "nhớ luôn style")):
        return None
    style_cues = (
        "style trả lời",
        "kiểu trả lời",
        "trả lời ngắn gọn",
        "trả lời thành",
        "trả lời theo dạng",
        "giải thích ngắn gọn",
        "3 bullet",
        "bullet ngắn",
    )
    if not any(cue in lower for cue in style_cues):
        return None
    parts: list[str] = []
    if "ngắn gọn" in lower:
        parts.append("ngắn gọn")
    if "rõ ý" in lower:
        parts.append("rõ ý")
    if "3 bullet" in lower:
        parts.append("3 bullet")
    elif "bullet" in lower:
        parts.append("bullet ngắn")
    if "ví dụ thực chiến" in lower:
        parts.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in lower:
        parts.append("có ví dụ thực tế")
    if "trade-off" in lower:
        parts.append("nhấn trade-off")
    if parts:
        return ", ".join(parts)
    m = re.search(r"(?:trả lời|giải thích)\s+((?:ngắn gọn|thành|theo dạng)[^.;!?]+)", sentence, re.IGNORECASE)
    if m:
        phrase = normalize_text(m.group(1)).strip(" .,;:")
        if phrase and "mình thích" not in phrase.casefold():
            return phrase
    return None


def _extract_favorite_drink(sentence: str) -> str | None:
    m = re.search(r"đồ uống yêu thích(?:\s+của mình)?\s+là\s+([^,.;!?]+)", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1)).strip(" .")
    m = re.search(r"(?:vẫn\s+)?uống\s+(cà phê[^,.;!?]*|trà[^,.;!?]*)", sentence, re.IGNORECASE)
    if m:
        val = re.sub(r"\s+(?:như cũ|nhưng|mỗi|rồi)\b.*$", "", m.group(1), flags=re.IGNORECASE)
        val = normalize_text(val).strip(" .")
        if val:
            return val
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    m = re.search(r"món ăn yêu thích(?:\s+của mình)?\s+là\s+([^,.;!?]+)", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1)).strip(" .")
    m = re.search(r"ăn\s+([^,.;!?]+?)\s+và thấy đúng là món ruột", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1)).strip(" .")
    return None


def _extract_pet(sentence: str) -> str | None:
    m = re.search(r"(?:mình|tôi)\s+nuôi\s+(?:một\s+)?([^,.;!?]+)", sentence, re.IGNORECASE)
    if m:
        return normalize_text(m.group(1)).strip(" .")
    return None


def _extract_interests(sentence: str) -> str | None:
    patterns = (
        re.compile(r"(?:mình|tôi)\s+(?:vẫn\s+)?thích\s+([^.;!?]+)", re.IGNORECASE),
        re.compile(r"(?:mình|tôi)\s+đang\s+quan tâm(?:\s+nhiều)?\s+đến\s+([^.;!?]+)", re.IGNORECASE),
    )
    for pat in patterns:
        m = pat.search(sentence)
        if not m:
            continue
        raw = normalize_text(m.group(1)).strip(" .")
        lower = raw.casefold()
        # Skip non-interest meta statements like "câu trả lời..." or "tin này..."
        if any(skip in lower for skip in ("tin này", "kiểu khái quát", "so sánh giữa", "markdown vì", "cách giải thích")):
            continue
        # Keep only concise interest lists (e.g., Python, AI, MLOps, chạy bộ...)
        if any(kw in lower for kw in ("python", "ai", "mlops", "rag", "agent", "benchmark", "chạy bộ", "lo-fi")):
            raw = re.sub(r"\s+và cách (?:giải thích|trình bày).*$", "", raw, flags=re.IGNORECASE)
            return normalize_text(raw).strip(" .,")
    return None


def _sentence_confidence(sentence: str) -> float:
    """Assign deterministic extraction confidence in [0.0, 1.0] for Bonus B1."""

    lower = normalize_text(sentence).casefold()
    if any(cue in lower for cue in _HEDGE_CUES):
        return 0.45
    if any(cue in lower for cue in _CORRECTION_CUES):
        return 0.95
    return 0.90


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts together with deterministic confidence scores (Bonus B1).

    - Low confidence (0.45): tentative/hedged statements ("có lẽ", "hình như", "chưa chắc"...).
    - High confidence (0.90): direct factual assertions.
    - Very high confidence (0.95): explicit corrections ("đính chính", "chuyển sang"...).
    """

    scored: dict[str, tuple[str, float]] = {}

    def _put(key: str, value: str, conf: float, merge_fn=None) -> None:
        if key in scored and merge_fn is not None:
            prev_val, prev_conf = scored[key]
            scored[key] = (merge_fn(prev_val, value), max(prev_conf, conf))
        elif key not in scored or conf >= scored[key][1]:
            scored[key] = (value, conf)

    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        conf = _sentence_confidence(sentence)

        name = _extract_name(sentence)
        if name:
            _put("name", name, conf)

        location = _extract_location(sentence)
        if location:
            _put("location", location, conf)

        profession = _extract_profession(sentence)
        if profession:
            _put("profession", profession, conf)

        style = _extract_response_style(sentence)
        if style:
            _put("response_style", style, conf, _merge_style)

        drink = _extract_favorite_drink(sentence)
        if drink:
            _put("favorite_drink", drink, conf)

        food = _extract_favorite_food(sentence)
        if food:
            _put("favorite_food", food, conf)

        pet = _extract_pet(sentence)
        if pet:
            _put("pet", pet, conf)

        interests = _extract_interests(sentence)
        if interests:
            _put("interests", interests, conf, _merge_comma_items)

    return scored


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable user profile facts from raw Vietnamese user text.

    Ignores questions, filters noise (meeting trips, jokes), and respects corrections.
    """

    return {
        key: value
        for key, (value, _conf) in extract_profile_updates_with_confidence(message).items()
    }


def _truncate_snippet(text: str, max_chars: int = 90) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving stable facts."""

    if not messages or max_items <= 0:
        return ""

    fact_bullets: list[str] = []
    other_bullets: list[str] = []
    seen_facts: set[str] = set()
    seen_other: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        # Carry forward pre-summarized lines when compacting repeatedly.
        if role == "summary":
            for raw_line in str(msg.get("content", "")).splitlines():
                line = normalize_text(raw_line).lstrip("- ").strip()
                if not line:
                    continue
                key = line.casefold()
                if line.startswith("[fact]"):
                    if key not in seen_facts:
                        seen_facts.add(key)
                        fact_bullets.append(line)
                elif key not in seen_other:
                    seen_other.add(key)
                    other_bullets.append(line)
            continue

        if role == "user":
            facts = extract_profile_updates(content)
            for f_key, f_val in facts.items():
                bullet = f"[fact] {f_key}: {f_val}"
                b_key = bullet.casefold()
                if b_key not in seen_facts:
                    seen_facts.add(b_key)
                    fact_bullets.append(bullet)

        snippet = f"{role}: {_truncate_snippet(content)}"
        s_key = snippet.casefold()
        if s_key not in seen_other:
            seen_other.add(s_key)
            other_bullets.append(snippet)

    # Always prioritize preserved stable facts, then fill remaining slots with most recent context.
    selected: list[str] = fact_bullets[:max_items]
    remaining = max_items - len(selected)
    if remaining > 0:
        selected.extend(other_bullets[-remaining:])

    return "\n".join(f"- {item}" for item in selected)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long conversation threads.

    - Keeps up to `keep_messages` most recent messages in full.
    - Compacts older messages into a rolling summary when estimated context exceeds `threshold_tokens`.
    - Tracks per-thread compaction counts independently.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary = str(entry["summary"])
        total_tokens = estimate_tokens(summary) + sum(
            estimate_tokens(m["content"]) for m in messages
        )

        keep = max(0, self.keep_messages)
        if total_tokens > self.threshold_tokens and len(messages) > keep:
            if keep > 0:
                older = messages[:-keep]
                recent = messages[-keep:]
            else:
                older = list(messages)
                recent = []

            to_summarize: list[dict[str, str]] = []
            if summary.strip():
                to_summarize.append({"role": "summary", "content": summary})
            to_summarize.extend(older)

            entry["summary"] = summarize_messages(to_summarize)
            entry["messages"] = recent
            entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        entry = self.state[thread_id]
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
