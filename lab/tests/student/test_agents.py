from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated LabConfig pointing state_dir into tmp_path with a low compact threshold."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, edited once, isolated per user, and path-contained."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("hiep") == ""
    assert store.file_size("hiep") == 0

    written_path = store.write_text("hiep", "# User Profile\n\n- **location**: Huế và Huế\n")
    assert written_path == store.path_for("hiep")
    assert written_path.exists()
    assert store.file_size("hiep") > 0

    assert store.edit_text("hiep", "Huế", "Đà Nẵng") is True
    content = store.read_text("hiep")
    assert "Đà Nẵng và Huế" in content
    assert store.edit_text("hiep", "chuỗi không tồn tại", "X") is False

    # Separate user must not share file content.
    store.write_text("other_user", "# User Profile\n\n- **location**: Cần Thơ\n")
    assert "Cần Thơ" not in store.read_text("hiep")
    assert "Đà Nẵng" not in store.read_text("other_user")

    # Unsafe user_id must not escape root_dir.
    with pytest.raises(ValueError):
        store.path_for("../../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, keep recent messages, and isolate other threads."""

    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages,
    )

    manager.append("thread_long", "user", "Mình tên là Minh Quân.")
    for idx in range(8):
        manager.append(
            "thread_long",
            "user",
            f"Bối cảnh dự án dài để kiểm tra compact memory lặp lại nhiều lần. " * 6 + str(idx),
        )
    manager.append("thread_long", "user", "Tin nhắn gần nhất 1")
    manager.append("thread_long", "assistant", "Tin nhắn gần nhất 2")

    ctx = manager.context("thread_long")
    assert manager.compaction_count("thread_long") >= 1
    assert ctx["compactions"] == manager.compaction_count("thread_long")
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert "minh quân" in _norm(ctx["summary"])
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất 1"},
        {"role": "assistant", "content": "Tin nhắn gần nhất 2"},
    ]

    # Another thread must remain independent.
    manager.append("thread_short", "user", "Chào bạn")
    assert manager.compaction_count("thread_short") == 0
    assert manager.context("thread_short")["messages"] == [{"role": "user", "content": "Chào bạn"}]


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced remembers across fresh instances/threads while Baseline forgets across threads."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Minh Quân. Mình đang sống ở Quy Nhơn và làm data engineer."
    baseline.reply("quan", "session_1", intro)
    advanced.reply("quan", "session_1", intro)

    # Baseline remembers in same thread, forgets in fresh thread, and creates no User.md.
    same_thread = _norm(baseline.reply("quan", "session_1", "Mình tên gì?")["response"])
    fresh_baseline = _norm(baseline.reply("quan", "session_2", "Mình tên gì và đang ở đâu?")["response"])
    assert "minh quân" in same_thread
    assert "minh quân" not in fresh_baseline
    assert baseline.memory_file_size("quan") == 0

    # New AdvancedAgent instance pointing to same state_dir recalls persisted facts in a fresh thread.
    restarted = AdvancedAgent(cfg, force_offline=True)
    fresh_advanced = _norm(
        restarted.reply("quan", "session_2", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"]
    )
    assert "minh quân" in fresh_advanced
    assert "quy nhơn" in fresh_advanced
    assert "data engineer" in fresh_advanced
    assert restarted.memory_file_size("quan") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt token load of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(24):
        turn = ("Phân tích kiến trúc hệ thống bộ nhớ cho AI agent trên luồng dài. " * 8) + f"#{idx}"
        baseline.reply("stress_user", "long_thread", turn)
        advanced.reply("stress_user", "long_thread", turn)

    assert advanced.compaction_count("long_thread") > 0
    assert baseline.compaction_count("long_thread") == 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_out_of_dataset_correction_and_noise_isolation(tmp_path: Path) -> None:
    """Extra case outside dataset: verify correction, noise filtering, and multi-user isolation."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("u_quan", "t1", "Mình tên là Minh Quân. Mình ở Cần Thơ và đang làm data engineer.")
    agent.reply("u_quan", "t1", "Mình không còn ở Cần Thơ, giờ chuyển sang sống ở Quy Nhơn.")
    agent.reply("u_quan", "t1", "Mình không còn làm data engineer nữa, giờ chuyển sang AI engineer.")
    agent.reply("u_quan", "t1", "Singapore chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u_quan", "t1", "CEO chỉ là câu đùa, nghề của mình vẫn là AI engineer.")
    agent.reply("u_quan", "t2", "Mình có sống ở Cần Thơ không?")

    # Second user should remain completely isolated.
    agent.reply("u_other", "t3", "Mình tên là Thu Hà. Mình ở Hải Phòng.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(restarted.reply("u_quan", "t_fresh", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "quy nhơn" in ans and "ai engineer" in ans
    assert "cần thơ" not in ans and "singapore" not in ans
    assert "data engineer" not in ans and "ceo" not in ans
    assert "hải phòng" not in ans and "thu hà" not in ans
