from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import extract_profile_updates_with_confidence


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _make_config(tmp_path: Path, *, confidence_threshold: float = 0.7):
    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
        confidence_threshold=confidence_threshold,
    )


def test_bonus_b1_confidence_threshold_before_and_after(tmp_path: Path) -> None:
    """B1: compare confidence_threshold=0.0 (unfiltered) vs 0.7 (filtered) on low/high confidence."""

    low_conf_msg = "Có lẽ mình sẽ chuyển sang sống ở Hải Phòng."
    high_conf_msg = "Mình không còn ở Huế, giờ chuyển sang sống ở Đà Nẵng."

    low_scored = extract_profile_updates_with_confidence(low_conf_msg)
    high_scored = extract_profile_updates_with_confidence(high_conf_msg)
    assert low_scored["location"][0] == "Hải Phòng" and low_scored["location"][1] < 0.7
    assert high_scored["location"][0] == "Đà Nẵng" and high_scored["location"][1] >= 0.7

    # BEFORE: threshold=0.0 accepts tentative low-confidence speculation and overwrites true location.
    unfiltered = AdvancedAgent(_make_config(tmp_path / "before", confidence_threshold=0.0), force_offline=True)
    unfiltered.reply("u1", "t1", "Mình đang sống ở Huế.")
    unfiltered.reply("u1", "t1", low_conf_msg)
    ans_before = _norm(unfiltered.reply("u1", "t_recall", "Hiện tại mình đang ở đâu?")["response"])
    assert "hải phòng" in ans_before

    # AFTER: threshold=0.7 rejects low-confidence speculation and preserves true location.
    filtered = AdvancedAgent(_make_config(tmp_path / "after", confidence_threshold=0.7), force_offline=True)
    filtered.reply("u1", "t1", "Mình đang sống ở Huế.")
    filtered.reply("u1", "t1", low_conf_msg)
    assert "location" in filtered.last_rejected_low_confidence.get("u1", {})
    ans_after_low = _norm(filtered.reply("u1", "t_recall_1", "Hiện tại mình đang ở đâu?")["response"])
    assert "huế" in ans_after_low and "hải phòng" not in ans_after_low

    # High-confidence explicit correction (>= 0.7) still updates User.md properly.
    filtered.reply("u1", "t2", high_conf_msg)
    ans_after_high = _norm(filtered.reply("u1", "t_recall_2", "Hiện tại mình đang ở đâu?")["response"])
    assert "đà nẵng" in ans_after_high and "huế" not in ans_after_high


def test_bonus_b2_controlled_memory_decay_and_tradeoff(tmp_path: Path) -> None:
    """B2: deterministic step/frequency decay shrinks User.md, keeps pinned facts, and shows forgetting risk."""

    turns = [
        "Mình tên là Minh Quân. Mình ở Huế. Món ăn yêu thích là mì Quảng. Mình nuôi một bé corgi tên Bơ.",
        "Hôm nay mình vẫn ở Huế làm việc bình thường.",
        "Cuối tuần này mình vẫn ở Huế đọc tài liệu.",
        "Hôm nay trời khá mát và dễ chịu.",
        "Mình vừa đọc xong một bài viết về kiến trúc hệ thống.",
        "Buổi chiều mình sẽ chuẩn bị slide thuyết trình.",
        "Tối nay mình định nghe nhạc thư giãn một chút.",
        "Tuần tới dự án sẽ bắt đầu giai đoạn kiểm thử.",
        "Cảm ơn bạn đã ghi nhận chuỗi nhật ký này.",
    ]

    # Control: decay OFF
    no_decay = AdvancedAgent(
        _make_config(tmp_path / "no_decay"),
        force_offline=True,
        enable_decay=False,
    )
    # Treatment: decay ON (prune facts with age > 5 steps unless protected or reinforced >= 3 times)
    with_decay = AdvancedAgent(
        _make_config(tmp_path / "with_decay"),
        force_offline=True,
        enable_decay=True,
        decay_max_age_steps=5,
        decay_min_hits_to_pin=3,
    )

    for turn in turns:
        no_decay.reply("quan", "t_main", turn)
        with_decay.reply("quan", "t_main", turn)

    # 1. Decay reduces persisted User.md size compared to no-decay control.
    assert 0 < with_decay.memory_file_size("quan") < no_decay.memory_file_size("quan")

    # 2. Protected key (`name`) and frequently reinforced fact (`location`, hits=3) survive decay.
    ans_core = _norm(
        with_decay.reply("quan", "t_recall_core", "Mình tên gì và hiện tại đang ở đâu?")["response"]
    )
    assert "minh quân" in ans_core and "huế" in ans_core

    # 3. Infrequently mentioned stale facts (`favorite_food`, `pet`) are pruned -> demonstrates false-forgetting risk.
    ans_no_decay = _norm(
        no_decay.reply("quan", "t_recall_stale", "Món ăn yêu thích của mình là gì và mình nuôi con gì?")["response"]
    )
    ans_with_decay = _norm(
        with_decay.reply("quan", "t_recall_stale", "Món ăn yêu thích của mình là gì và mình nuôi con gì?")["response"]
    )
    assert "mì quảng" in ans_no_decay and "corgi" in ans_no_decay
    assert "mì quảng" not in ans_with_decay and "corgi" not in ans_with_decay
