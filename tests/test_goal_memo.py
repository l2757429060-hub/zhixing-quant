"""tests/test_goal_memo.py — 备忘录不能悄悄失效

GOAL.md 的价值全在"每个 tick 真的会读"。只要它被删、被改名、或者 AUTONOMY / ops/README
里的引用被顺手删掉，纪律就静默消失了，而没有任何测试会红。这里把它钉住。
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_goal_memo_exists_and_keeps_user_wording():
    text = _text("GOAL.md")
    assert "最终目标实现系统盈利" in text, "用户原话被改写了"
    assert "不许改写" in text, "缺少'原话不许改写'的约束"


def test_goal_memo_states_both_reading_points():
    text = _text("GOAL.md")
    assert "开工前" in text or "开工先读" in text
    assert "收尾" in text
    assert text.count("读一遍") + text.count("读两次") >= 1


def test_goal_memo_keeps_the_no_busywork_rule():
    """核心防自欺条款：A 级证据不增长时，工程指标不算进展。"""
    text = _text("GOAL.md")
    assert "A 没有增长时" in text
    assert "不算进展" in text


def test_tick_docs_point_at_goal_memo():
    assert "GOAL.md" in _text("AUTONOMY.md"), "AUTONOMY §5 的持续回路没有引用 GOAL.md"
    assert "GOAL.md" in _text("ops/README.md"), "tick 流程没有引用 GOAL.md"


def test_goal_memo_does_not_claim_profit():
    """备忘录本身也不能写'可盈利'——AUTONOMY §1.3。"""
    text = _text("GOAL.md")
    for bad in ("可以实盘", "已实现盈利", "确认盈利"):
        assert bad not in text
