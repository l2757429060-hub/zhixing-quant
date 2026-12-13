"""逐 tick 决策归口的判定规则（ops/tick_triage.py）。

用户 2026-12-07 的要求：每轮运维要把「需要我做决定」和「你自动帮我决定」分开报。
误报比漏报更伤——把研究任务标成「需你拍板」，用户会以为系统天天在等他，
所以这里重点测「不该进 A 的都别进」。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops"))

import tick_triage as T  # noqa: E402


def item(title: str, *, files=None, accept=None, note="", status="pending") -> dict:
    return {
        "id": "q-999", "title": title, "files": files or [],
        "accept": accept or [], "note": note, "status": status, "priority": 3,
    }


def test_踩到实盘必须人拍板():
    cls, why = T.classify(item("把选股结果接到实盘下单"))
    assert cls == "A" and "实盘" in why


def test_真实盘口不算实盘():
    cls, _ = T.classify(item("1 tick 假设在真实盘口还成不成立"))
    assert cls == "B"


def test_不许删历史是约束不是动作():
    cls, _ = T.classify(item("核验 archive_not_found 记录",
                              accept=["不许删历史，只补记录"]))
    assert cls == "B"


def test_碰生产策略文件必须人拍板():
    cls, why = T.classify(item("给因子加一层平滑", files=["strategy/factors.py"]))
    assert cls == "A" and "strategy/" in why


def test_blocked积压归人():
    cls, why = T.classify({"id": "b-020", "status": "blocked",
                           "title": "position_size 口径", "accept": []}, backlog=True)
    assert cls == "A" and "blocked" in why


def test_纯运维改动归自动():
    cls, why = T.classify(item("修 status 口径并加单测",
                               files=["ops/dispatcher.py", "tests/test_dispatcher.py"]))
    assert cls == "B" and "运维改进" in why


def test_渲染必须有两条分开的段():
    rows = [
        {"kind": "tick", "id": "q-1", "status": "in_progress", "title": "修口径",
         "cls": "B", "why": "运维改进", "priority": 2, "claimed_by": "", "note": ""},
        {"kind": "backlog", "id": "b-1", "status": "blocked", "title": "要不要改口径",
         "cls": "A", "why": "blocked", "priority": 2, "claimed_by": "", "note": ""},
    ]
    text = T.render(rows)
    assert "需你拍板（1）" in text and "我自动拍（1）" in text
    assert text.index("需你拍板") < text.index("我自动拍")


def test_头部数字以台账为准():
    rows = [
        {"kind": "backlog", "id": "b-1", "status": "blocked", "title": "本地判 A",
         "cls": "A", "why": "blocked", "priority": 2, "claimed_by": "", "note": ""},
    ]
    # 台账说待你 5，本地分类只数到 1 → 头部必须报台账口径 5
    text = T.render(rows, ledger={"open_a": 5}, tally_line_str="决策：待你 5（有数据 1｜取证中 3｜无需AB 1）｜我自动 0｜漏账 0")
    assert "需你拍板（5）" in text
    assert "决策：待你 5" in text


def test_台账模块失败时降级本地计数(monkeypatch):
    import sys
    broken = type("BrokenLedger", (), {})()
    monkeypatch.setitem(sys.modules, "decision_ledger", broken)
    ledger, line, ledger_a = T._ledger()
    assert ledger is None and line is None and ledger_a == []
    rows = [
        {"kind": "backlog", "id": "b-1", "status": "blocked", "title": "本地判 A",
         "cls": "A", "why": "blocked", "priority": 2, "claimed_by": "", "note": ""},
    ]
    text = T.render(rows)  # 不抛异常，退回本地计数 1
    assert "需你拍板（1）" in text


def test_否定式约束不算红线的证据_只读回测():
    """2026-12-07 11:20 实拍：accept 写「只读回测产物，不改策略与默认」的研究任务
    被「改策略」三字误报成 A 类，patrol 每小时 rc=2、抬出两条假「需你拍板」。"""
    item = {
        "id": "q-434",
        "title": "分年份 bootstrap：整窗净超额为正的概率与所需样本长度",
        "files": ["research/alpha_significance_boot.py"],
        "accept": ["只读回测产物，不改策略与默认"],
    }
    cls, why = T.classify(item)
    assert cls == "B", why
