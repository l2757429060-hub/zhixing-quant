"""q-784 供给口径对账单测（纯标准库 + pytest）。

覆盖验收要求的三类，另加两条容易复发的口径差：
1. 一致：health claimable == next 过闸条数、next 发的就是本地判据第一条 → rc 0
2. 差一条：一条被别的存活 pid 预留（slots）→ left 行归因、rc 1
3. 解析失败：health 文本/next 首行读不出来 → ParseError（main 映射 rc 2）
4. 文件闸口径差：health 只比字面相等、next 认目录前缀 → 归因 files
5. next 多给：health 不算而 next 可发（right 方向）也要报，不许只查单边
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "supply_health_vs_next.py"


def _load():
    spec = importlib.util.spec_from_file_location("supply_health_vs_next", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["supply_health_vs_next"] = mod
    spec.loader.exec_module(mod)
    return mod


shv = _load()

HEALTH_OK = ("待办池缓冲：可立即发放 2/8（open 可发 0 + 队列待开工 2，open 4，queued 6，blocked 0）\n"
             "VERDICT OK｜claimable 2｜refillable 0｜ready 2/8\n"
             "OK 缓冲够用\n")

AT = "2026-12-08T04:30:00"


def item(tid: str, *, priority: int = 3, created_at: str = "2026-12-08T01:00:00",
         files: list[str] | None = None, **kw) -> dict:
    base = {"id": tid, "status": "pending", "title": f"{tid} 标题", "priority": priority,
            "created_at": created_at, "files": files or [f"{tid}.py"]}
    base.update(kw)
    return base


def gate(items, *, busy=None, reserved=None, gone=None, overlaps=None, not_yet=None):
    return shv.gate_rows(
        items, at=AT, by="tick:probe",
        busy=set() if busy is None else busy,
        reserved=reserved or {},
        gone=gone or (lambda _i: False),
        real_files=lambda files: [str(f) for f in (files or [])],
        overlaps=overlaps or (lambda mine, theirs: mine == theirs),
        not_yet=not_yet or (lambda _i: None),
    )


def test_parse_health_text_ok():
    h = shv.parse_health_text(HEALTH_OK)
    assert h == {"ready": 2, "floor": 8, "verdict": "OK", "claimable": 2, "refillable": 0}


@pytest.mark.parametrize("text", ["", "队列：{'pending': 3}", "VERDICT OK｜claimable 2｜refillable 0"])
def test_parse_health_text_fails_loudly(text):
    with pytest.raises(shv.ParseError):
        shv.parse_health_text(text)


def test_parse_next_text_id_and_empty():
    assert shv.parse_next_text("q-792\n标题\nPROBE: dry-run 只读\n") == "q-792"
    assert shv.parse_next_text("EMPTY\n（未到点 2 条不计：q-1@defer_until）\n") is None
    with pytest.raises(shv.ParseError):
        shv.parse_next_text("CONFLICT q-784｜文件重叠\n")


def test_consistent_two_sides_zero_diff_rc0():
    items = [item("q-1", priority=2), item("q-2", priority=3)]
    rows = gate(items)
    payload = shv.assemble(["q-1", "q-2"], rows, by="tick:probe", at=AT)
    rc, notes = shv.judge({"claimable": 2}, payload["order"][0], payload)
    assert payload["order"] == ["q-1", "q-2"]  # priority 2 在前
    assert rc == 0 and notes == []


def test_reserved_slots_is_one_diff_and_attributed():
    items = [item("q-1"), item("q-2")]
    rows = gate(items, reserved={"q-2": 555})
    payload = shv.assemble(["q-1", "q-2"], rows, by="tick:probe", at=AT)
    rc, notes = shv.judge({"claimable": 2}, "q-1", payload)
    assert rc == 1
    assert [r["id"] for r in payload["left"]] == ["q-2"]
    assert payload["left"][0]["reason"].startswith("slots:")
    assert "555" in payload["left"][0]["reason"]
    assert any("health 说可发、next 不给：1 条" in n for n in notes)


def test_files_gate_diff_between_literal_and_prefix():
    """health 只比字面相等；next 认目录前缀——同一份队列两边能算出不同结果。"""
    items = [item("q-1", files=["strategy_lab/e01/base.py"]), item("q-2", files=["ops/x.py"])]

    def overlaps(mine, theirs):
        if mine == theirs:
            return True
        return any(o.endswith("/") and t.startswith(o) for o, t in ((mine, theirs), (theirs, mine)))

    rows = gate(items, busy={"strategy_lab/"}, overlaps=overlaps)
    payload = shv.assemble(["q-1", "q-2"], rows, by="tick:probe", at=AT)
    # health 按字面比不相等 → 把 q-1 算成可发；next 按前缀 → q-1 被挡
    rc, notes = shv.judge({"claimable": 2}, "q-2", payload)
    assert rc == 1
    assert payload["left"][0]["id"] == "q-1"
    assert payload["left"][0]["reason"].startswith("files:")
    assert "strategy_lab/" in payload["left"][0]["reason"]


def test_defer_until_future_stays_out_of_both_sides():
    items = [item("q-1", defer_until="2026-12-08T22:40:00"), item("q-2")]

    def not_yet(it):
        return "defer_until" if it.get("defer_until") else None

    rows = gate(items, not_yet=not_yet)
    payload = shv.assemble(["q-2"], rows, by="tick:probe", at=AT)
    rc, notes = shv.judge({"claimable": 1}, "q-2", payload)
    assert payload["rows"][0]["reason"].startswith("defer_until:未到点")
    assert rc == 0 and notes == []


def test_next_only_direction_is_reported():
    """只查单边会放过「next 能给、health 不算」的口径差，right 方向也要报。"""
    rows = gate([item("q-1"), item("q-2")])
    payload = shv.assemble(["q-1"], rows, by="tick:probe", at=AT,
                           health_reasons={"q-2": "files 与在跑任务相交（a.py）"})
    rc, notes = shv.judge({"claimable": 1}, "q-1", payload)
    assert [r["id"] for r in payload["right"]] == ["q-2"]
    assert payload["right"][0]["health_reason"].startswith("files")
    assert rc == 1


def test_next_empty_while_local_says_eligible_is_a_diff():
    rows = gate([item("q-1")])
    payload = shv.assemble(["q-1"], rows, by="tick:probe", at=AT)
    rc, notes = shv.judge({"claimable": 1}, None, payload)
    assert rc == 1
    assert any("EMPTY" in n for n in notes)


def test_duplicate_ids_count_once():
    rows = gate([item("q-1"), item("q-1")])
    assert [r["id"] for r in rows] == ["q-1"]
    assert rows[0]["reason"].startswith("duplicate:")


def test_judge_returns_2_when_health_unparsed():
    rc, _ = shv.judge(None, "q-1", {"left": [], "right": [], "order": ["q-1"],
                                    "missing": [], "health_ids": ["q-1"]})
    assert rc == 2


def test_health_text_vs_view_count_mismatch_is_a_diff():
    rows = gate([item("q-1")])
    payload = shv.assemble(["q-1", "q-2"], rows, by="tick:probe", at=AT)
    rc, notes = shv.judge({"claimable": 3}, "q-1", payload)
    assert rc == 1
    assert any("不一致" in n for n in notes)
