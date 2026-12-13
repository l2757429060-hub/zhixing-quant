"""q-642 供给口径对账的纯函数单测（不碰真队列、不写盘）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import supply_gate_recon as R  # noqa: E402

AT = "2026-12-07T17:30:00"


def item(tid, *, status="pending", files=None, prio=2, holder_pid=None, claimed_at=None,
         first_sight_present=None, **kw):
    row = {"id": tid, "title": f"T-{tid}", "priority": prio, "status": status,
           "files": files or [], "holder_pid": holder_pid, "claimed_at": claimed_at}
    if first_sight_present is not None:
        row["files_at_first_sight"] = {"at": "2026-12-07T16:00:00",
                                       "present": first_sight_present}
    row.update(kw)
    return row


def gate(running, *, cap=8, exists=None, reserved=()):
    return R.Gate(running=running, at=AT, cap=cap,
                  exists=exists or (lambda p: True), reserved_ids=set(reserved))


def test_real_files_strips_placeholders():
    assert R.real_files(["none", "", " scripts/a.py", "—"]) == ["scripts/a.py"]
    assert R.placeholder_only(["none", "-"]) is True
    assert R.placeholder_only([]) is False          # 真空声明 ≠ 占位词
    assert R.placeholder_only(["scripts/a.py"]) is False


def test_overlaps_handles_directory_declarations():
    assert R.overlaps("scripts/", "scripts/a.py")
    assert R.overlaps("scripts/a.py", "scripts/a.py")
    assert not R.overlaps("scripts/a.py", "scripts/b.py")
    assert not R.overlaps("scripts/", "scripts_old/a.py")


def test_normal_candidate_no_false_alarm():
    """两条都声明 files 且不重叠：两边都放行，不许误判。"""
    data = {"items": [item("q-100", status="in_progress", files=["scripts/a.py"]),
                      item("q-200", files=["scripts/b.py"])]}
    rows = R.reconcile(data, gate(data["items"][:1]))
    assert rows[0]["class"] == "AGREE_CLAIMABLE"
    assert R.summary(rows)["overcount"] == []


def test_empty_lease_overcounts_supply():
    """在跑条目 files 为空：发放侧不算它占文件，认领侧按独占 → 供给高估。"""
    data = {"items": [item("q-100", status="in_progress", files=[]),
                      item("q-200", files=["scripts/b.py"])]}
    g = gate(data["items"][:1])
    rows = R.reconcile(data, g)
    assert rows[0]["supply_says"] is True                 # pick 会把它发出去
    assert rows[0]["gate_says"] == "BLOCK_FILE"           # claim 会 rc=6
    assert rows[0]["class"] == "SUPPLY_OVERCOUNT"
    assert R.exclusive_holders(data["items"][:1]) == ["q-100"]


def test_placeholder_lease_does_not_block():
    """files=['none'] 是「这轮不动文件」，不按独占挡人（q-611 口径）。"""
    data = {"items": [item("q-100", status="in_progress", files=["none"]),
                      item("q-200", files=["scripts/b.py"])]}
    g = gate(data["items"][:1])
    assert R.exclusive_holders(data["items"][:1]) == []
    assert R.gate_verdict(data["items"][1], g)[0] == "CLAIMABLE"


def test_ghost_object_counts_into_supply():
    """对象已不存在的候选：发放侧仍发（还没被标 stale），认领侧判 BLOCK_OBJECT。"""
    data = {"items": [item("q-300", files=["tmp/gone.py"], first_sight_present=["tmp/gone.py"])]}
    g = gate([], exists=lambda p: False)
    rows = R.reconcile(data, g)
    assert rows[0]["gate_says"] == "BLOCK_OBJECT"
    assert rows[0]["supply_says"] is True
    assert rows[0]["class"] == "SUPPLY_OVERCOUNT"


def test_first_sight_all_missing_is_not_ghost():
    """首见就全缺的是「要新建的产物」，不算对象缺失。"""
    it = item("q-301", files=["scripts/new.py"])
    assert R.missing_object(it, lambda p: False) is None


def test_object_stale_marker_resurrects_when_file_back():
    data = {"items": [item("q-302", files=["scripts/a.py"], object_stale_files=["scripts/a.py"])]}
    assert "q-302" not in R.supply_view(data, AT)     # 标记还在、文件仍缺 → 不发
    data["items"][0]["object_stale_files"] = []
    assert "q-302" in R.supply_view(data, AT)         # 标记清掉 → 复活


def test_capacity_gap_is_supply_overcount():
    """容量满时 pick 仍会发（pick 没有容量闸），claim 会 rc=7。"""
    running = [item(f"q-9{i}", status="in_progress", files=[f"scripts/f{i}.py"]) for i in range(2)]
    data = {"items": running + [item("q-400", files=["scripts/new.py"])]}
    g = gate(running, cap=2)
    rows = R.reconcile(data, g)
    assert rows[0]["gate_says"] == "BLOCK_CAPACITY"
    assert rows[0]["supply_says"] is True


def test_deferred_not_advertised():
    data = {"items": [item("q-500", files=["scripts/a.py"], defer_until="2026-12-07T22:40")]}
    rows = R.reconcile(data, gate([]))
    assert rows[0]["supply_says"] is False
    assert rows[0]["class"] == "BOTH_BLOCK"
    assert R.gate_verdict(data["items"][0], gate([]))[0] == "BLOCK_NOT_YET"


def test_reserved_candidate_blocked_on_gate_side_only():
    data = {"items": [item("q-600", files=["scripts/a.py"])]}
    g = gate([], reserved=["q-600"])
    assert R.reconcile(data, g, ["q-600"])[0]["class"] == "BOTH_BLOCK"


def test_overlapping_files_not_advertised():
    data = {"items": [item("q-700", status="in_progress", files=["scripts/"]),
                      item("q-701", files=["scripts/x.py"])]}
    g = gate(data["items"][:1])
    assert R.reconcile(data, g)[0]["supply_says"] is False
    assert R.reconcile(data, g)[0]["gate_says"] == "BLOCK_FILE"


def test_lease_rows_flag_hard_line_and_missing_keys():
    data = {"items": [item("q-800", status="in_progress", claimed_at="2026-12-07T15:00:00"),
                      item("q-801", status="in_progress", files=["scripts/a.py"],
                           claimed_at="2026-12-07T17:00:00", holder_pid=4242)]}
    rows = {r["id"]: r for r in R.lease_rows(data, AT, lambda p: True)}
    assert rows["q-800"]["age_min"] == pytest.approx(150.0)
    assert rows["q-800"]["over_hard_line"] is True
    assert "files 未声明" in rows["q-800"]["missing_keys"]
    assert "holder_pid 缺" in rows["q-800"]["missing_keys"]
    assert rows["q-801"]["over_hard_line"] is False
    assert rows["q-801"]["missing_keys"] == []


def test_cli_reports_and_returns_zero(tmp_path):
    q = tmp_path / "q.json"
    q.write_text('{"items": [{"id": "q-900", "status": "in_progress", "files": [], '
                 '"title": "x", "priority": 3}]}', encoding="utf-8")
    rep = tmp_path / "rep.md"
    rc = R.main(["--queue", str(q), "--at", AT, "--write-report", str(rep)])
    assert rc == 0
    text = rep.read_text(encoding="utf-8")
    assert "q-900" in text and "硬线" in text


def test_cli_missing_queue_returns_2(tmp_path):
    assert R.main(["--queue", str(tmp_path / "nope.json"), "--at", AT]) == 2
