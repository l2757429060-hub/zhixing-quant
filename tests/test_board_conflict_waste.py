"""tests/test_board_conflict_waste.py — board 冲突白干账的分类口径（q-838）。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "bcw_under_test", ROOT / "scripts" / "board_conflict_waste.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclass 解析注解需要模块已注册
    spec.loader.exec_module(mod)
    return mod


bcw = _load()


def _row(ts, action, actor, target="", task="", detail=""):
    return json.dumps({"ts": ts, "actor": actor, "task": task, "action": action,
                       "target": target, "detail": detail, "pid": 1, "host": "T"},
                      ensure_ascii=False)


def _journal(tmp_path, rows):
    p = tmp_path / "journal.jsonl"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


def _refused(ts, actor, task, blocker, reason="file_conflict"):
    detail = (f"EVT=claim_fail by={actor} id={task} rc=6 at={ts} "
              f"reason={reason} BUSY {blocker}｜NOT_CLAIMABLE")
    return _row(ts, "claim_refused", actor, target=task, detail=detail)


def _claim(ts, actor, task, rc=0, note=""):
    return _row(ts, "claim", actor, target=task, detail=f"EVT=claim by={actor} id={task} rc={rc} at={ts}｜{note}")


def _done(ts, actor, task, note):
    return _row(ts, "done", actor, target=task, detail=note)


def _fallback(ts, actor, new_id, primary):
    return _row(ts, "fallback", actor, target=new_id,
                detail=f"EVT=fallback by={actor} id={new_id} rc=0 at={ts} reason=primary={primary} rc=6")


# ---------------------------------------------------------------- 三类样本

def test_switch_ok_换活成功(tmp_path):
    """撞了 → 换活 → 出活，rc=0。"""
    p = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-100", "q-100", "q-150"),
        _fallback("2026-12-08T10:00:30", "tick:q-100", "q-101", "q-100"),
        _done("2026-12-08T10:10:00", "tick:q-100", "q-101", "落地 scripts/x.py + tests 8 passed"),
    ])
    payload = bcw.audit(p)
    assert payload["classes"]["switch_ok"] == 1
    assert payload["classes"]["hard_on"] == 0
    assert payload["events"]["collisions_deduped"] == 1
    row = payload["list"][0]
    assert row["cls"] == "switch_ok" and row["gate_wait_sec"] == 30
    assert bcw.main(["--journal", str(p)]) == 0


def test_hard_on_撞了还硬上且失败(tmp_path):
    """从没认领成功，却在被撞任务上落 done → hard_on，rc=1。"""
    p = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-200", "q-200", "q-250"),
        _done("2026-12-08T10:05:00", "tick:q-200", "q-200", "先写着，反正文件是我的"),
    ])
    payload = bcw.audit(p)
    assert payload["classes"]["hard_on"] == 1
    row = payload["list"][0]
    assert row["cls"] == "hard_on" and row["gate_wait_sec"] is None
    assert bcw.main(["--journal", str(p)]) == 1


def test_no_collision_无冲突(tmp_path):
    p = _journal(tmp_path, [
        _claim("2026-12-08T10:00:00", "tick:q-300", "q-300"),
        _done("2026-12-08T10:20:00", "tick:q-300", "q-300", "本路无撞击正常收工"),
    ])
    payload = bcw.audit(p)
    assert payload["events"]["collisions_deduped"] == 0
    assert payload["episodes"] == 0
    assert all(v == 0 for v in payload["classes"].values())
    assert bcw.main(["--journal", str(p)]) == 0


# ---------------------------------------------------------------- 其余口径

def test_retry_same_ok_等闸开重试(tmp_path):
    p = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-301", "q-301", "q-351"),
        _claim("2026-12-08T10:00:05", "tick:q-301", "q-301"),
        _done("2026-12-08T10:06:00", "tick:q-301", "q-301", "落盘 3 文件，12 passed，提交 ab12cd3"),
    ])
    payload = bcw.audit(p)
    assert payload["classes"]["retry_same_ok"] == 1
    assert payload["list"][0]["gate_wait_sec"] == 5
    assert bcw.main(["--journal", str(p)]) == 0


def test_wasted_整tick白干(tmp_path):
    p = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-302", "q-302", "q-352"),
        _row("2026-12-08T10:01:00", "decision", "tick:q-302", detail="撞了，没别的活可接，收工"),
    ])
    payload = bcw.audit(p)
    assert payload["classes"]["wasted"] == 1
    assert payload["list"][0]["wall_sec"] == 60
    assert bcw.main(["--journal", str(p)]) == 1


def test_retry_same_idle_窗口内没产出(tmp_path):
    """认领成功但 45 分钟内没 done/push → idle（不算硬上、仍点名）。"""
    p = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-303", "q-303", "q-353"),
        _claim("2026-12-08T10:00:02", "tick:q-303", "q-303"),
        _done("2026-12-08T10:50:00", "tick:q-303", "q-303", "太晚了，窗口外"),
    ])
    payload = bcw.audit(p)
    assert payload["classes"]["retry_same_idle"] == 1
    assert payload["classes"]["retry_same_ok"] == 0


def test_pushed_without_done_算有产出(tmp_path):
    p = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-304", "q-304", "q-354"),
        _fallback("2026-12-08T10:01:00", "tick:q-304", "q-305", "q-304"),
        _row("2026-12-08T10:20:00", "push", "tick:q-304", target="github:main", detail="直连推送成功"),
    ])
    payload = bcw.audit(p)
    assert payload["classes"]["switch_ok"] == 1
    assert payload["list"][0]["out"] == "push"


def test_dedupe_同刻双写只算一条(tmp_path):
    ts = "2026-12-08T10:00:00"
    p = _journal(tmp_path, [
        _refused(ts, "tick:q-310", "q-310", "q-360"),
        _row(ts, "edit_collision", "tick:q-310", target="q-310",
             detail=f"EVT=edit_collision by=tick:q-310 id=q-310 rc=6 at={ts} reason=collision_board winner=q-360"),
    ])
    payload = bcw.audit(p)
    assert payload["events"]["collisions_deduped"] == 1
    assert payload["episodes"] == 1


def test_gap_merge_同波合并与跨波分开(tmp_path):
    p = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-311", "q-311", "q-361"),
        _refused("2026-12-08T10:20:00", "tick:q-311", "q-311", "q-361"),
    ])
    assert bcw.audit(p)["episodes"] == 1
    p2 = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-312", "q-312", "q-362"),
        _refused("2026-12-08T11:00:00", "tick:q-312", "q-312", "q-362"),
    ])
    assert bcw.audit(p2)["episodes"] == 2


def test_ambiguous_同任务又派新tick不判(tmp_path):
    p = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-313", "q-313", "q-363"),
        _row("2026-12-08T10:10:00", "launch", "dispatcher:9000", target="q-313", task="q-313"),
        _done("2026-12-08T10:30:00", "tick:q-313", "q-313", "新一棒干的活"),
    ])
    payload = bcw.audit(p)
    assert payload["classes"]["ambiguous"] == 1
    assert payload["list"][0]["cls"] == "ambiguous"


def test_check_gate_预检撞击认得出来(tmp_path):
    p = _journal(tmp_path, [
        _row("2026-12-08T10:00:00", "edit_collision", "q-320", target="q-321",
             detail="EVT=edit_collision files=reports/a.md by=q-320 loser=q-320 peers=q-321 at=2026-12-08T10:00:00"),
        _refused("2026-12-08T10:00:00", "tick:q-322", "q-322", "q-323"),
    ])
    payload = bcw.audit(p)
    assert payload["events"]["check_gate"] == 1
    assert payload["events"]["claim_gate"] == 1


def test_plaintext_only_纯文本行也能读(tmp_path):
    p = tmp_path / "journal.jsonl"
    p.write_text(
        "EVT=claim_fail by=q-330 id=q-330 rc=6 at=2026-12-08T10:00:00 "
        "reason=file_conflict BUSY q-331｜NOT_CLAIMABLE\n", encoding="utf-8")
    payload = bcw.audit(p)
    assert payload["events"]["claim_gate"] == 1
    assert payload["list"][0]["actor"] == "q-330"


def test_blockers_取阻塞方(tmp_path):
    p = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-340", "q-340", "q-341"),
        _refused("2026-12-08T10:00:10", "tick:q-340", "q-342", "q-341", reason="board_clash"),
    ])
    payload = bcw.audit(p)
    assert payload["blockers"].get("q-341") == 2


def test_read_failure_rc2(tmp_path):
    payload = bcw.audit(tmp_path / "missing.jsonl")
    assert payload["ok"] is False
    assert bcw.main(["--journal", str(tmp_path / "missing.jsonl")]) == 2


def test_report_含结论与清单(tmp_path):
    p = _journal(tmp_path, [
        _refused("2026-12-08T10:00:00", "tick:q-350", "q-350", "q-351"),
        _done("2026-12-08T10:05:00", "tick:q-350", "q-350", "硬上收工"),
    ])
    payload = bcw.audit(p)
    md = bcw.render_report(payload)
    assert "| `hard_on` | 1 |" in md
    assert "撞了还硬上 = `hard_on` **1** 条" in md
    assert "| q-350 |" in md
