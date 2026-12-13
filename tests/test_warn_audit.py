"""tests/test_warn_audit.py —— q-761 派工器 warn 噪声归并审计单测。

守七件事：
1 同粗键 3 行落在同一 30 分钟窗 → 1 个窗口、合并倍率 3、rc=0；
2 收口行（同一问题窗内共 6 条…x6）能把原始条数还原成 6，而不是 1；
3 不同分类词（reconcile / slot_task_mismatch / 口径差）绝不误并；
4 非 dispatcher 与窗口外的行被排除，不计入 target 空占比；
5 日志缺失 → rc=2；存在但为空/无 warn → rc=1；
6 target 恒空 → 空占比 100%，与 journal stats 口径可对账；
7 --write 只写报告、不改 journal（写完 journal 字节数不变）。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ops import warn_audit as wa

NOW = datetime(2026, 12, 8, 4, 0, 0)


def _rec(ts: str, detail: str, actor: str = "dispatcher:6536", action: str = "warn",
         target: str = "") -> str:
    return json.dumps({"ts": ts, "actor": actor, "task": "", "action": action,
                       "target": target, "detail": detail, "pid": 6536,
                       "host": "DESKTOP-XXXXXXX"}, ensure_ascii=False)


def _write(tmp_path: Path, lines: list[str]) -> Path:
    p = tmp_path / "journal.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_same_key_three_lines_merge_into_one_window(tmp_path):
    p = _write(tmp_path, [
        _rec("2026-12-08T03:31:15", "reconcile｜q-762 已 done，移除陈旧槽位（pid 38736 为启动外壳）"),
        _rec("2026-12-08T03:40:00", "reconcile｜q-773 已 done，移除陈旧槽位（pid 19164 为启动外壳）"),
        _rec("2026-12-08T03:58:20", "reconcile｜q-780 已 done，移除陈旧槽位（pid 32268 为启动外壳）"),
    ])
    rows, err = wa.read_warn_rows(p, NOW, 6)
    assert err == ""
    res = wa.audit(rows)
    assert res["lines"] == 3
    assert res["raw_total"] == 3
    assert res["distinct_keys"] == 1            # pid / q-id 归一后是同一粗键
    assert res["window_total"] == 1             # 03:31 / 03:40 / 03:58 同属 03:30 窗
    assert res["merge_ratio"] == 3.0
    assert wa.rc_of(res, "") == 0


def test_wrap_line_restores_raw_count(tmp_path):
    p = _write(tmp_path, [
        _rec("2026-12-08T03:49:30",
             "同一问题窗内共 6 条（期间又 5 次｜x6）已合并｜首条 2026-12-08T03:17:01｜"
             "口径差｜槽位另有 1 路已派未 claim（q-749）；按较紧的 4/4 判"),
    ])
    rows, _ = wa.read_warn_rows(p, NOW, 6)
    assert wa.strip_wrapper(rows[0]["detail"]) == (
        "口径差｜槽位另有 1 路已派未 claim（q-749）；按较紧的 4/4 判", 6)
    res = wa.audit(rows)
    assert res["lines"] == 1
    assert res["raw_total"] == 6
    assert res["wrap_lines"] == 1
    assert res["top"][0]["raw"] == 6
    assert res["top"][0]["category"] == "口径差"


def test_different_categories_not_merged(tmp_path):
    p = _write(tmp_path, [
        _rec("2026-12-08T03:31:15", "reconcile｜q-762 已 done，移除陈旧槽位（pid 38736）"),
        _rec("2026-12-08T03:31:15", "slot_task_mismatch｜派出 q-762，实际认领 无"),
        _rec("2026-12-08T03:31:15", "口径差｜槽位另有 1 路已派未 claim（q-762）；按较紧的 4/4 判"),
    ])
    rows, _ = wa.read_warn_rows(p, NOW, 6)
    res = wa.audit(rows)
    assert res["distinct_keys"] == 3
    assert {r["category"] for r in res["top"]} == {"reconcile", "slot_task_mismatch", "口径差"}
    # 三类各 1 条、无重复可并 → rc=1，不能把不同问题当成噪声压掉
    assert wa.rc_of(res, "") == 1


def test_non_dispatcher_and_out_of_window_excluded(tmp_path):
    p = _write(tmp_path, [
        _rec("2026-12-08T03:00:00", "reconcile｜q-700 已 done（pid 111）", actor="tick:q-761"),
        _rec("2026-12-07T20:00:00", "reconcile｜q-690 已 done（pid 222）"),   # 超出 6h
        _rec("2026-12-08T03:00:00", "reconcile｜q-700 已 done（pid 333）", action="note"),
    ])
    rows, err = wa.read_warn_rows(p, NOW, 6)
    assert err == ""
    assert rows == []
    res = wa.audit(rows)
    assert res["target_empty_ratio"] == 0.0
    assert wa.rc_of(res, "") == 1


def test_missing_log_returns_rc2(tmp_path):
    missing = tmp_path / "nope.jsonl"
    assert wa.main(["--path", str(missing), "--now", NOW.isoformat()]) == 2
    assert not missing.exists()   # 只读，不创建日志


def test_empty_log_returns_rc1(tmp_path):
    p = _write(tmp_path, [json.dumps({"action": "note", "detail": "无关行"}, ensure_ascii=False)])
    assert wa.main(["--path", str(p), "--now", NOW.isoformat()]) == 1


def test_target_empty_ratio_and_write_is_read_only(tmp_path):
    p = _write(tmp_path, [
        _rec("2026-12-08T03:31:15", "reconcile｜q-762 已 done（pid 1）"),
        _rec("2026-12-08T03:32:00", "reconcile｜q-763 已 done（pid 2）"),
    ])
    before = p.read_bytes()
    report = tmp_path / "warn_noise.md"
    rc = wa.main(["--path", str(p), "--now", NOW.isoformat(), "--write", str(report)])
    assert rc == 0
    assert p.read_bytes() == before           # journal 一个字节都没动
    text = report.read_text(encoding="utf-8")
    assert "target 空占比 | 100.0%" in text
    assert "rc=0" in text
