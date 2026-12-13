"""ops/audit_night_pause.py 的契约测试（q-314）。

审计是只读的，最容易骗自己的地方是「读到了什么」：引用的原话跟 GOAL 差一个字、
schtasks 输出换了字段名、任务其实从没跑过。这里只钉这四件事。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("audit_night_pause", ROOT / "ops" / "audit_night_pause.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_semantic_flip_catches_one_char_inversion():
    mod = _load()
    assert mod.semantic_flip("模型蒸馏这件事别玩了我睡了", "模型蒸馏这件事别忘了我睡了") == "别忘了 → 别玩了"
    assert mod.semantic_flip("模型蒸馏这件事别忘了我睡了", "模型蒸馏这件事别忘了我睡了") is None


def test_read_pause_reports_skew_and_claims(tmp_path):
    mod = _load()
    p = tmp_path / ".modeltrain_paused"
    p.write_text("2026-12-07T00:52+08:00 人工停线\n现状：均为 Disabled\n恢复：删除本文件 + 重开任务\n",
                 encoding="utf-8")
    info = mod.read_pause(p)
    assert info["exists"] is True
    assert info["embedded_ts"] == "2026-12-07T00:52+08:00"
    assert info["claims_disabled"] is True
    assert info["recovery_hint"].startswith("恢复：")
    assert info["ts_vs_mtime_min"] is not None          # 正文时间与 fs mtime 的偏差必须算出来


def test_parse_schtasks_accepts_english_and_chinese_keys():
    mod = _load()
    text = ("TaskName: \\AStock-Distill-Window\nStatus: Ready\n"
            "Last Run Time: 1999/11/30 0:00:00\nLast Result: 267011\n"
            "Next Run Time: 2026/12/8 4:10:00\n")
    info = mod.parse_schtasks(text)
    assert info["Status"] == "Ready"
    assert info["Last Result"] == "267011"
    cn = mod.parse_schtasks("状态: Disabled\n上次运行时间: 2026/12/6 2:00:01\n上次结果: 1\n")
    assert cn["Status"] == "Disabled"
    assert cn["Last Result"] == "1"


def test_never_ran_and_verdict(tmp_path):
    mod = _load()
    assert mod.never_ran({"probed": True, "last_run": "1999/11/30 0:00:00", "last_result": "267011"})
    assert mod.never_ran({"probed": True, "last_run": "2026/12/6 2:00:01", "last_result": "267011"})
    assert not mod.never_ran({"probed": True, "last_run": "2026/12/6 2:00:01", "last_result": "1"})
    assert not mod.never_ran({"probed": False, "last_run": "1999/11/30 0:00:00"})

    pause = {"exists": True, "mtime": "2026-12-07T00:44:27", "embedded_ts": "2026-12-07T00:52+08:00",
             "ts_vs_mtime_min": 7.5, "quotes": ["模型蒸馏这件事别玩了我睡了"], "claims_disabled": True,
             "recovery_hint": "恢复：删除本文件", "bytes": 440, "path": "x"}
    res = mod.build(pause, {"exists": True, "quote": "模型蒸馏这件事别忘了我睡了"},
                    [{"task": "T", "probed": True, "status": "Ready", "last_run": "1999/11/30 0:00:00",
                      "last_result": "267011", "next_run": "2026/12/8 4:10:00", "disabled": False}])
    assert res["semantic_flip"] == "别忘了 → 别玩了"
    assert "从未执行" in res["tasks"][0]["verdict"]
    md = mod.render(res)
    assert "谁写的" in md and "谁该恢复" in md and "哪一步没发生" in md
