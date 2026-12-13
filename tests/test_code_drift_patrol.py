"""tests/test_code_drift_patrol.py — 常驻进程代码漂移巡检的单测（q-643）

测的是「判定不许糊」：mtime 噪音不能喊人重启、拿不到证据不能写成 FRESH、
死进程不能进重启清单、基线读不到不能冒充健康。全部用临时目录夹具，不读生产状态。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MOD = ROOT / "scripts" / "code_drift_patrol.py"


def _load():
    spec = importlib.util.spec_from_file_location("cdp_under_test", MOD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cdp = _load()


def _state(tmp_path: Path, **kw) -> Path:
    obj = {"pid": 100, "started_at": "2026-12-07T10:00:00",
           "slots": [{"task": "q-1", "pid": 101, "ts_start": "2026-12-07T10:05:00"},
                     {"task": "q-2", "pid": None},          # 未起进程的槽位
                     {"task": "q-3", "pid": 101}]}          # 同 pid 重复
    obj.update(kw)
    p = tmp_path / "state.json"
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def test_resident_processes_dedupes_and_skips_pidless(tmp_path):
    """派工器 + 带 pid 的槽位；pid=None 的槽位不是进程；同 pid 只留一条。"""
    state = json.loads(_state(tmp_path).read_text(encoding="utf-8"))
    procs = cdp.resident_processes(state)
    assert [p["pid"] for p in procs] == [100, 101]
    assert procs[0]["name"] == "dispatcher"
    assert procs[1]["name"] == "tick:q-1"


def test_judge_matrix_noise_vs_real_drift():
    """mtime 噪音 = TOUCH_ONLY；内容真变 = DRIFT；没证据 = UNVERIFIED；没越过启动 = FRESH。"""
    assert cdp.judge(False, "a", "b") == "FRESH"
    assert cdp.judge(True, "a", "a") == "TOUCH_ONLY"
    assert cdp.judge(True, "a", "b") == "DRIFT"
    assert cdp.judge(True, None, "b") == "UNVERIFIED"
    assert cdp.judge(True, "a", None) == "UNVERIFIED"
    assert cdp.judge(True, "a", "b", module_exists=False) == "FRESH"


def test_build_no_git_flags_only_changed_after_start(tmp_path, monkeypatch):
    """离线模式：晚于启动的标 UNVERIFIED（不许当 FRESH），早的 FRESH；rc=1。"""
    for name, mtime in (("old.py", "2026-12-07T09:00:00"), ("new.py", "2026-12-07T11:00:00")):
        p = tmp_path / name
        p.write_text("x = 1\n", encoding="utf-8")
        ts = datetime.fromisoformat(mtime).timestamp()
        os.utime(p, (ts, ts))
    monkeypatch.setattr(cdp, "ROOT", tmp_path)
    monkeypatch.setattr(cdp, "process_alive", lambda pid: True)
    out = cdp.build(state_path=_state(tmp_path), modules=["old.py", "new.py"], use_git=False, enum_system=False)
    rows = {r["module"]: r["verdict"] for r in out["processes"][0]["rows"]}
    assert rows == {"old.py": "FRESH", "new.py": "UNVERIFIED"}
    assert out["rc"] == 1 and out["candidate_count"] == 2   # 两个进程 × 一个模块


def test_dead_process_not_on_restart_list(tmp_path, monkeypatch):
    """已退出进程的漂移标 DEAD，不进候选（重启是给活进程做的）。"""
    (tmp_path / "new.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(cdp, "ROOT", tmp_path)
    monkeypatch.setattr(cdp, "process_alive", lambda pid: False)
    out = cdp.build(state_path=_state(tmp_path), modules=["new.py"], use_git=False, enum_system=False)
    assert out["processes"][0]["candidates"] == []
    assert out["processes"][0]["rows"][0]["verdict"] == "DEAD"
    assert out["rc"] == 0


def test_unreadable_state_is_rc2(tmp_path):
    """基线读不到 → rc=2，不给「全绿」结论。"""
    (tmp_path / "state.json").write_text("{ broken", encoding="utf-8")
    out = cdp.build(state_path=tmp_path / "state.json", modules=["x.py"], use_git=False, enum_system=False)
    assert out["rc"] == 2 and out["error"]
    assert "基线读不到" in cdp.render_markdown(out)


def test_render_names_candidates(tmp_path, monkeypatch):
    """有候选时报告要逐条点名进程，而不是只给一个数。"""
    (tmp_path / "new.py").write_text("x = 1\n", encoding="utf-8")
    ts = datetime.fromisoformat("2026-12-07T11:00:00").timestamp()
    os.utime(tmp_path / "new.py", (ts, ts))
    monkeypatch.setattr(cdp, "ROOT", tmp_path)
    monkeypatch.setattr(cdp, "process_alive", lambda pid: True)
    out = cdp.build(state_path=_state(tmp_path), modules=["new.py"], use_git=False, enum_system=False)
    text = cdp.render_markdown(out)
    assert "重启候选" in text and "dispatcher" in text
    assert "| tick:q-1 | 101 |" in text

