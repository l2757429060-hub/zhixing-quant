"""tests/test_round_overrun.py —— round status 要能读出「超了多久 / 谁被 carry_over」（q-872）

背景：round-004 在 2026-12-08 07:0x 实测已经 open 435 分钟，但 `round.py status` 只印
`overrun=True`——看不出是超 5 分钟还是超 435 分钟，统筹接力无法判断「还差多少」。

钉子：
1. status 的 JSON 有 `overrun_min` / `close_timeout_min` / `carry_over` 三个字段，分钟数按 opened_at 现算；
2. 文本输出把分钟数与未终态任务号印出来（不再只有 True/False）；
3. 全部走 `AQS_ROUND_ROOT` 临时根：真仓 `data/rounds/` 的字节与 mtime 必须不变，生产轮次不被演练污染。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("round_overrun_under_test", ROOT / "ops" / "round.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load()


def _seed(tmp_path: Path, minutes_ago: float) -> None:
    """造一个「已超时、有 1 条未终态」的临时轮次 + 临时队列。"""
    rounds = tmp_path / "data" / "rounds"
    (rounds / "round-004").mkdir(parents=True)
    (rounds / "current.json").write_text(
        json.dumps({"round": 4, "status": "closing"}, ensure_ascii=False), encoding="utf-8")
    opened = (datetime.now() - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")
    rec = {"schema": 1, "round": 4, "opened_at": opened, "status": "closing", "overrun": True,
           "coordinator_task": "q-900", "tasks": ["q-900", "q-901", "q-902"]}
    (rounds / "round-004" / "round.json").write_text(
        json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "ops").mkdir()
    (tmp_path / "ops" / "queue.json").write_text(json.dumps({"items": [
        {"id": "q-900", "status": "done"},
        {"id": "q-901", "status": "pending"},
        {"id": "q-902", "status": "dropped"},
    ]}), encoding="utf-8")


def test_status_json_exposes_overrun_minutes_and_carry_over(tmp_path, monkeypatch, capsys):
    _seed(tmp_path, minutes_ago=435)
    monkeypatch.setenv("AQS_ROUND_ROOT", str(tmp_path))
    assert mod.main(["status", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert 434 <= d["overrun_min"] <= 436           # 435 分钟前后 1 分钟都算
    assert d["close_timeout_min"] == 120            # 默认 7200s
    assert d["carry_over"] == ["q-901"]             # 只有非终态那条算 carry_over
    assert d["status"] == "closing" and d["overrun"] is True


def test_status_text_prints_minutes_not_just_true(tmp_path, monkeypatch, capsys):
    _seed(tmp_path, minutes_ago=435)
    monkeypatch.setenv("AQS_ROUND_ROOT", str(tmp_path))
    assert mod.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "已开" in out and "435" in out and "已超" in out
    assert "carry_over=q-901" in out


def test_status_without_opened_at_degrades_quietly(tmp_path, monkeypatch, capsys):
    """opened_at 缺失/坏格式：不给分钟数，也不许抛异常把 status 打挂。"""
    _seed(tmp_path, minutes_ago=435)
    rp = tmp_path / "data" / "rounds" / "round-004" / "round.json"
    rec = json.loads(rp.read_text(encoding="utf-8"))
    rec["opened_at"] = "not-a-date"
    rp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("AQS_ROUND_ROOT", str(tmp_path))
    assert mod.main(["status", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["overrun_min"] is None and d["status"] == "closing"


def test_production_rounds_bytes_untouched(tmp_path, monkeypatch, capsys):
    """演练只碰临时根：真仓 data/rounds 的文件字节与 mtime 不能被改。"""
    prod = ROOT / "data" / "rounds"
    files = sorted(p for p in prod.rglob("*") if p.is_file())
    before = {str(p): (p.stat().st_mtime_ns, p.read_bytes()) for p in files}

    _seed(tmp_path, minutes_ago=10)
    monkeypatch.setenv("AQS_ROUND_ROOT", str(tmp_path))
    assert mod.main(["status", "--json"]) == 0
    capsys.readouterr()

    after_files = sorted(p for p in prod.rglob("*") if p.is_file())
    assert [str(p) for p in after_files] == [str(p) for p in files]
    for p in after_files:
        assert (p.stat().st_mtime_ns, p.read_bytes()) == before[str(p)]
