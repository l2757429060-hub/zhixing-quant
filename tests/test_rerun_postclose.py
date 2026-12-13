"""tests/test_rerun_postclose.py — 补跑守卫（q-291）。

守三件事：
  1 四道拒绝都得挡住：非当天、非交易日、未到 16:00、已经跑过（gate 有启动记录 / 已有产物）；
  2 dry-run 绝不执行子进程；
  3 --run 只调 `python daily_pipeline.py`，输出追加到 logs/pipeline_scheduled.log。

全部打桩，不真跑管线。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import rerun_postclose as rp  # noqa: E402


def _tree(tmp_path: Path) -> dict:
    data = tmp_path / "data"
    return {"gate": tmp_path / "tools" / "pipeline_gate.log",
            "data": data, "archive": data / "archive",
            "selections": data / "reports" / "selections"}


def _gate(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{ln}\n" for ln in lines), encoding="utf-8")


def _guard(t: dict, day: str, now: datetime) -> dict:
    return rp.guard(day, now=now, gate_log=t["gate"], data_dir=t["data"],
                    selections_dir=t["selections"])


def test_refuses_historical_date(tmp_path):
    t = _tree(tmp_path)
    verdict = _guard(t, "2026-12-04", datetime(2026, 12, 7, 18, 0))
    assert verdict["code"] == "not_today" and verdict["ok"] is False
    assert "禁止事后补录" in verdict["why"]


def test_refuses_non_trading_day(tmp_path):
    t = _tree(tmp_path)
    verdict = _guard(t, "2026-12-05", datetime(2026, 12, 5, 18, 0))   # 周六
    assert verdict["code"] == "non_trading_day" and verdict["ok"] is False


def test_refuses_before_1600(tmp_path):
    t = _tree(tmp_path)
    verdict = _guard(t, "2026-12-04", datetime(2026, 12, 4, 9, 30))
    assert verdict["code"] == "before_window" and verdict["ok"] is False
    assert "16:00" in verdict["why"]


def test_refuses_when_gate_already_started(tmp_path):
    t = _tree(tmp_path)
    _gate(t["gate"], ["2026-12-04 17:30:05 CSV 覆盖=10523，启动 daily_pipeline.bat"])
    verdict = _guard(t, "2026-12-04", datetime(2026, 12, 4, 18, 0))
    assert verdict["code"] == "already_started" and verdict["ok"] is False
    assert verdict["gate_lines"] == 1


def test_refuses_when_products_exist(tmp_path):
    t = _tree(tmp_path)
    t["archive"].mkdir(parents=True)
    (t["archive"] / "2026-12-04_180000.json").write_text(
        json.dumps({"archive_id": "x", "created_at": "2026-12-04T18:00:00+08:00",
                    "reference_date": "2026-12-04"}), encoding="utf-8")
    verdict = _guard(t, "2026-12-04", datetime(2026, 12, 4, 18, 0))
    assert verdict["code"] == "already_has_products" and verdict["ok"] is False


def test_ready_when_trading_day_after_window_and_empty(tmp_path):
    t = _tree(tmp_path)
    verdict = _guard(t, "2026-12-04", datetime(2026, 12, 4, 21, 30))
    assert verdict["ok"] is True and verdict["code"] == "ready"


def test_dry_run_never_calls_subprocess(tmp_path, monkeypatch, capsys):
    t = _tree(tmp_path)
    calls: list = []
    monkeypatch.setattr(rp, "shanghai_now", lambda: datetime(2026, 12, 4, 21, 30))
    monkeypatch.setattr(rp.subprocess, "run", lambda *a, **k: calls.append(a) or None)
    rc = rp.main(["--date", "2026-12-04", "--gate-log", str(t["gate"]),
                  "--data-dir", str(t["data"]), "--selections-dir", str(t["selections"])])
    out = capsys.readouterr().out
    assert rc == 0 and not calls
    assert "dry-run" in out and "daily_pipeline.py" in out


def test_run_invokes_command_and_appends_log(tmp_path, monkeypatch):
    t = _tree(tmp_path)
    log_path = tmp_path / "logs" / "pipeline_scheduled.log"
    captured: dict = {}

    class FakeProc:
        returncode = 0
        stdout = "daily.stage 完成"
        stderr = ""

    def fake_run(cmd, cwd=None, capture_output=None, text=None, encoding=None, errors=None):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        return FakeProc()

    monkeypatch.setattr(rp, "shanghai_now", lambda: datetime(2026, 12, 4, 21, 30))
    monkeypatch.setattr(rp.subprocess, "run", fake_run)
    rc = rp.run(rp.command(), log_path=log_path)
    assert rc == 0
    assert captured["cmd"][1].endswith("daily_pipeline.py")
    assert Path(captured["cwd"]) == rp.ROOT
    text = log_path.read_text(encoding="utf-8")
    assert "manual rerun" in text and "daily.stage 完成" in text
