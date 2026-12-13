# -*- coding: utf-8 -*-
"""patrol 节奏闸：预算没批完 3 小时一次，当天预算批完了加密到 1 小时。

背景：巡查从每 3 小时改成每小时触发，但不能每小时都全量跑——预算还剩的时候
3 小时一次足够，只有进了「降速续跑」（今日唤起 >= 预算）才需要盯紧一点。
"""

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

spec = importlib.util.spec_from_file_location("astock_patrol_gap", ROOT / "ops" / "patrol.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def _write_state(dir_: Path, used: int, budget: int) -> None:
    day = datetime.now().date().isoformat()
    (dir_ / ".dispatcher_state.json").write_text(
        json.dumps({"launches": {day: used}, "budget_today": budget}), encoding="utf-8"
    )


def _write_last(dir_: Path, minutes: float) -> None:
    at = (datetime.now() - timedelta(minutes=minutes)).isoformat(timespec="seconds")
    (dir_ / ".patrol_last.json").write_text(json.dumps({"at": at}), encoding="utf-8")


def test_boosted_only_after_budget_exhausted(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OPS", tmp_path)
    _write_state(tmp_path, used=10, budget=128)
    assert P._boosted() is False

    _write_state(tmp_path, used=128, budget=128)
    assert P._boosted() is True

    # 状态文件缺失时当没批完，不能因为读不到就把巡检加密成每小时
    (tmp_path / ".dispatcher_state.json").unlink()
    assert P._boosted() is False


def test_gap_is_three_hours_when_budget_left(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OPS", tmp_path)
    monkeypatch.setattr(P, "LAST", tmp_path / ".patrol_last.json")
    _write_state(tmp_path, used=10, budget=128)
    _write_last(tmp_path, 120)          # 2 小时前跑过
    assert P._gap_ok(datetime.now()) is False


def test_gap_shrinks_to_one_hour_after_budget_exhausted(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OPS", tmp_path)
    monkeypatch.setattr(P, "LAST", tmp_path / ".patrol_last.json")
    _write_state(tmp_path, used=130, budget=128)
    _write_last(tmp_path, 120)          # 同样 2 小时前，但预算已批完 → 该跑
    assert P._gap_ok(datetime.now()) is True


def test_famine_marked_bad_by_verdict():
    """饥荒（b-120）属于必须上报的坏状态：verdict 给 2，不能安静收尾。"""
    rep = {
        "dispatcher": {"alive": True},
        "slots": {"running": 8, "max": 8},
        "queue": {"claimable": 0},
        "warns": [], "actions": [],
        "famine": {"famine": True},
    }
    assert P.verdict(rep) == 2


def test_gap_fires_when_no_history(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OPS", tmp_path)
    monkeypatch.setattr(P, "LAST", tmp_path / ".patrol_last.json")
    assert P._gap_ok(datetime.now()) is True


def test_dry_run_does_not_mark(tmp_path, monkeypatch):
    """--dry-run 不能写节奏标记，否则手动看一次就把接下来的真巡查挡掉。"""
    monkeypatch.setattr(P, "LAST", tmp_path / ".patrol_last.json")
    assert not (tmp_path / ".patrol_last.json").exists()
    assert P.main(["--dry-run", "--force"]) in (0, 1, 2)
    assert not (tmp_path / ".patrol_last.json").exists()
