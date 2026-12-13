"""ops/daily_digest.py 端口口径的契约测试（q-537）。

被钉住的是「设计停机 ≠ 真掉线」这一条：8081 蒸馏跑完主动停，不能再每 tick 报一次掉线；
而真死了的 8090 不能因为旁边有个假告警就被放过。归因本身在 scripts/service_down_audit.py
里已有 11 例测试，这里只用假归因验证日报怎么消费 verdict。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("dashboard_8091", "legacy_8090", "teacher_8081")


def _load():
    spec = importlib.util.spec_from_file_location("daily_digest", ROOT / "ops" / "daily_digest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _res(key: str, verdict: str, ok: bool, attr: str = "") -> NS:
    return NS(key=key, label=key, port=0, verdict=verdict, attribution=attr, ok=ok)


class FakeAudit:
    """假的 service_down_audit：只给 answer，不碰真机。"""

    SPECS = tuple(NS(key=k) for k in KEYS)

    def __init__(self, results: dict[str, NS] | None = None, boom: bool = False):
        self.results = results or {}
        self.boom = boom
        self.calls: list[tuple[str, ...]] = []

    def audit(self, specs, **kw):
        self.calls.append(tuple(s.key for s in specs))
        if self.boom:
            raise RuntimeError("归因模块炸了")
        return [self.results[s.key] for s in specs if s.key in self.results]


def _green() -> dict:
    return {
        "ts": "2026-12-07T14:09:04",
        "action": "",
        "refill": "REFILL +0（候选 1：核查工作区临时脚本归属）",
        "ports": {"dashboard_8091": True, "legacy_8090": True, "teacher_8081": True},
        "queue": {"done": 497, "pending": 18, "failed": 3, "running": "q-537"},
        "distill": {"done": 2000, "target": 2000, "stalled": False},
        "ledger": {"red": False, "latest_trade_date": "2026-12-04", "days_since": 1},
        "night_train": {"today_runs": 0, "paused": True, "warn": False, "state": "ok"},
        "dispatcher": {"status": "alive", "pid": 5964},
        "push": {"state": "same", "warn": False, "forked": False},
        "forward_continuity": {"state": "OK", "warn": False},
        "postclose": {"state": "warn", "warn": True, "non_trading_day": True},
    }


def test_all_up_probes_nothing_and_rc0(tmp_path):
    """快照三项都 True → 一个子进程都不起，也不许调归因。"""
    mod = _load()
    fake = FakeAudit(boom=True)  # 只要被调用就抛
    states = mod.service_states(_green(), audit=fake)
    assert states == {} and fake.calls == []
    assert mod.anomalies(_green(), states) == []
    assert mod.digest(_green(), states)[2].startswith("有无异常：无异常")
    p = tmp_path / "health.json"
    p.write_text(json.dumps(_green(), ensure_ascii=False), encoding="utf-8")
    assert mod.main(["--path", str(p)]) == 0


def test_8081_idle_plus_8090_down_reports_exactly_one():
    """8081 按设计停机放过；8090 真掉线报一条，且 8081 以「按需服务空闲」写在附注。"""
    mod = _load()
    h = _green()
    h["ports"]["legacy_8090"] = False
    h["ports"]["teacher_8081"] = False
    fake = FakeAudit({
        "legacy_8090": _res("legacy_8090", "down_unsupervised", False,
                            "进程不存在、端口也闭：对话网关已退出且无人拉回"),
        "teacher_8081": _res("teacher_8081", "idle_by_design", True,
                             "按设计停机：蒸馏 2000/2000 已达成（finished_at=2026-12-07T12:22:48）"),
    })
    states = mod.service_states(h, audit=fake)
    assert fake.calls == [("legacy_8090", "teacher_8081")], "只探快照报 down 的两项"
    bad = mod.anomalies(h, states)
    assert len(bad) == 1, bad
    assert "legacy_8090" in bad[0] and "down_unsupervised" in bad[0]
    line = mod.digest(h, states)[2]
    assert "服务掉线 legacy_8090" in line
    assert "按需服务空闲" in line and "teacher_8081" in line
    assert "｜另：" in line  # 附注与异常分开写，数红点时不会被当成第二条
    assert len(mod.digest(h, states)) == 3


def test_idle_without_manifest_is_conservative():
    """读不到 manifest、日志也无停机记录 → 归因只能给 process_missing，日报按异常报。"""
    mod = _load()
    h = _green()
    h["ports"]["teacher_8081"] = False
    fake = FakeAudit({"teacher_8081": _res("teacher_8081", "process_missing", False,
                                           "进程不存在（按需服务，非窗口期为正常）")})
    states = mod.service_states(h, audit=fake)
    bad = mod.anomalies(h, states)
    assert len(bad) == 1 and "teacher_8081" in bad[0]
    assert "保守按异常" in bad[0]
    assert "按需服务空闲" not in mod.digest(h, states)[2]


def test_stale_snapshot_is_note_not_anomaly():
    """快照说 8081 down，实测在听（up）→ 记「快照滞后」，不报红。"""
    mod = _load()
    h = _green()
    h["ports"]["teacher_8081"] = False
    fake = FakeAudit({"teacher_8081": _res("teacher_8081", "up", True,
                                           "蒸馏老师在听，端口占用者与进程命令行对得上")})
    states = mod.service_states(h, audit=fake)
    assert mod.anomalies(h, states) == []
    line = mod.digest(h, states)[2]
    assert "快照滞后" in line and "有无异常：无异常" in line


def test_audit_broken_falls_back_to_old_rule():
    """归因模块抛错 → 回退「任一 false 即掉线」，宁可多报。"""
    mod = _load()
    h = _green()
    h["ports"]["legacy_8090"] = False
    h["ports"]["teacher_8081"] = False
    assert mod.service_states(h, audit=FakeAudit(boom=True)) is None
    bad = mod.anomalies(h, None)
    assert len(bad) == 1 and bad[0] == "服务掉线 legacy_8090/teacher_8081"


def test_explicit_path_never_probes(monkeypatch, tmp_path):
    """显式 --path 是离线口径：即使归因可用也不许探真机（否则单测结果随机器漂移）。"""
    mod = _load()
    h = _green()
    h["ports"]["legacy_8090"] = False
    p = tmp_path / "health.json"
    p.write_text(json.dumps(h, ensure_ascii=False), encoding="utf-8")

    def boom(*a, **kw):
        raise AssertionError("--path 模式不该探真机")

    monkeypatch.setattr(mod, "service_states", boom)
    assert mod.main(["--path", str(p)]) == 1
