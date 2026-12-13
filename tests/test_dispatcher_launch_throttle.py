"""tests/test_dispatcher_launch_throttle.py — q-668 派工器 launch 节流

验收口径（任务原文）：
1. 假 launch 日志写 ``Error: Too many requests (710022004)``；
2. 连续 2 次后 5 分钟内不再发起新 launch（只 hold launch，不写
   ``.dispatcher_off``，不走 402 额度熔断），journal 记一条
   ``reason=rate_limit_backoff``；
3. 同一 tick 多条 launch 至少间隔 3s（可配）；
4. 单测覆盖 429→退避、正常路径不变。
"""

from __future__ import annotations

import importlib.util
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load("dispatcher_launch_throttle_under_test", "ops/dispatcher.py")


# ── 夹具 ────────────────────────────────────────────────────────────────────

def _patch_paths(monkeypatch, tmp_path):
    """状态/开关都落到 tmp，绝不碰生产 ops/.dispatcher_*。"""
    monkeypatch.setattr(dp, "LOCK", tmp_path / ".dispatcher.lock")
    monkeypatch.setattr(dp, "STATE", tmp_path / ".dispatcher_state.json")
    monkeypatch.setattr(dp, "OFF", tmp_path / ".dispatcher_off")
    monkeypatch.setattr(dp, "STOP", tmp_path / ".dispatcher.stop")


def _single_backend(monkeypatch):
    """429 全局退避是单后端口径；多后端由 cli_router 换手，不在本测范围。"""
    monkeypatch.delenv("ASTOCK_MULTI_CLI", raising=False)
    monkeypatch.setenv("ASTOCK_CLI", "dsh")


def _fake_siblings(monkeypatch):
    """退避要写 journal：换成内存假体，不污染生产 journal.jsonl。"""
    rec = {"journal": []}

    def fake(name):
        return types.SimpleNamespace(
            log=lambda action, detail, task="", **kw: rec["journal"].append(
                (action, detail, task)
            )
        )

    monkeypatch.setattr(dp, "_sibling", fake)
    return rec


def _rate_log(tmp_path, name="launch.log"):
    log = tmp_path / name
    log.write_text(
        "Error: Too many requests. Please try again later. (error code 710022004)\n",
        encoding="utf-8",
    )
    return log


def _ok_log(tmp_path, name="ok.log"):
    log = tmp_path / name
    log.write_text("43 passed in 1.2s\n", encoding="utf-8")
    return log


# ── 429 → 退避 ─────────────────────────────────────────────────────────────

def test_429连续两次后全局退避且窗口内不派新活(monkeypatch, tmp_path):
    """连续 2 次 710022004 → rate_backoff 生效，5 分钟内 hold 住 launch。"""
    _patch_paths(monkeypatch, tmp_path)
    _single_backend(monkeypatch)
    rec = _fake_siblings(monkeypatch)
    log = _rate_log(tmp_path)

    first = dp.note_quota_outcome(1, log, "q-a")
    second = dp.note_quota_outcome(1, log, "q-b")
    assert first["rate"] and second["rate"]
    assert second["rate_streak"] == 2

    st = dp.load_state()
    hold = dp.rate_backoff_hold(st, now_ts=time.time() + 1)
    assert hold["hold"] is True
    assert hold["remaining"] >= dp.RATE_BASE_BACKOFF - 5, "至少退避 5 分钟（默认 300s）"
    assert "reason=rate_limit_backoff" in hold["reason"]
    assert rec["journal"][-1][2] == "q-b", "journal 必须能查到是哪一路触发退避"


def test_journal记reason_rate_limit_backoff(monkeypatch, tmp_path):
    """验收要求 journal 里能按 reason=rate_limit_backoff 检索。"""
    _patch_paths(monkeypatch, tmp_path)
    _single_backend(monkeypatch)
    rec = _fake_siblings(monkeypatch)
    dp.note_quota_outcome(1, _rate_log(tmp_path), "q-429")

    details = [d for _a, d, _t in rec["journal"]]
    assert any("reason=rate_limit_backoff" in d for d in details), details


def test_429不写停机开关也不走额度熔断(monkeypatch, tmp_path):
    """限流不是余额耗尽：连击再多次也不许写 .dispatcher_off / quota tripped。"""
    _patch_paths(monkeypatch, tmp_path)
    _single_backend(monkeypatch)
    _fake_siblings(monkeypatch)
    log = _rate_log(tmp_path)

    res = None
    for i in range(4):
        res = dp.note_quota_outcome(1, log, f"q-{i}")
    assert res is not None and res["quota"] is False and res["tripped"] is False

    st = dp.load_state()
    assert int((st.get("quota") or {}).get("streak") or 0) == 0
    assert not (tmp_path / ".dispatcher_off").exists(), "429 只该 hold launch，不该拉硬闸"
    assert not dp.off_switch_info(tmp_path / ".dispatcher_off")["quota"]


def test_退避到点自动恢复(monkeypatch, tmp_path):
    """退避窗口一过 rate_backoff_hold 立即放行，不需要人工删文件。"""
    _patch_paths(monkeypatch, tmp_path)
    _single_backend(monkeypatch)
    _fake_siblings(monkeypatch)
    dp.note_quota_outcome(1, _rate_log(tmp_path), "q-a")

    st = dp.load_state()
    until = dp._ts_epoch(st["rate_backoff"]["until"])
    assert dp.rate_backoff_hold(st, now_ts=until - 1)["hold"] is True
    assert dp.rate_backoff_hold(st, now_ts=until + 1)["hold"] is False


def test_正常路径不变(monkeypatch, tmp_path):
    """rc=0 的正常 tick 不触发退避、不扣两次预算、也不改成功路径。"""
    _patch_paths(monkeypatch, tmp_path)
    _single_backend(monkeypatch)
    _fake_siblings(monkeypatch)
    day = dp._now().date().isoformat()
    st = dp.load_state()
    st.setdefault("launches", {})[day] = 3
    dp.save_state(st)

    res = dp.note_quota_outcome(0, _ok_log(tmp_path), "q-ok")
    assert "rate" not in res and res["quota"] is False
    assert dp.load_state()["launches"][day] == 3, "正常成功一轮不该动预算"
    assert dp.rate_backoff_hold(dp.load_state())["hold"] is False


def test_429这一次不计日预算(monkeypatch, tmp_path):
    """限流失败是平台侧拒绝，不该烧掉当天的唤起额度。"""
    _patch_paths(monkeypatch, tmp_path)
    _single_backend(monkeypatch)
    _fake_siblings(monkeypatch)
    day = dp._now().date().isoformat()
    st = dp.load_state()
    st.setdefault("launches", {})[day] = 3
    dp.save_state(st)

    dp.note_quota_outcome(1, _rate_log(tmp_path), "q-429")
    assert int(dp.load_state()["launches"][day]) == 2


# ── 同 tick 多条 launch 错开 3s（可配） ────────────────────────────────────

def test_单条launch不需要错峰():
    """只有一条可派时不能凭空多等 3 秒（正常路径不变）。"""
    assert dp.stagger_delay(None) == 0.0


def test_同轮多条launch默认错开3秒(monkeypatch):
    monkeypatch.delenv("ASTOCK_LAUNCH_GAP", raising=False)
    assert dp.launch_gap_seconds() == 3.0
    assert dp.stagger_delay(100.0, now_mono=101.0) == 2.0
    assert dp.stagger_delay(100.0, now_mono=103.0) == 0.0
    assert dp.stagger_delay(100.0, now_mono=110.0) == 0.0


def test_错峰间隔可配且非法值回落(monkeypatch):
    monkeypatch.setenv("ASTOCK_LAUNCH_GAP", "0.5")
    assert dp.launch_gap_seconds() == 0.5
    assert abs(dp.stagger_delay(100.0, now_mono=100.1) - 0.4) < 1e-9
    assert dp.stagger_delay(100.0, now_mono=100.6) == 0.0

    monkeypatch.setenv("ASTOCK_LAUNCH_GAP", "0")
    assert dp.stagger_delay(100.0, now_mono=100.0) == 0.0, "0 = 关闭错峰"

    monkeypatch.setenv("ASTOCK_LAUNCH_GAP", "not-a-number")
    assert dp.launch_gap_seconds() == 3.0, "非法值回落默认 3s，不许崩"


def test_错峰只用monotonic_不读墙钟():
    """传入 now_mono 时结果只由它决定（墙钟回拨不影响错峰）。"""
    assert abs(dp.stagger_delay(500.0, now_mono=501.2, gap=3.0) - 1.8) < 1e-9
