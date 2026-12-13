"""tests/test_dispatcher_warn_throttle.py — q-498 派工器 warn 冷却

2026-12-07 现场：journal 当天 5337 条 warn/error 里 5284 条（99%）来自
`dispatcher:<pid>`，其中 4823 条 target 为空；几乎全是 `reconcile｜…`、
`slot_task_mismatch｜…`、`stop 文件陈旧 1200s…` 这三类。
q-466 已有按 `(actor, action, target)` 的 1800s 冷却，但有两处漏：
  ① 冷却键里的 actor 带 pid，而派工器是每轮重启的短进程（当天 40 个不同 pid），
     每个新进程都是「新 key」，各写一遍；
  ② `stop 文件陈旧 1200s（超 900s）` 这类消息没有 ｜ 分隔，取首 24 字做兜底键时
     秒数随调用变化，key 跟着漂移。

验收口径（q-498）：同一 (action, detail 指纹, target) 冷却窗内只落一条，
窗口到期后补收口行写「期间又 N 次」；不同指纹各写一条；
测试进程写 journal 一律走临时路径，不灌生产。
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jn = _load("ops_journal_warn_under_test", "ops/journal.py")


def _rows(p: Path) -> list[dict]:
    return jn.read_all(p)


def _warn(p: Path, detail: str, actor: str = "dispatcher:1001", target: str = "") -> dict:
    return jn.log("warn", detail, target, actor_id=actor, path=p)


# ── 冷却基本功 ──────────────────────────────────────────────────────────

def test_three_rounds_same_stop_warn_writes_one_line(tmp_path: Path):
    """连续 3 轮同一 stop 清理只写 1 行 journal。"""
    p = tmp_path / "j.jsonl"
    recs = [_warn(p, "stop 空壳文件视为无效，已清除") for _ in range(3)]
    assert [r.get("dedup") for r in recs[1:]] == ["suppressed", "suppressed"]
    assert len(_rows(p)) == 1


def test_different_fingerprints_each_write_one_line(tmp_path: Path):
    """指纹不同仍各写 1 行：降噪不能把三类 stop 问题并成一条。"""
    p = tmp_path / "j.jsonl"
    for detail in (
        "stop 空壳文件视为无效，已清除",
        "stop 文件陈旧 1200s（超 900s），已清除",
        "stop 记录 pid 999999 已不存活，已清除",
    ):
        _warn(p, detail)
    details = [r["detail"] for r in _rows(p)]
    assert len(details) == 3
    assert len(set(details)) == 3


def test_age_digits_do_not_split_key(tmp_path: Path):
    """同一类陈旧 stop，秒数变了（1200 → 1201）不该换 key。"""
    p = tmp_path / "j.jsonl"
    _warn(p, "stop 文件陈旧 1200s（超 900s），已清除")
    _warn(p, "stop 文件陈旧 1201s（超 900s），已清除")
    _warn(p, "stop 文件陈旧 1202s（超 900s），已清除")
    assert len(_rows(p)) == 1


def test_window_expiry_emits_merge_summary(tmp_path: Path, monkeypatch):
    """窗口到期后的下一条先补收口行，写明「期间又 N 次」。"""
    monkeypatch.setenv(jn.DEDUP_WINDOW_ENV, "0.8")
    p = tmp_path / "j.jsonl"
    _warn(p, "stop 空壳文件视为无效，已清除")
    _warn(p, "stop 空壳文件视为无效，已清除")  # 窗内，压成 count=2
    time.sleep(1.0)
    _warn(p, "stop 空壳文件视为无效，已清除")  # 过窗 → 补收口 + 开新窗
    rows = _rows(p)
    assert len(rows) == 3
    assert rows[0]["detail"] == "stop 空壳文件视为无效，已清除"
    assert "期间又 1 次" in rows[1]["detail"]
    assert rows[1]["detail"].startswith("同一问题窗内共 2 条")
    assert rows[2]["detail"] == "stop 空壳文件视为无效，已清除"


# ── 跨进程：actor 家族归一 ───────────────────────────────────────────────

def test_dispatcher_pids_share_one_window(tmp_path: Path):
    """同一天 40 个 dispatcher:<pid> 是同一个写源，合起来只留一条。"""
    p = tmp_path / "j.jsonl"
    for pid in (2300, 34164, 37448, 25688):
        _warn(p, "reconcile｜队列在跑 q-444 但槽位缺记，已补登", actor=f"dispatcher:{pid}")
    rows = _rows(p)
    assert len(rows) == 1
    assert rows[0]["actor"] == "dispatcher:2300"  # 记录仍留真 pid，排障不受影响


def test_actor_family_keeps_tick_tasks_separate(tmp_path: Path):
    """tick:q-1 与 tick:q-2 是两个任务，绝不合并。"""
    p = tmp_path / "j.jsonl"
    _warn(p, "reconcile｜队列在跑 q-444 但槽位缺记，已补登", actor="tick:q-001")
    _warn(p, "reconcile｜队列在跑 q-444 但槽位缺记，已补登", actor="tick:q-002")
    assert len(_rows(p)) == 2


def test_actor_family_pure_function():
    assert jn.actor_family("dispatcher:2300") == "dispatcher"
    assert jn.actor_family("dispatcher") == "dispatcher"
    assert jn.actor_family("orchestrator:77") == "orchestrator"
    assert jn.actor_family("tick:q-498") == "tick:q-498"
    assert jn.actor_family("manual") == "manual"
    assert jn.actor_family("") == ""
    # 只有纯数字尾才算 pid；`dispatcher:q-1` 不是 pid，保持原样
    assert jn.actor_family("dispatcher:q-1") == "dispatcher:q-1"


# ── 测试进程隔离：默认写入口可注入 ───────────────────────────────────────

def test_default_archive_honours_env(monkeypatch, tmp_path: Path):
    """ASTOCK_JOURNAL_PATH 指哪写哪，生产 journal 一个字节不动。"""
    sink = tmp_path / "injected.jsonl"
    monkeypatch.setenv(jn.JOURNAL_PATH_ENV, str(sink))
    assert jn.default_archive() == sink
    before = jn.ARCHIVE.stat().st_size if jn.ARCHIVE.exists() else 0
    jn.log("warn", "q-498 注入测试", actor_id="dispatcher:9999")
    assert sink.exists() and len(_rows(sink)) == 1
    after = jn.ARCHIVE.stat().st_size if jn.ARCHIVE.exists() else 0
    assert after == before


def test_dispatcher_warn_end_to_end_writes_to_injected_path(monkeypatch, tmp_path: Path):
    """走 dispatcher._journal_warn 的真实路径：3 轮同一 stop 清理 → 注入文件里 1 行。"""
    sink = tmp_path / "injected.jsonl"
    monkeypatch.setenv(jn.JOURNAL_PATH_ENV, str(sink))
    dp = _load("dispatcher_warn_under_test", "ops/dispatcher.py")
    for _ in range(3):
        dp._journal_warn("stop 空壳文件视为无效，已清除")
    rows = [r for r in _rows(sink) if r["detail"] == "stop 空壳文件视为无效，已清除"]
    assert len(rows) == 1
    assert rows[0]["actor"].startswith("dispatcher:")
