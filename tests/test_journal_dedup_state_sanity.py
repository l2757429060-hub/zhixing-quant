"""tests/test_journal_dedup_state_sanity.py — 冷却状态消毒（q-558）

`data/logs/journal.dedup.json` 是运行时状态：手改、跨机拷贝、时钟回拨都能把它弄脏。
q-466 的承诺是「宁可多落一行，不可漏掉一条」，但旧口径对状态文件是「写什么信什么」，
于是两种脏法会让某个 key **永不释放**、重复永久被吞（`scripts/journal_dedup_audit.py`
drill 5/6 已在 tmp 合成样本上取证：first_epoch 在未来 → suppressed=True 永不解除；
window 写成一年 → 同 key 一年内只留一行）。

这里把「消毒」钉成回归：坏状态只许「少压」，不许「永压」；消毒后的窗口要写回状态自愈；
被抑制的那条事件也要把收口行落盘（收口不能跟着一起吞）。全程只碰 tmp 路径。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jn = _load("ops_journal_state_sanity", "ops/journal.py")


def _rec(**kw) -> dict:
    base = {"ts": jn.now_iso(), "actor": "tick:q-558", "task": "q-558", "action": "warn",
            "target": "drill", "detail": "冷却状态消毒演练", "pid": 0, "host": "test-host"}
    base.update(kw)
    return base


def _write_state(p: Path, payload) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=True), encoding="utf-8")


def _read_state(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _clean_env(monkeypatch) -> None:
    monkeypatch.delenv(jn.DEDUP_ENV, raising=False)
    monkeypatch.delenv(jn.DEDUP_WINDOW_ENV, raising=False)


def test_未来first_epoch不再永久吞事件(tmp_path: Path, monkeypatch):
    """时钟回拨后 first_epoch 领先 now：旧口径恒负 → 永不释放；现在必须放行并自愈。"""
    import time

    _clean_env(monkeypatch)
    journal = tmp_path / "j.jsonl"
    rec = _rec()
    key = jn.dedup_key(rec)
    now = time.time()
    _write_state(jn.dedup_path_for(journal), {
        "version": 1, "window": 1800.0,
        "entries": {key: {"first_ts": "2099-01-01T00:00:00", "first_epoch": now + 3600,
                          "last_ts": "2099-01-01T00:00:00", "last_epoch": now + 3600,
                          "count": 3, "actor": rec["actor"], "action": "warn",
                          "target": rec["target"], "detail": "未来条目"}},
    })

    suppressed, extra = jn.dedup_decide(_rec(), journal, now)

    assert suppressed is False, "时间戳在未来的条目不许再把事件吞掉（旧口径这里恒 True）"
    assert len(extra) == 1 and "x3" in extra[0]["detail"]
    assert "时钟回拨" in extra[0]["detail"], "收口行要写明为什么重算窗口，排障才看得出来"
    state = _read_state(jn.dedup_path_for(journal))
    entry = state["entries"][key]
    assert entry["first_epoch"] <= now + jn.DEDUP_FUTURE_SLACK
    assert "sanitized" not in entry, "新窗口的条目不该还带消毒标记"
    assert entry["count"] == 1, "当前这条是新窗口首条，计数从 1 开始"


def test_消毒后冷却仍然生效_只是有界(tmp_path: Path, monkeypatch):
    """夹完不许继续「永压」，但也不能一刀切掉冷却：窗口内重复照样合并。"""
    import time

    _clean_env(monkeypatch)
    monkeypatch.setenv(jn.DEDUP_WINDOW_ENV, "1")
    journal = tmp_path / "j.jsonl"
    rec = _rec()
    key = jn.dedup_key(rec)
    now = time.time()
    _write_state(jn.dedup_path_for(journal), {
        "version": 1, "window": 1.0,
        "entries": {key: {"first_ts": "2099-01-01T00:00:00", "first_epoch": now + 86400,
                          "count": 1, "actor": rec["actor"], "action": "warn",
                          "target": rec["target"], "detail": "未来条目"}},
    })

    assert jn.dedup_decide(_rec(), journal, now)[0] is False, "窗口重置的第一条必须落盘"
    assert jn.dedup_decide(_rec(), journal, now + 0.5)[0] is True, "重开窗口后窗口内仍要合并"
    assert jn.dedup_decide(_rec(), journal, now + 1.5)[0] is False, "过窗必须释放，不许再永久压"


def test_window被写大回落默认(tmp_path: Path, monkeypatch):
    """状态里的 window 是一年：旧口径同 key 一年只留一行；现在回落到默认 1800s。"""
    import time

    _clean_env(monkeypatch)
    journal = tmp_path / "j.jsonl"
    rec = _rec()
    key = jn.dedup_key(rec)
    now = time.time()
    _write_state(jn.dedup_path_for(journal), {
        "version": 1, "window": 86400.0 * 365,
        "entries": {key: {"first_ts": "2026-01-01T00:00:00", "first_epoch": now - 10000,
                          "count": 1, "actor": rec["actor"], "action": "warn",
                          "target": rec["target"], "detail": "老窗口"}},
    })

    suppressed, extra = jn.dedup_decide(_rec(), journal, now)

    assert suppressed is False, "10000s 早超过 sane 上限对应的 4h，必须释放"
    assert extra == [], "count==1 的过期条目静默丢弃，不留垃圾收口行"
    assert _read_state(jn.dedup_path_for(journal))["window"] == jn.DEDUP_WINDOW, "坏窗口要写回痊愈"


def test_window非有限或负数回落默认(tmp_path: Path, monkeypatch):
    """NaN / inf / 负数窗口都不是「更严的冷却」，而是永不释放或形同关闭。"""
    _clean_env(monkeypatch)
    fallback = jn.DEDUP_WINDOW
    for bad in (float("inf"), float("nan"), -5.0, 0.0, 86400.0 * 365, "abc", None):
        assert jn.sanitize_state_window(bad, fallback) == fallback, f"{bad!r} 应回落默认"
    assert jn.sanitize_state_window(1800.0, fallback) == 1800.0
    assert jn.sanitize_state_window(60.0, fallback) == 60.0
    assert jn.sanitize_state_window(jn.DEDUP_WINDOW_MAX, fallback) == jn.DEDUP_WINDOW_MAX

    state = {"window": float("inf"), "entries": {}}
    window, entries, extra = jn.sanitize_dedup_state(state, 0.0, 5.0)
    assert window == 5.0, "消毒用调用方给的 fallback（环境变量/默认），不是硬编码"
    assert entries == {} and extra == []


def test_坏时间戳条目立刻释放并补收口(tmp_path: Path, monkeypatch):
    """first_epoch 不是数（手改成字符串）：判断不了窗口 → 宁可多落一行，立刻释放。"""
    import time

    _clean_env(monkeypatch)
    journal = tmp_path / "j.jsonl"
    rec = _rec()
    key = jn.dedup_key(rec)
    now = time.time()
    _write_state(jn.dedup_path_for(journal), {
        "version": 1, "window": 1800.0,
        "entries": {key: {"first_ts": "2026-12-07T10:00:00", "first_epoch": "not-a-number",
                          "count": 5, "actor": rec["actor"], "action": "warn",
                          "target": rec["target"], "detail": "坏时间戳"}},
    })

    suppressed, extra = jn.dedup_decide(_rec(), journal, now)

    assert suppressed is False
    assert len(extra) == 1 and "x5" in extra[0]["detail"], "累积的 5 次不能静默丢掉"
    entry = _read_state(jn.dedup_path_for(journal))["entries"].get(key) or {}
    assert entry.get("count") == 1 and entry.get("detail") == rec["detail"], \
        "旧条目释放后，当前这条以新窗口首条重新开户"


def test_坏条目被丢弃且不炸(tmp_path: Path, monkeypatch):
    """非 dict / count 为负 / 缺字段的条目：消毒只丢坏状态，不许抛异常。"""
    import time

    _clean_env(monkeypatch)
    journal = tmp_path / "j.jsonl"
    rec = _rec()
    key = jn.dedup_key(rec)
    now = time.time()
    _write_state(jn.dedup_path_for(journal), {
        "version": 1, "window": 1800.0,
        "entries": {
            "不是字典": "garbage",
            key: {"first_ts": "2026-12-07T10:00:00", "first_epoch": now - 5,
                  "count": -3, "actor": rec["actor"], "action": "warn",
                  "target": rec["target"], "detail": "负数计数"},
        },
    })

    suppressed, extra = jn.dedup_decide(_rec(), journal, now)

    assert suppressed is True, "正常条目仍在窗口内，重复该合并"
    assert extra == [], "count<1 归一成 1 后过期就是静默丢弃，不该冒出 x-2 收口行"
    state = _read_state(jn.dedup_path_for(journal))
    assert "不是字典" not in state["entries"]
    assert state["entries"][key]["count"] == 2, "负数计数按 1 起算，累加后是 2"


def test_环境变量窗口inf回落默认(tmp_path: Path, monkeypatch, capsys):
    """ASTOCK_JOURNAL_DEDUP_WINDOW=inf 等于永不释放，必须挡掉并说明原因。"""
    _clean_env(monkeypatch)
    for raw in ("inf", "1e12", "nan"):
        monkeypatch.setenv(jn.DEDUP_WINDOW_ENV, raw)
        capsys.readouterr()
        assert jn.dedup_window() == jn.DEDUP_WINDOW, f"{raw} 应回落默认"
        assert "按默认" in capsys.readouterr().err
    monkeypatch.setenv(jn.DEDUP_WINDOW_ENV, "1")
    assert jn.dedup_window() == 1.0, "秒级窗口是显式调试口径，不许被下限掐掉"
    monkeypatch.setenv(jn.DEDUP_WINDOW_ENV, "0")
    assert jn.dedup_window() == 0.0, "0 = 不冷却（排障口径），保留"


def test_被抑制时收口行也要落盘(tmp_path: Path, monkeypatch):
    """A 键过期要补 xN、当前这条 B 键被窗口抑制：收口行不许跟着 B 一起被吞。"""
    import time

    _clean_env(monkeypatch)
    journal = tmp_path / "j.jsonl"
    now = time.time()
    rec_a = _rec(target="drill-a", detail="A 键的问题")
    key_a = jn.dedup_key(rec_a)
    rec_b = _rec(target="drill-b", detail="B 键的问题")
    key_b = jn.dedup_key(rec_b)
    _write_state(jn.dedup_path_for(journal), {
        "version": 1, "window": 1800.0,
        "entries": {
            key_a: {"first_ts": "2026-12-07T09:00:00", "first_epoch": now - 5000,
                    "count": 7, "actor": rec_a["actor"], "action": "warn",
                    "target": rec_a["target"], "detail": "A 键的问题"},
            key_b: {"first_ts": jn.now_iso(), "first_epoch": now - 10,
                    "count": 2, "actor": rec_b["actor"], "action": "warn",
                    "target": rec_b["target"], "detail": "B 键的问题"},
        },
    })

    out = jn.write({"action": "warn", "detail": "B 键的问题", "target": "drill-b",
                    "actor": "tick:q-558", "task": "q-558"}, journal)

    assert out.get("dedup") == "suppressed", "B 在窗口内，当前这条该被合并"
    rows = jn.read_all(journal)
    assert len(rows) == 1, "只该落一条：A 的 x7 收口行"
    assert "x7" in rows[0]["detail"] and rows[0]["target"] == "drill-a"


def test_真实写入路径_脏状态不再吞事件(tmp_path: Path, monkeypatch):
    """端到端：状态脏成「未来时间戳」，write() 也必须把这条 warn 落到 journal。"""
    import time

    _clean_env(monkeypatch)
    journal = tmp_path / "j.jsonl"
    rec = _rec()
    key = jn.dedup_key(rec)
    now = time.time()
    _write_state(jn.dedup_path_for(journal), {
        "version": 1, "window": 86400.0 * 365,
        "entries": {key: {"first_ts": "2099-01-01T00:00:00", "first_epoch": now + 86400 * 30,
                          "count": 9, "actor": rec["actor"], "action": "warn",
                          "target": rec["target"], "detail": "未来条目"}},
    })

    out = jn.write({"action": "warn", "detail": "冷却状态消毒演练", "target": "drill",
                    "actor": "tick:q-558", "task": "q-558"}, journal)

    rows = jn.read_all(journal)
    assert out.get("dedup") != "suppressed", "脏状态不许让事件静默消失"
    assert len(rows) == 2
    assert "x9" in rows[0]["detail"], "先补被压掉的 9 次"
    assert rows[1]["detail"] == "冷却状态消毒演练", "当前这条要落盘"
    state = _read_state(jn.dedup_path_for(journal))
    assert state["window"] == jn.DEDUP_WINDOW, "窗口自愈要落回文件，不能只活在内存"
    assert state["entries"][key]["first_epoch"] <= now + jn.DEDUP_FUTURE_SLACK
