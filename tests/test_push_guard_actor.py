"""tests/test_push_guard_actor.py — q-808：push 事件按 tick 分账。

为什么：2026-12-08 之前 push_guard 写 journal 只靠 ops/journal.py 的 ASTOCK_ACTOR，
tick 拉起子进程时多半没继承到，624 条 push 行全落 manual，事后分不清哪一路推的。
口径（只动 actor/task 两个字段，不动 detail、不动三态、不改历史）：
- actor 优先级：--actor > DOUBAO_TICK > ASTOCK_ACTOR > ASTOCK_TASK（补 tick: 前缀）> manual；
- 只读审计：近 N 条 push 行按 actor 分桶（manual 占比 + tick 分桶计数），不补写历史。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))

ACTOR_ENVS = ("DOUBAO_TICK", "ASTOCK_ACTOR", "ASTOCK_TASK")


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_push_guard_actor_under_test", ROOT / "ops" / "push_guard.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pg = _load()


def _clean_env(monkeypatch):
    for key in ACTOR_ENVS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(pg, "_ACTOR_CLI", None)


def _journal(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "journal.jsonl"
    monkeypatch.setenv("ASTOCK_JOURNAL_PATH", str(path))
    return path


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ── actor 来源 ────────────────────────────────────────────────────────────────


def test_actor_from_doubao_tick(tmp_path, monkeypatch):
    """有 DOUBAO_TICK → actor=tick:q-808，detail/target 原样进 journal。"""
    _clean_env(monkeypatch)
    monkeypatch.setenv("DOUBAO_TICK", "tick:q-808")
    path = _journal(tmp_path, monkeypatch)
    pg.jlog("push", "推送成功 head=abc", "github:main")
    rows = _rows(path)
    assert len(rows) == 1
    assert rows[0]["actor"] == "tick:q-808"
    assert rows[0]["action"] == "push"
    assert rows[0]["detail"] == "推送成功 head=abc"
    assert rows[0]["target"] == "github:main"


def test_actor_from_astock_task_gets_tick_prefix(tmp_path, monkeypatch):
    """只有 ASTOCK_TASK=q-815 → actor=tick:q-815，task 字段同时记下任务号。"""
    _clean_env(monkeypatch)
    monkeypatch.setenv("ASTOCK_TASK", "q-815")
    path = _journal(tmp_path, monkeypatch)
    pg.jlog("push", "推送未验证 head=abc", "github:main")
    rows = _rows(path)
    assert rows[0]["actor"] == "tick:q-815"
    assert rows[0]["task"] == "q-815"
    assert rows[0]["detail"] == "推送未验证 head=abc"


def test_actor_astock_actor_wins_over_task(tmp_path, monkeypatch):
    """显式 ASTOCK_ACTOR 优先于任务号（那是调用方自己声明的身份）。"""
    _clean_env(monkeypatch)
    monkeypatch.setenv("ASTOCK_ACTOR", "tick:q-700")
    monkeypatch.setenv("ASTOCK_TASK", "q-815")
    assert pg.resolve_actor() == "tick:q-700"


def test_actor_manual_when_no_env(tmp_path, monkeypatch):
    """三个环境变量都缺失 → manual（照实记，不编造 tick）。"""
    _clean_env(monkeypatch)
    path = _journal(tmp_path, monkeypatch)
    pg.jlog("push", "推送失败[via=直连]｜cls=auth", "github:main")
    rows = _rows(path)
    assert rows[0]["actor"] == "manual"
    assert not rows[0]["task"]


def test_actor_cli_overrides_env(tmp_path, monkeypatch):
    """--actor 显式覆盖优先于环境变量。"""
    _clean_env(monkeypatch)
    monkeypatch.setenv("DOUBAO_TICK", "tick:q-808")
    monkeypatch.setattr(pg, "_ACTOR_CLI", "tick:q-999")
    assert pg.resolve_actor() == "tick:q-999"


# ── detail / rc 不受影响 ─────────────────────────────────────────────────────


def test_actor_never_rewrites_detail(tmp_path, monkeypatch):
    """detail 一个字不加不减（actor 只进独立字段，不许塞进 detail 尾巴）。"""
    _clean_env(monkeypatch)
    monkeypatch.setenv("DOUBAO_TICK", "tick:q-808")
    path = _journal(tmp_path, monkeypatch)
    detail = "推送未验证 head=deadbeef｜local deadbeef｜via=直连｜op=1"
    pg.jlog("push", detail, "github:main")
    assert _rows(path)[0]["detail"] == detail


def test_jlog_never_raises_when_journal_unwritable(tmp_path, monkeypatch):
    """journal 写不进去也不许冒泡：push 的退出码不能被留痕拖坏。"""
    _clean_env(monkeypatch)
    monkeypatch.setenv("DOUBAO_TICK", "tick:q-808")
    monkeypatch.setenv("ASTOCK_JOURNAL_PATH", str(tmp_path))  # 目录当文件：写必失败
    pg.jlog("push", "推送成功 head=abc", "github:main")


def test_simulate_fail_same_rc_and_stdout_with_or_without_tick(tmp_path, monkeypatch, capsys):
    """同一故障演练：有无 DOUBAO_TICK，rc 与 stdout 完全一样，只有 journal 的 actor 变。"""
    _clean_env(monkeypatch)
    monkeypatch.setattr(pg, "FAILURE_LOG", tmp_path / "failures.jsonl")
    path = _journal(tmp_path, monkeypatch)

    rc_a = pg.main(["--simulate-fail", "auth"])
    out_a = capsys.readouterr().out
    rows_a = _rows(path)

    _clean_env(monkeypatch)
    monkeypatch.setenv("DOUBAO_TICK", "tick:q-808")
    path.write_text("", encoding="utf-8")   # 清掉第一轮，只看这一轮落的行
    rc_b = pg.main(["--simulate-fail", "auth"])
    out_b = capsys.readouterr().out
    rows_b = _rows(path)

    assert rc_a == rc_b == pg.RC_PUSH_FAIL
    assert out_a == out_b
    assert [r["actor"] for r in rows_a] == ["manual"]
    assert [r["actor"] for r in rows_b] == ["tick:q-808"]


# ── 只读审计：近 N 条 push 按 actor 分桶 ──────────────────────────────────────


def test_actor_bucket_report_counts(tmp_path):
    """manual 占比 + tick 分桶计数；非 push 行不参与。"""
    path = tmp_path / "journal.jsonl"
    rows = [
        {"ts": "2026-12-08T05:00:00", "action": "push", "actor": "manual", "detail": "a"},
        {"ts": "2026-12-08T05:01:00", "action": "done", "actor": "manual", "detail": "不算"},
        {"ts": "2026-12-08T05:02:00", "action": "push", "actor": "tick:q-1", "detail": "b"},
        {"ts": "2026-12-08T05:03:00", "action": "push", "actor": "manual", "detail": "c"},
        {"ts": "2026-12-08T05:04:00", "action": "push", "actor": "tick:q-2", "detail": "d"},
        {"ts": "2026-12-08T05:05:00", "action": "push", "actor": "manual", "detail": "e"},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")
    before = path.read_bytes()
    rep = pg.actor_bucket_report(50, path)
    assert rep["readable"] is True
    assert rep["total"] == 5 and rep["manual"] == 3
    assert rep["manual_share"] == 0.6
    assert rep["by_actor"] == {"manual": 3, "tick:q-1": 1, "tick:q-2": 1}
    assert rep["since_ts"] == "2026-12-08T05:00:00"
    assert rep["until_ts"] == "2026-12-08T05:05:00"
    assert path.read_bytes() == before  # 只读：一个字节不写
    text = pg.render_actor_buckets(rep, 50)
    assert "PUSH_ACTOR_BUCKETS" in text and "manual 3" in text and "60.0%" in text


def test_actor_bucket_report_only_last_n(tmp_path):
    """只取最近 N 条（窗口外的老行不进分桶）。"""
    path = tmp_path / "journal.jsonl"
    rows = [{"ts": f"2026-12-08T05:0{i}:00", "action": "push",
             "actor": "manual" if i < 3 else "tick:q-9", "detail": str(i)} for i in range(6)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rep = pg.actor_bucket_report(2, path)
    assert rep["total"] == 2 and rep["by_actor"] == {"tick:q-9": 2}
    assert rep["manual_share"] == 0.0


def test_actor_bucket_report_unreadable_is_not_zero(tmp_path):
    """journal 读不出 → readable=False，不冒充「0 条、manual 0%」。"""
    rep = pg.actor_bucket_report(10, tmp_path / "nope.jsonl")
    assert rep["readable"] is False
    assert rep["manual_share"] is None
    assert "读不出" in pg.render_actor_buckets(rep, 10)
