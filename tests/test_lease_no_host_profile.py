"""scripts/lease_no_host_profile.py 的单测（q-617）。

守四件事：
1. 分桶边界左闭右开（30 分钟落在 ``[30,60)`` 而不是 ``[0,30)``，120 分钟单独一档）；
2. 「无宿主」只认 holder_pid 为空或 0——真持有 pid 的租约不许被算进去（否则画像夸大）；
3. journal 侧只数 ``reclaim`` 且 ``holder_pid=0`` 的行，death 码分得开（hard_line / pid_dead）；
4. 只读：跑一遍前后 ``ops/queue.json`` 与 ``data/logs/journal.jsonl`` 字节不变。
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import lease_no_host_profile as prof  # noqa: E402

NOW = datetime(2026, 12, 7, 16, 0, 0)


def _item(iid, *, status="in_progress", holder_pid=None, minutes_ago=10, claimed_by=None):
    claimed_at = (NOW - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")
    return {"id": iid, "status": status, "holder_pid": holder_pid,
            "claimed_at": claimed_at, "claimed_by": claimed_by or f"tick:{iid}"}


def _write_queue(tmp_path: Path, items: list[dict]) -> Path:
    path = tmp_path / "queue.json"
    path.write_text(json.dumps({"version": 1, "items": items}, ensure_ascii=False), encoding="utf-8")
    return path


def _write_journal(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "journal.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")
    return path


# ── 1. 分桶 ────────────────────────────────────────────────────────────────

def test_bucket_boundaries_left_closed_right_open():
    assert prof.bucket_of(0) == "[0,30)"
    assert prof.bucket_of(29.9) == "[0,30)"
    assert prof.bucket_of(30) == "[30,60)", "30 分钟必须进第二档（左闭右开）"
    assert prof.bucket_of(89.99) == "[60,90)"
    assert prof.bucket_of(90) == "[90,120)"
    assert prof.bucket_of(119.9) == "[90,120)"
    assert prof.bucket_of(120) == "[120min,∞)", "硬线及以上单独一档"


def test_bucket_negative_age_falls_into_first_bucket():
    """时钟回拨/claimed_at 写成未来：归第一档，不许崩。"""
    assert prof.bucket_of(-5) == "[0,30)"


# ── 2. 无宿主判定 ──────────────────────────────────────────────────────────

def test_is_no_host_only_for_empty_or_zero_pid():
    assert prof.is_no_host({"holder_pid": None}) is True
    assert prof.is_no_host({"holder_pid": 0}) is True
    assert prof.is_no_host({"holder_pid": "0"}) is True
    assert prof.is_no_host({}) is True
    assert prof.is_no_host({"holder_pid": 4242}) is False
    assert prof.is_no_host({"holder_pid": "4242"}) is False


def test_profile_queue_excludes_real_holder_and_counts_share():
    items = [
        _item("q-a", holder_pid=None, minutes_ago=10),     # 无宿主
        _item("q-b", holder_pid=0, minutes_ago=95),        # 无宿主，落在 [90,120)
        _item("q-c", holder_pid=4242, minutes_ago=200),    # 真持有：不算
        _item("q-d", status="pending", holder_pid=None),   # 不在跑：不算
    ]
    p = prof.profile_queue(items, now=NOW)
    assert p["in_progress"] == 3
    assert p["no_host"] == 2
    assert p["no_host_share"] == round(2 / 3, 4)
    assert p["buckets"] == {"[0,30)": 1, "[90,120)": 1}
    assert p["at_hard_line"] == 0


def test_profile_queue_counts_hard_line():
    p = prof.profile_queue([_item("q-x", holder_pid=None, minutes_ago=130)], now=NOW)
    assert p["at_hard_line"] == 1 and p["buckets"] == {"[120min,∞)": 1}
    assert p["rows"][0]["age_min"] == 130.0


def test_profile_queue_missing_claimed_at_goes_unknown():
    item = {"id": "q-y", "status": "in_progress", "claimed_at": None, "holder_pid": None}
    p = prof.profile_queue([item], now=NOW)
    assert p["buckets"] == {"unknown": 1} and p["rows"][0]["age_min"] is None


# ── 3. journal 侧 ──────────────────────────────────────────────────────────

def test_profile_journal_splits_no_host_by_death_code():
    rows = [
        {"ts": "2026-12-07T15:22:29", "action": "reclaim", "task": "q-477",
         "detail": "hard_line｜reap 确认...｜原 claimed_by=Q｜holder_pid=0｜expect_pid=0"},
        {"ts": "2026-12-07T15:42:28", "action": "reclaim", "task": "q-600",
         "detail": "pid_dead｜已退出｜原 claimed_by=Q｜holder_pid=45880｜expect_pid=45880"},
        {"ts": "2026-12-07T15:42:28", "action": "reclaim", "task": "q-700",
         "detail": "pid_dead｜已退出｜原 claimed_by=Q｜holder_pid=0｜expect_pid=0"},
        {"ts": "2026-12-06T20:00:00", "action": "reclaim", "task": "q-old",
         "detail": "hard_line｜旧日的行｜holder_pid=0"},          # 不是今天
        {"ts": "2026-12-07T15:00:00", "action": "gitlock", "task": "",
         "detail": "holder_pid=0"},                               # 不是 reclaim
    ]
    p = prof.profile_journal(rows, day="2026-12-07")
    assert p["reclaim_rows"] == 3
    assert p["no_host_rows"] == 2
    assert p["by_death"] == {"hard_line": 1, "pid_dead": 1}
    assert p["tasks"] == ["q-477", "q-700"]


def test_profile_journal_empty_is_zero_not_error():
    p = prof.profile_journal([], day="2026-12-07")
    assert p == {"reclaim_rows": 0, "no_host_rows": 0, "no_host_share": 0.0,
                 "by_death": {}, "tasks": []}


def test_read_journal_skips_broken_lines(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text('{"action":"claim"}\nnot json\n\n{"action":"reclaim"}\n', encoding="utf-8")
    assert [r["action"] for r in prof.read_journal(path)] == ["claim", "reclaim"]


# ── 4. build 组装 + 只读 ───────────────────────────────────────────────────

def test_build_end_to_end(tmp_path):
    q = _write_queue(tmp_path, [_item("q-a", holder_pid=None, minutes_ago=15)])
    j = _write_journal(tmp_path, [
        {"ts": "2026-12-07T15:22:29", "action": "reclaim", "task": "q-477",
         "detail": "hard_line｜x｜holder_pid=0｜expect_pid=0"}])
    payload = prof.build(queue_path=q, journal_path=j, now=NOW)
    assert payload["queue"]["no_host"] == 1
    assert payload["journal"]["no_host_rows"] == 1
    assert payload["now"] == "2026-12-07T16:00:00"
    assert "无宿主租约画像" in prof.render(payload)


def test_build_is_read_only_on_production_files():
    q_path = ROOT / "ops" / "queue.json"
    j_path = ROOT / "data" / "logs" / "journal.jsonl"
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
              for p in (q_path, j_path)}
    prof.build(queue_path=q_path, journal_path=j_path)
    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
             for p in (q_path, j_path)}
    assert before == after, "画像工具不许写队列/journal"


def test_cli_json_returns_payload(tmp_path, capsys):
    q = _write_queue(tmp_path, [_item("q-a", holder_pid=None, minutes_ago=5)])
    j = _write_journal(tmp_path, [])
    rc = prof.main(["--queue", str(q), "--journal", str(j), "--now", "2026-12-07T16:00:00", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["queue"]["no_host"] == 1
