"""tests/test_journal_day_boundary_audit.py — journal 跨零点分桶审计（q-596）的单测。

钉住五件事：
  1 无时区 ts 按本地墙钟落桶：23:59 归当天、00:01 归次日，交易夜归属把 00:01 退回前一天；
  2 带偏移/Z 的 ts 先换成本地钟再落桶：16:30Z 在 +08:00 下是次日 00:30，不能按 UTC 日算成当天；
  3 跨零点拆段只看「间隔 ≤ gap」的相邻记录：2 分钟断点算拆段，5 小时不算，gap 参数能改结论；
  4 被拆最狠的 actor 排序按 split_records，且输出现有 top3 字段；
  5 行级口径：EVT 协议线/坏 JSON/坏 ts 单独计数并给样本，空文件 rc=1、缺文件 rc=2。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


jba = _load("journal_day_boundary_audit_under_test", "scripts/journal_day_boundary_audit.py")

TZ8 = jba.timezone(jba.timedelta(hours=8))


def _rec(ts, actor, action="claim", **kw):
    row = {"ts": ts, "actor": actor, "task": "", "action": action,
           "target": "", "detail": "", "pid": 992, "host": "DESKTOP-XXXXXXX"}
    row.update(kw)
    return json.dumps(row, ensure_ascii=False)


def _write(tmp_path, lines, name="journal.jsonl") -> Path:
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _load_file(tmp_path, lines):
    p = _write(tmp_path, lines)
    return jba.load_records(p, TZ8)


# ---------- 1 无时区 ts：本地日 + 交易夜 ----------

def test_naive_ts_buckets_by_local_wall_clock(tmp_path):
    recs, counts, _ = _load_file(tmp_path, [
        _rec("2026-12-06T23:59:00", "tick:q-1"),
        _rec("2026-12-07T00:01:00", "tick:q-1"),
    ])
    s = jba.analyse(recs)
    assert counts["json_ok"] == 2
    assert s["by_local_day"] == {"2026-12-06": 1, "2026-12-07": 1}
    # 00:01 属于 12-06 那一夜
    assert s["night_window"]["by_session_day"] == {"2026-12-06": 2}
    assert s["night_window"]["records"] == 2
    assert s["night_window"]["moved_by_session_day"] == 1
    assert recs[1]["session_day"] == "2026-12-06"


# ---------- 2 带时区：先换本地钟，不按 UTC 日 ----------

def test_utc_z_is_converted_before_bucketing(tmp_path):
    # 16:30Z = 本地 12-08 00:30；按 UTC 日会被记成 12-07（跨日错位）
    recs, _, _ = _load_file(tmp_path, [_rec("2026-12-07T16:30:00Z", "tick:q-2")])
    s = jba.analyse(recs)
    assert s["by_local_day"] == {"2026-12-08": 1}
    row = recs[0]
    assert row["ts"].hour == 0 and row["ts"].minute == 30
    assert row["local_day"] == "2026-12-08"
    assert row["session_day"] == "2026-12-07"


def test_explicit_offset_is_converted_to_local(tmp_path):
    # -05:00 的 12-07 23:59 = 本地 12-08 12:59
    recs, _, _ = _load_file(tmp_path, [_rec("2026-12-07T23:59:00-05:00", "tick:q-3")])
    s = jba.analyse(recs)
    assert s["by_local_day"] == {"2026-12-08": 1}
    assert recs[0]["ts"].hour == 12


def test_utc_offset_argument_changes_bucket(tmp_path):
    p = _write(tmp_path, [_rec("2026-12-07T16:30:00Z", "tick:q-4")])
    utc_recs, _, _ = jba.load_records(p, jba.timezone(jba.timedelta(0)))
    utc_s = jba.analyse(utc_recs)
    assert utc_s["by_local_day"] == {"2026-12-07": 1}   # 对照：UTC 日
    local_recs, _, _ = jba.load_records(p, TZ8)
    assert jba.analyse(local_recs)["by_local_day"] == {"2026-12-08": 1}


# ---------- 3 窗口边界 ----------

def test_window_boundaries():
    def at(h, m=0):
        return jba.datetime(2026, 12, 7, h, m, tzinfo=TZ8)

    assert jba.in_night_window(at(21, 0)) is True
    assert jba.in_night_window(at(23, 59)) is True
    assert jba.in_night_window(at(0, 0)) is True
    assert jba.in_night_window(at(1, 59)) is True
    assert jba.in_night_window(at(2, 0)) is False
    assert jba.in_night_window(at(20, 59)) is False
    assert jba.session_day(at(1, 59)).isoformat() == "2026-12-06"
    assert jba.session_day(at(21, 0)).isoformat() == "2026-12-07"
    assert jba.session_day(at(12, 0)).isoformat() == "2026-12-07"


# ---------- 4 跨零点拆段 ----------

def test_split_needs_gap_within_threshold(tmp_path):
    recs, _, _ = _load_file(tmp_path, [
        _rec("2026-12-06T23:58:00", "tick:q-fast"),
        _rec("2026-12-07T00:00:30", "tick:q-fast"),     # +2.5 分钟 → 断点
        _rec("2026-12-06T23:10:00", "tick:q-slow"),
        _rec("2026-12-07T04:10:00", "tick:q-slow"),     # +5 小时 → 不是同一 run
    ])
    s = jba.analyse(recs, gap_minutes=45)
    assert s["midnight"]["boundaries"] == 1
    assert s["midnight"]["split_actors"] == 1
    assert s["top_actors"][0]["actor"] == "tick:q-fast"
    assert s["top_actors"][0]["split_records"] == 2
    assert s["top_actors"][0]["midnight_crossings"] == 1


def test_gap_min_argument_can_make_boundary_disappear(tmp_path):
    recs, _, _ = _load_file(tmp_path, [
        _rec("2026-12-06T23:40:00", "tick:q-g"),
        _rec("2026-12-07T00:20:00", "tick:q-g"),        # +40 分钟
    ])
    assert jba.analyse(recs, gap_minutes=45)["midnight"]["boundaries"] == 1
    assert jba.analyse(recs, gap_minutes=20)["midnight"]["boundaries"] == 0


def test_run_records_split_before_after(tmp_path):
    recs, _, _ = _load_file(tmp_path, [
        _rec("2026-12-06T23:56:00", "tick:q-r", "claim"),
        _rec("2026-12-06T23:58:00", "tick:q-r", "progress"),
        _rec("2026-12-07T00:02:00", "tick:q-r", "done"),
    ])
    s = jba.analyse(recs, gap_minutes=45)
    top = s["top_actors"][0]
    assert top["split_runs"] == 1
    assert (top["before"], top["after"]) == (2, 1)
    assert top["worst_run"]["records"] == 3
    assert top["worst_run"]["max_gap_min"] == 4.0


# ---------- 5 排序与行级口径 ----------

def test_top_actors_ordered_by_split_records(tmp_path):
    lines = []
    for i in range(4):
        lines.append(_rec(f"2026-12-06T23:{50 + i:02d}:00", "tick:q-big"))
        lines.append(_rec(f"2026-12-07T00:{1 + i:02d}:00", "tick:q-big"))
    lines += [
        _rec("2026-12-06T23:59:00", "tick:q-small"),
        _rec("2026-12-07T00:01:00", "tick:q-small"),
    ]
    recs, _, _ = _load_file(tmp_path, lines)
    s = jba.analyse(recs, gap_minutes=45)
    assert [a["actor"] for a in s["top_actors"]][:2] == ["tick:q-big", "tick:q-small"]
    assert s["top_actors"][0]["split_records"] == 8
    assert s["midnight"]["split_actors"] == 2


def test_line_counts_and_samples(tmp_path):
    recs, counts, samples = _load_file(tmp_path, [
        _rec("2026-12-07T10:00:00", "tick:q-ok"),
        "EVT=claim by=tick:q-evt id=q-9 rc=0 at=2026-12-07T10:00:01",
        "{broken json",
        _rec("not-a-time", "tick:q-bad"),
        _rec("", "tick:q-missing"),
    ])
    assert counts["json_ok"] == 1
    assert counts["evt"] == 1
    assert counts["bad_json"] == 1
    assert counts["bad_ts"] == 1
    assert counts["missing_ts"] == 1
    assert len(samples["bad_ts"]) == 1
    # EVT 行不并入记录：否则同一认领事件会被算两次
    assert len(recs) == 1


def test_cli_json_and_text(tmp_path, capsys):
    p = _write(tmp_path, [
        _rec("2026-12-06T23:59:00", "tick:q-cli"),
        _rec("2026-12-07T00:01:00", "tick:q-cli"),
    ])
    rc = jba.main(["--path", str(p), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["records"] == 2
    assert payload["night_window"]["moved_by_session_day"] == 1
    assert payload["top_actors"][0]["actor"] == "tick:q-cli"

    rc = jba.main(["--path", str(p)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "跨零点拆段" in text
    assert "被自然日切开 1 条" in text


def test_cli_empty_and_missing(tmp_path, capsys):
    empty = _write(tmp_path, [], name="empty.jsonl")
    assert jba.main(["--path", str(empty)]) == 1
    assert jba.main(["--path", str(tmp_path / "nope.jsonl")]) == 2
    assert jba.main(["--path", str(empty), "--gap-min", "-1"]) == 2
    capsys.readouterr()
