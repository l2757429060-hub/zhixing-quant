"""tests/test_dispatcher_noise_audit.py — 派工器 warn 噪声归因口径（q-529）

覆盖：
    - 空 target 判定（空串 / 纯空白 / None）
    - detail → 分类词（含 reconcile 四个子类的先后、收口行不能混进 reconcile）
    - 放大倍数 / 峰值分钟 / 近窗口速率
    - 120s 滑窗最大重复与间隔中位数（同秒重复也要数进去）
    - reconcile→reap 成对指纹（超出间隔的不算）
    - 三态判定 active / resolved / quiet
    - 端到端：临时 journal（含一条坏行）→ JSON schema=1、坏行计数、真实字节占比
    - 红线：脚本对 journal 只读（源码里没有写盘/删除/Popen）
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import dispatcher_noise_audit as D  # noqa: E402

BASE = datetime(2026, 12, 7, 11, 0, 0)


def rec(*, ts=None, pid=2300, detail="", target="", action="warn", actor=None):
    return {
        "ts": (ts or BASE).isoformat(timespec="seconds"),
        "actor": actor or f"dispatcher:{pid}",
        "task": "",
        "action": action,
        "target": target,
        "detail": detail,
        "pid": pid,
        "host": "DESKTOP-XXXXXXX",
    }


def backfill(task, *, ts=None, pid=2300):
    return rec(ts=ts, pid=pid,
               detail=f"reconcile｜队列在跑 {task} 但槽位缺记，已补登（pid=null, source=queue）")


def mismatch(task, *, ts=None, pid=2300, holder=None):
    extra = f"（{task} 现由 {holder} 拿着）" if holder else ""
    return rec(ts=ts, pid=pid,
               detail=f"slot_task_mismatch｜派出 {task}，实际认领 无{extra}")


def reap(task, *, ts=None, pid=2300):
    return rec(ts=ts, pid=pid, action="reap",
               detail=f"槽位回收 task={task} pid=None rc=None（cmd 包装与后代均无存活，二次确认 2s）")


# ---------------------------------------------------------------- 基础口径


def test_empty_target_definition():
    assert D.is_empty_target({"target": ""})
    assert D.is_empty_target({"target": "   "})
    assert D.is_empty_target({"target": None})
    assert D.is_empty_target({})
    assert not D.is_empty_target({"target": "q-444"})


def test_classify_reconcile_subtypes():
    assert D.classify_detail("reconcile｜队列在跑 q-1 但槽位缺记，已补登（pid=null, source=queue）") \
        == "reconcile.backfill_null"
    assert D.classify_detail("reconcile｜q-2 进程仍存活但队列尚未 in_progress，暂留 pending_claim") \
        == "reconcile.keep_pending_claim"
    assert D.classify_detail("reconcile｜q-3 已 done，移除陈旧槽位（pid 19860 为启动外壳）") \
        == "reconcile.drop_stale_slot"
    assert D.classify_detail("reconcile｜q-4 槽位 pid 999 已不存活，但队列仍 in_progress") \
        == "reconcile.dead_pid"
    assert D.classify_detail("reconcile｜别的什么话") == "reconcile.other"


def test_classify_other_kinds_and_marker_not_reconcile():
    assert D.classify_detail("slot_task_mismatch｜派出 q-444，实际认领 无") == "slot_task_mismatch"
    assert D.classify_detail("stop 文件陈旧 1200s（超 900s），已清除") == "slots.stop_housekeeping"
    # 收口行正文里有 reconcile，但它是冷却层的账，不能算回填
    marker = ("同一问题窗内共 975 条（期间又 974 次｜x975）已合并｜首条 2026-12-07T12:14:45"
              "｜reconcile｜队列在跑 q-444 但槽位缺记，已补登（pid=null, source=queue）")
    assert D.classify_detail(marker) == "journal.merged_marker"
    assert D.classify_detail("") == "other"


def test_task_of_detail():
    assert D.task_of_detail("reconcile｜队列在跑 q-444 但槽位缺记") == "q-444"
    assert D.task_of_detail("stop 空壳文件视为无效") == ""


# ---------------------------------------------------------------- 统计


def test_burst_counts_same_second_repeats():
    rows = [backfill("q-444", ts=BASE + timedelta(seconds=5 * i)) for i in range(10)]
    rows.append(backfill("q-444", ts=BASE))          # 同秒重复一条
    burst = D.burst_table([r for r in rows])[0]
    assert burst["lines"] == 11
    assert burst["task"] == "q-444"
    assert burst["max_repeat_in_window"] >= 10
    assert burst["gap_median_sec"] in (0.0, 5.0)


def test_burst_window_does_not_count_slow_repeats():
    rows = [backfill("q-444", ts=BASE + timedelta(seconds=600 * i)) for i in range(3)]
    burst = D.burst_table(rows)[0]
    assert burst["max_repeat_in_window"] == 1, "10 分钟一条不能算爆发"


def test_amplification_and_pid_table():
    rows = [backfill("q-444") for _ in range(6)] + [mismatch("q-444") for _ in range(2)]
    table = D.per_pid_table(rows)[0]
    assert table["pid"] == "2300"
    assert table["lines"] == 8
    assert table["distinct"] == 2
    assert table["amplification"] == 4.0
    assert table["top_tasks"][0] == ["q-444", 8]


def test_pid_table_unknown_pid_grouped():
    rows = [backfill("q-1", pid=0), backfill("q-2", pid=None)]
    table = D.per_pid_table(rows)
    assert len(table) == 1 and table[0]["pid"] == "unknown"
    assert table[0]["lines"] == 2


def test_loop_pairs_requires_reap_within_gap():
    rows = [
        backfill("q-444", ts=BASE),
        reap("q-444", ts=BASE + timedelta(seconds=5)),
        backfill("q-444", ts=BASE + timedelta(seconds=10)),
        reap("q-449", ts=BASE + timedelta(seconds=11)),
        backfill("q-449", ts=BASE + timedelta(seconds=200)),   # 回收早太多，不算同轮
    ]
    # 只有 BASE 那条后面 10s 内出现了回收；BASE+10 那条的回收在它之前
    assert D.loop_pairs(rows) == {"q-444": 1}


def test_merged_suppressed_sums_xn_by_inner_kind():
    rows = [
        rec(detail="同一问题窗内共 975 条（期间又 974 次｜x975）已合并｜首条 x｜"
                   "reconcile｜队列在跑 q-444 但槽位缺记，已补登（pid=null, source=queue）"),
        rec(detail="同一问题窗内共 36 条（期间又 35 次｜x36）已合并｜首条 x｜"
                   "slot_task_mismatch｜派出 q-444，实际认领 无"),
        rec(detail="不一致但没带 xN 的收口行"),
    ]
    ms = D.merged_suppressed(rows)
    assert ms["total"] == 1011
    assert ms["by_kind"] == {"reconcile.backfill_null": 975, "slot_task_mismatch": 36}


# ---------------------------------------------------------------- 判定


def _flood_rows(minutes=20, per_minute=60, pid=2300):
    rows = []
    for m in range(minutes):
        for s in range(per_minute):
            rows.append(backfill("q-444", ts=BASE + timedelta(minutes=m, seconds=s)))
    return rows


def test_verdict_active_when_recent_rate_high():
    rows = _flood_rows(minutes=2, per_minute=60)
    snap = D.summarize(rows)
    assert snap["verdict"] == "active"
    assert snap["warn"]["recent_rate_per_min"] > D.FLOOD_RPM
    assert any("对账↔回收互打" in a for a in snap["advice"])


def test_verdict_resolved_when_flood_stopped():
    rows = _flood_rows(minutes=5, per_minute=60)
    # 之后 45 分钟安静，只有 3 条零散 warn（最近 30 分钟窗口里因此没有洪流行）
    tail = [mismatch("q-500", ts=BASE + timedelta(minutes=45 + i)) for i in range(3)]
    snap = D.summarize(rows + tail)
    assert snap["verdict"] == "resolved"
    assert snap["warn"]["peak_minute"]["lines"] >= D.FLOOD_RPM


def test_verdict_quiet_below_threshold():
    rows = [backfill("q-1", ts=BASE + timedelta(seconds=i)) for i in range(10)]
    assert D.summarize(rows)["verdict"] == "quiet"


# ---------------------------------------------------------------- 端到端


def test_end_to_end_tmp_journal_with_bad_line(tmp_path):
    path = tmp_path / "journal.jsonl"
    lines = []
    for rec_ in _flood_rows(minutes=3, per_minute=40):
        lines.append(json.dumps(rec_, ensure_ascii=False))
    lines.append('{"ts": "2026-12-07T11:00:00"} 半行残片')  # 坏行
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rows, bad = D.load_rows(path)
    assert bad == 1
    assert len(rows) == 120
    snap = D.summarize(rows, bad_lines=bad, journal_bytes=path.stat().st_size,
                       noise_bytes=len("\n".join(lines[:20]).encode()))
    assert snap["schema"] == 1
    assert snap["journal"]["bad_lines"] == 1
    assert snap["warn"]["empty_target"] == 120
    assert snap["by_kind"]["reconcile.backfill_null"] == 120
    assert snap["warn"]["dispatcher_share_pct"] == 100.0


def test_cli_json_and_exit_code(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in _flood_rows(minutes=2))
                    + "\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "dispatcher_noise_audit.py"),
                          "--journal", str(path), "--json"],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 1, out.stderr
    payload = json.loads(out.stdout)
    assert payload["schema"] == 1
    assert payload["verdict"] == "active"
    assert payload["by_pid"][0]["pid"] == "2300"

    quiet_path = tmp_path / "quiet.jsonl"
    quiet_path.write_text(json.dumps(backfill("q-1"), ensure_ascii=False) + "\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "dispatcher_noise_audit.py"),
                          "--journal", str(quiet_path), "--json"],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0
    assert json.loads(out.stdout)["verdict"] == "quiet"


def test_cli_window_filter(tmp_path):
    path = tmp_path / "journal.jsonl"
    rows = _flood_rows(minutes=4, per_minute=30)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "dispatcher_noise_audit.py"),
                          "--journal", str(path), "--since", "2026-12-07T11:02",
                          "--until", "2026-12-07T11:02:59", "--json"],
                         capture_output=True, text=True, encoding="utf-8")
    payload = json.loads(out.stdout)
    assert payload["journal"]["rows"] == 30, payload["journal"]


def test_cli_missing_journal_rc2(tmp_path):
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "dispatcher_noise_audit.py"),
                          "--journal", str(tmp_path / "nope.jsonl")],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 2


# ---------------------------------------------------------------- 只读红线


def test_script_is_read_only():
    src = (ROOT / "scripts" / "dispatcher_noise_audit.py").read_text(encoding="utf-8")
    forbidden = (r"\.write_text\(", r"\.write_bytes\(", r"open\([^)]*,\s*['\"][wa]",
                 r"os\.remove", r"os\.unlink", r"subprocess\.Popen", r"\.unlink\(")
    for pattern in forbidden:
        assert not re.search(pattern, src), f"审计脚本不许写盘/删除/拉起进程：{pattern}"
    # 唯一的写入口是 stdout 打印
    assert "print(" in src