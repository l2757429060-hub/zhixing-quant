"""冷却并发压测夹具（scripts/journal_dedup_stress.py）的单测。

覆盖三类：
1. 纯函数判定：`judge()` 的四条分支（干净 / count 丢失 / 同窗重复落盘 / 键被拆开）、
   `judge_control()` 的两条分支（对照成立 / 对照没拉开差距）、`check_expiry()` 的通过与否；
2. 读数函数：`state_counts` / `read_journal` 对缺失文件、坏行的处置；
3. 真实调用：tmp 上跑小体量（4×20）——同类只落 1 行且 count=80、两类各落 1 行各 40、
   关冷却后 80 行全落（对照）、窗口到期后收口行 x80 只出现一次。
   （小体量不算并发极限，只验口径与判定没写反；极限档见 reports/journal_dedup_stress_2026.md。）
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "journal_dedup_stress", ROOT / "scripts" / "journal_dedup_stress.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


js = _mod()


def _arm(mode="single", *, procs=8, per=100, lines=1, bad=0, keys=1, state_sum=None, rcs=None):
    total = procs * per
    return {
        "mode": mode, "procs": procs, "per_proc": per, "total": total,
        "lines": lines, "bad": bad, "keys": keys,
        "state_sum": total if state_sum is None else state_sum,
        "counts": {}, "rcs": list(rcs or [0] * procs), "timeout_hits": 0,
        "stderr": [], "elapsed_s": 1.0, "records": [],
    }


# ---------- 纯函数：主臂判定 ----------

def test_expect_lines_matches_key_count():
    assert js.expect_lines("single") == 1
    assert js.expect_lines("two") == 2


def test_judge_ok_reports_both_numbers():
    out = js.judge(_arm())
    assert out["verdict"] == "ok" and out["rc"] == 0
    assert any("800 次写入 → 1 行" in n and "800 次" in n for n in out["notes"])


def test_judge_flags_count_lost():
    out = js.judge(_arm(state_sum=712))
    assert out["rc"] == 2
    assert any("count-lost" in n and "丢 88 次" in n for n in out["notes"])


def test_judge_flags_count_overwritten():
    out = js.judge(_arm(state_sum=801))
    assert out["rc"] == 2
    assert any("超记" in n for n in out["notes"])


def test_judge_flags_no_dedup_when_too_many_lines():
    out = js.judge(_arm(lines=8))
    assert out["rc"] == 2
    assert any("no-dedup" in n for n in out["notes"])


def test_judge_flags_first_line_missing():
    out = js.judge(_arm(lines=0))
    assert out["rc"] == 2
    assert any("行数不足" in n for n in out["notes"])


def test_judge_flags_split_keys_and_bad_lines_and_child_rc():
    out = js.judge(_arm(keys=3, bad=2, rcs=[0, 1]))
    assert out["rc"] == 2
    text = " ".join(out["notes"])
    assert "状态键数 3 ≠ 1" in text and "坏行 2 条" in text and "子进程 rc=" in text


def test_judge_two_mode_expects_two_lines():
    out = js.judge(_arm("two", lines=2, keys=2))
    assert out["rc"] == 0


# ---------- 纯函数：对照臂 / 收口臂 ----------

def test_judge_control_ok_when_every_line_lands():
    out = js.judge_control(_arm(lines=800))
    assert out["verdict"] == "ok" and out["rc"] == 0
    assert any("对照成立" in n for n in out["notes"])


def test_judge_control_refuses_when_still_one_line():
    out = js.judge_control(_arm(lines=1))
    assert out["rc"] == 3
    assert any("不成立" in n for n in out["notes"])


def test_judge_control_refuses_on_bad_or_child_failure():
    assert js.judge_control(_arm(lines=800, bad=1))["rc"] == 3
    assert js.judge_control(_arm(lines=800, rcs=[0, 2]))["rc"] == 3


def _rows(*details):
    return [{"detail": d} for d in details]


def test_check_expiry_ok_with_one_summary_and_one_new_first():
    out = js.check_expiry(
        {"lines": 1, "records_n": 1},
        {"lines": 3, "records": _rows("stop …", "同一问题窗内共 80 条（期间又 79 次｜x80）已合并｜首条 …",
                                      "stop … 901s")},
        80)
    assert out["rc"] == 0
    assert any("x80" in n for n in out["notes"])


def test_check_expiry_flags_wrong_count_in_summary():
    out = js.check_expiry(
        {"lines": 1, "records_n": 1},
        {"lines": 3, "records": _rows("a", "同一问题窗内共 40 条（期间又 39 次｜x40）已合并", "b")},
        80)
    assert out["rc"] == 2
    assert any("条数不符" in n for n in out["notes"])


def test_check_expiry_flags_missing_summary_line():
    out = js.check_expiry({"lines": 1, "records_n": 1},
                          {"lines": 3, "records": _rows("a", "b", "c")}, 80)
    assert out["rc"] == 2
    assert any("收口行应恰好 1 条" in n for n in out["notes"])


# ---------- 读数函数 ----------

def test_state_counts_missing_and_corrupt_file_are_empty(tmp_path):
    assert js.state_counts(tmp_path / "nope.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert js.state_counts(bad) == {}


def test_state_counts_aggregates_per_key(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"entries": {"k1": {"count": 3}, "k2": {"count": "5"}, "k3": {}}}),
                 encoding="utf-8")
    counts = js.state_counts(p)
    assert counts["k1"] == 3 and counts["k2"] == 5 and counts["k3"] == 0


def test_read_journal_counts_bad_lines(tmp_path):
    p = tmp_path / "j.jsonl"
    p.write_text('{"a":1}\n\nnot-json\n{"a":2}\n', encoding="utf-8")
    lines, bad, rows = js.read_journal(p)
    assert (lines, bad, len(rows)) == (3, 1, 2)


# ---------- 真实调用：小体量 ----------

def test_single_burst_dedups_to_one_line_with_full_count(tmp_path):
    arm = js.run_burst("single", 4, 20, tmp_path)
    assert arm["total"] == 80
    assert (arm["lines"], arm["bad"], arm["keys"]) == (1, 0, 1)
    assert arm["state_sum"] == 80
    assert arm["rcs"] == [0, 0, 0, 0]
    assert js.judge(arm)["rc"] == 0


def test_two_burst_keeps_two_classes_apart(tmp_path):
    arm = js.run_burst("two", 4, 20, tmp_path)
    assert arm["lines"] == 2 and arm["keys"] == 2 and arm["bad"] == 0
    assert sorted(arm["counts"].values()) == [40, 40]
    assert js.judge(arm)["rc"] == 0


def test_control_arm_with_dedup_off_lands_every_line(tmp_path):
    arm = js.run_burst("single", 4, 20, tmp_path, dedup="off")
    assert arm["lines"] == 80 and arm["bad"] == 0
    assert js.judge_control(arm)["rc"] == 0


def test_expiry_emits_one_summary_with_burst_total(tmp_path):
    arm = js.run_burst("single", 4, 20, tmp_path)
    js.expire_state(Path(arm["state_path"]), 3600.0)
    js._journal().write({"action": "warn", "detail": "stop 文件陈旧 901s（超 900s），已清除",
                         "actor": "dispatcher:999999"}, Path(arm["journal_path"]))
    lines, bad, rows = js.read_journal(Path(arm["journal_path"]))
    out = js.check_expiry({"lines": arm["lines"], "records_n": len(arm["records"])},
                          {"lines": lines, "records": rows}, arm["total"])
    assert out["rc"] == 0 and bad == 0
    assert "x80" in out["summary_detail"]


def test_burst_writes_only_to_workdir_journal(tmp_path):
    arm = js.run_burst("single", 2, 10, tmp_path)
    assert Path(arm["journal_path"]).parent == tmp_path
    assert (tmp_path / "journal_dedup_single_on.jsonl").exists()
    assert Path(arm["state_path"]).name == "journal_dedup_single_on.dedup.json"


def test_lock_timeout_degrades_to_raw_line_without_dedup(tmp_path):
    """已知边界：冷却锁被占满 3s 时，这条记录照写但不进冷却（降噪失效、记录不丢）。

    这条用例钉的是「退化方向」：宁可多落一行，也不能丢记录或丢主流程。
    """
    jp = tmp_path / "j.jsonl"
    mod = js._journal()
    lock = mod.acquire_lock(mod.dedup_lock_path_for(jp), wait=0)
    assert lock is not None
    env = dict(os.environ)
    env["ASTOCK_JOURNAL_DEDUP"] = "on"
    env["ASTOCK_JOURNAL_DEDUP_WINDOW"] = "3600"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", js._CHILD, str(ROOT / "ops" / "journal.py"),
             str(jp), "single", "1"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    finally:
        mod._unlock(lock)
        lock.close()
    assert proc.returncode == 0
    lines, bad, _rows = js.read_journal(jp)
    assert (lines, bad) == (1, 0)
    assert js.state_counts(mod.dedup_path_for(jp)) == {}
    assert "等锁超时" in proc.stderr
