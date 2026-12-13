"""scripts/collab_refire_rate.py 单测（q-586）。

复燃率是「修一次就修到有单测」的反面指标，口径松一格就会把两类误报放进来，所以这里重点盖：
1) 身份判定：fileset / refill_key / title 三档证据各自该认、该拒的边界（key 复用不能算复燃）；
2) 枢纽文件：两条不相干的活都碰过 ops/queue.py，不能凭这个并成一簇；
3) 方向与间隔：只数「关闭之后又新建」，间隔按小时算，同一复活任务多父只取最近一次；
4) 口径敏感性：0.32 的标题相似度在 floor=0.30 算、0.55 不算（生产里 q-502→q-553 就是这条线）；
5) 输入坏了 rc=2，不冒充健康。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import collab_refire_rate as rr


def _task(tid, title, status="done", created="2026-12-07T00:00:00",
          closed=None, files=None, key=None, claimed=None):
    row = {"id": tid, "title": title, "status": status, "created_at": created,
           "files": files or [], "claimed_at": claimed, "closed_at": closed}
    if key:
        row["refill_key"] = key
    return row


def _run(tmp_path: Path, items, journal=None, *args) -> tuple[int, dict]:
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    journal_path = tmp_path / "journal.jsonl"
    journal_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (journal or [])), encoding="utf-8")
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = rr.main(["--queue", str(queue), "--journal", str(journal_path), "--json", *args])
    return rc, json.loads(buf.getvalue())


def test_clean_no_refire(tmp_path):
    items = [
        _task("q-1", "修 A 的 bug", "failed", "2026-12-07T01:00:00", "2026-12-07T02:00:00"),
        _task("q-2", "另一个完全不同的活：B 因子归因", "done", "2026-12-07T03:00:00",
              "2026-12-07T04:00:00", files=["reports/b.md"]),
    ]
    rc, out = _run(tmp_path, items)
    assert rc == 0
    assert out["result"]["refires"] == 0
    assert out["result"]["abandoned"] == 1


def test_fileset_refire_counts_and_interval(tmp_path):
    """同一声明文件集合：failed 39 秒后重开 = 复燃，间隔按小时（0.01h）。"""
    items = [
        _task("q-1", "夜间窗口验证语料隔离", "failed", "2026-12-06T23:22:31",
              "2026-12-07T00:04:44", files=["data/reports/qwen_tuning/self_train/"]),
        _task("q-2", "重测 baseline + 3 轮窗口测", "pending", "2026-12-07T00:05:23",
              files=["data/reports/qwen_tuning/self_train/"]),
    ]
    rc, out = _run(tmp_path, items)
    assert rc == 1
    ev = out["result"]["events"][0]
    assert ev["reborn"] == "q-2" and ev["from"] == "q-1"
    assert ev["evidence"] == "fileset"
    assert ev["interval_hours"] == pytest.approx(0.01, abs=0.01)


def test_refill_key_needs_same_normalized_title(tmp_path):
    """refill_key 相同且归一化标题相同 → 复燃；只 key 相同（backlog id 复用）→ 不算。"""
    items = [
        _task("q-1", "临时脚本核查（3 个）", "dropped", "2026-12-07T10:00:00",
              "2026-12-07T10:10:00", key="tmp-scripts"),
        _task("q-2", "临时脚本核查（5 个）", "done", "2026-12-07T11:00:00",
              "2026-12-07T11:10:00", key="tmp-scripts"),
        _task("q-3", "行业中性化检验", "done", "2026-12-07T12:00:00",
              "2026-12-07T12:10:00", key="backlog:b-118"),
        _task("q-4", "滚动重训漂移观测", "done", "2026-12-07T13:00:00",
              "2026-12-07T13:10:00", key="backlog:b-118"),
    ]
    rc, out = _run(tmp_path, items)
    assert rc == 1
    assert [e["reborn"] for e in out["result"]["events"]] == ["q-2"]
    assert out["result"]["events"][0]["evidence"] == "refill_key"


def test_floor_sensitivity_032(tmp_path):
    """同一件事换个标题（Jaccard 0.32）：floor=0.30 报、floor=0.55 不报。"""
    items = [
        _task("q-1", "训练回路 49 轮 0 晋升的判据审计：best 恒 -1.0 是缺数据还是评分器真失败（只读复算 3 轮）",
              "dropped", "2026-12-07T13:05:30", "2026-12-07T13:14:20",
              files=["scripts/train_loop_audit.py"]),
        _task("q-2", "训练回路空转归因：49 轮 0 晋升 / best 恒 -1.0，只读复算判据是否把好模型也判死",
              "done", "2026-12-07T14:26:34", "2026-12-07T14:39:54",
              files=["scripts/train_loop_autopsy.py"]),
    ]
    rc, out = _run(tmp_path, items, None, "--floor", "0.30")
    assert rc == 1 and out["result"]["refires"] == 1
    assert out["result"]["events"][0]["evidence"].startswith("title:0.3")
    rc2, out2 = _run(tmp_path, items, None, "--floor", "0.55")
    assert rc2 == 0 and out2["result"]["refires"] == 0


def test_hub_file_does_not_merge(tmp_path):
    """4 条活都声明了 ops/queue.py，另有一条只碰它：不能凭枢纽文件判成同一件事。"""
    subjects = ["因子 IC 衰减归因", "行业中性化检验", "成本网格重跑", "持仓期相位扫描"]
    items = [_task(f"q-{i}", subjects[i - 1], "failed" if i == 1 else "done",
                   f"2026-12-07T0{i}:00:00", f"2026-12-07T0{i}:10:00",
                   files=["ops/queue.py", f"tests/test_q{i}.py"]) for i in range(1, 5)]
    # q-1 的文件集剔除枢纽文件后剩 tests/test_q1.py，与 q-5 不同 → 不是复燃
    items.append(_task("q-5", "另一件事", "pending", "2026-12-07T05:00:00",
                       files=["ops/queue.py"]))
    rc, out = _run(tmp_path, items)
    assert out["result"]["refires"] == 0
    assert out["result"]["edges"].get("fileset", 0) == 0


def test_direction_only_after_close(tmp_path):
    """新任务先建、旧任务后失败（时间倒序）不算复燃。"""
    items = [
        _task("q-1", "同一件事", "failed", "2026-12-07T10:00:00", "2026-12-07T11:00:00",
              files=["a.py"]),
        _task("q-2", "同一件事", "done", "2026-12-07T09:00:00", "2026-12-07T09:30:00",
              files=["a.py"]),
    ]
    rc, out = _run(tmp_path, items)
    assert out["result"]["refires"] == 0


def test_duplicate_add_in_journal(tmp_path):
    journal = [
        {"ts": "2026-12-07T08:14:06", "actor": "manual", "action": "add", "target": "q-7"},
        {"ts": "2026-12-07T08:14:30", "actor": "manual", "action": "add", "target": "q-7"},
    ]
    rc, out = _run(tmp_path, [_task("q-7", "补单测", "done")], journal)
    assert out["journal"]["dup_add"][0]["task"] == "q-7"
    assert out["journal"]["dup_add"][0]["adds"] == 2


def test_unreadable_queue_rc2(tmp_path):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = rr.main(["--queue", str(tmp_path / "missing.json"),
                      "--journal", str(tmp_path / "missing.jsonl")])
    assert rc == 2
    assert "UNREADABLE_QUEUE" in buf.getvalue()


def test_since_scopes_denominator(tmp_path):
    """窗口外的废弃关闭不进分母：否则今日复燃率会被昨天的老账稀释。"""
    items = [
        _task("q-1", "昨天的失败", "failed", "2026-12-06T10:00:00", "2026-12-06T11:00:00"),
        _task("q-2", "今天的失败：因子归因", "failed", "2026-12-07T10:00:00", "2026-12-07T11:00:00",
              files=["r/a.py"]),
        _task("q-3", "因子归因重做", "done", "2026-12-07T12:00:00", "2026-12-07T12:30:00",
              files=["r/a.py"]),
    ]
    rc, out = _run(tmp_path, items, None, "--since", "2026-12-07")
    assert out["result"]["abandoned"] == 1 and out["result"]["abandoned_all"] == 2
    assert out["result"]["refires"] == 1 and out["result"]["rate"] == 1.0


def test_json_shape(tmp_path):
    items = [_task("q-1", "活", "failed", "2026-12-07T01:00:00", "2026-12-07T02:00:00",
                   files=["x.py"]),
             _task("q-2", "活", "done", "2026-12-07T03:00:00", "2026-12-07T04:00:00",
                   files=["x.py"])]
    rc, out = _run(tmp_path, items)
    assert set(out) >= {"window", "floor", "result", "journal", "bad_journal_lines"}
    assert {"items", "abandoned", "events", "pairs", "rate", "intervals"} <= set(out["result"])
