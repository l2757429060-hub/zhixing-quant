"""tests/test_distill_progress.py — 蒸馏进度台账的口径（q-359）

钉死三件事：
1. done 只认样本文件行数，样本缺失记 0 并说明，不拿窗口日志的 `done_after` 顶替；
2. 近 7 日速率按固定窗口摊（停跑就掉速），无窗口时给「无法预计」而不是编日期；
3. 目标已达成时剩余为 0、不出现负数，也不做除法倒推。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 7, 12, 0, 0)


def _load():
    spec = importlib.util.spec_from_file_location("distill_progress_under_test",
                                                  ROOT / "research" / "distill_progress.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load()


def _write_runs(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")


def _run(ts: datetime, added: int, done_after: int = 0, **kw) -> dict:
    return {"ts": ts.strftime("%Y-%m-%dT%H:%M:%S"), "added": added,
            "budget_s": kw.get("budget_s", 3600), "exit": kw.get("exit", 1),
            "done_after": done_after}


# ------------------------------------------------------------- 有历史 run

def test_with_history_runs_reports_rate_and_eta(tmp_path):
    runs_path = tmp_path / "runs.jsonl"
    _write_runs(runs_path, [
        _run(NOW - timedelta(days=6), 140, done_after=1800),
        _run(NOW - timedelta(days=1), 60, done_after=1900),
        _run(NOW - timedelta(days=30), 500, done_after=900),   # 窗口外，不许计入近 7 日
    ])
    runs, bad = dp.load_runs(runs_path)
    assert bad == 0 and len(runs) == 3
    stats = dp.compute(runs, done=1880, target=2000, now=NOW)
    assert stats["added_recent"] == 200, "只数近 7 日窗口内的 added"
    assert stats["rate"] == 200 / 7
    assert stats["remaining"] == 120
    # 120 / (200/7) = 4.2 → 向上取整 5 天
    assert stats["eta_days"] == 5
    assert stats["eta"] == (NOW + timedelta(days=5)).date()


def test_recent_window_is_fixed_so_idle_days_drag_rate_down(tmp_path):
    """只在 8 天前跑过一大批：近 7 日增量为 0，日均 0，不得给预计日期。"""
    runs_path = tmp_path / "runs.jsonl"
    _write_runs(runs_path, [_run(NOW - timedelta(days=8), 800, done_after=1600)])
    runs, _ = dp.load_runs(runs_path)
    stats = dp.compute(runs, done=1100, target=2000, now=NOW)
    assert stats["added_recent"] == 0 and stats["rate"] == 0
    assert stats["eta"] is None and stats["eta_days"] is None


# ------------------------------------------------------------- 无 run

def test_no_runs_no_eta_and_no_crash(tmp_path):
    runs_path = tmp_path / "missing.jsonl"
    runs, bad = dp.load_runs(runs_path)
    assert runs == [] and bad == 0
    stats = dp.compute(runs, done=400, target=2000, now=NOW)
    assert stats["remaining"] == 1600
    assert stats["eta"] is None
    text = dp.render(stats, runs, bad, "", runs_path, tmp_path / "samples.jsonl", NOW)
    assert "无法预计" in text
    assert "无窗口记录" in text


# ------------------------------------------------------------- 目标已达成

def test_target_reached_clamps_remaining_to_zero(tmp_path):
    runs_path = tmp_path / "runs.jsonl"
    _write_runs(runs_path, [_run(NOW - timedelta(days=2), 30, done_after=2100)])
    runs, _ = dp.load_runs(runs_path)
    stats = dp.compute(runs, done=2100, target=2000, now=NOW)
    assert stats["remaining"] == 0
    assert stats["eta"] == NOW.date() and stats["eta_days"] == 0
    assert stats["pct"] == 105.0
    text = dp.render(stats, runs, 0, "", runs_path, tmp_path / "s.jsonl", NOW)
    assert "0 天" in text


# ------------------------------------------------------------- 样本口径

def test_samples_count_is_line_based_and_missing_reports_zero(tmp_path):
    samples = tmp_path / "samples.jsonl"
    samples.write_text('{"a":1}\n\n{"b":2}\n', encoding="utf-8")
    n, note = dp.count_samples(samples)
    assert n == 2 and note == "", "空行不算样本"
    n2, note2 = dp.count_samples(tmp_path / "nope.jsonl")
    assert n2 == 0 and "不存在" in note2


def test_bad_lines_are_counted_not_fatal(tmp_path):
    runs_path = tmp_path / "runs.jsonl"
    runs_path.write_text(
        json.dumps(_run(NOW - timedelta(days=1), 25, done_after=1200)) + "\n"
        + "{not json\n"
        + json.dumps({"ts": "2026-12-07T08:07:27"}) + "\n",   # 缺 added
        encoding="utf-8")
    runs, bad = dp.load_runs(runs_path)
    assert len(runs) == 1 and bad == 2, "坏行与缺字段行只计数，不许静默当成 0 增量"


def test_main_writes_only_the_report(tmp_path, capsys):
    runs_path = tmp_path / "runs.jsonl"
    samples = tmp_path / "samples.jsonl"
    _write_runs(runs_path, [_run(NOW - timedelta(days=1), 42, done_after=1193)])
    samples.write_text("\n".join(['{"x":1}'] * 1193) + "\n", encoding="utf-8")
    out = tmp_path / "report.md"
    assert dp.main(["--runs", str(runs_path), "--samples", str(samples),
                    "--now", "2026-12-07T12:00:00", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "1193/2000" in text
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report.md", "runs.jsonl", "samples.jsonl"]
    assert "1193/2000" in capsys.readouterr().out
