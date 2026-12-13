"""tests/test_claim_refusal_ledger.py — claim_refused 白干账（scripts/claim_refusal_ledger.py）。

钉住 q-835 的验收口径：按 (路, 任务) 分桶的被拒次数 / 连续被拒最长序列 /
首次末次时间 / 相邻重试间隔求和得到的墙钟上界；10 分钟饱和窗的 rc=7 与 rc=5 分类；
journal 为空时返回「读不出」而不是一份全 0 报告；坏行跳过并计数；只读不写 journal。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from scripts import claim_refusal_ledger as led


def _evt(ts: str, caller: str, target: str, rc: int, reason: str = "并发已满 4/4") -> dict:
    detail = f"EVT=claim_fail by={caller} id={target} rc={rc} at={ts} reason={reason}"
    return {"ts": ts, "actor": f"tick:{caller}" if caller.startswith("q-") else caller,
            "target": target, "action": "claim_refused", "detail": detail}


def _claim(ts: str, actor: str, target: str) -> dict:
    return {"ts": ts, "actor": actor, "target": target, "action": "claim",
            "detail": f"EVT=claim by={actor} id={target} rc=0 at={ts}"}


def _write(tmp_path: Path, rows: list[dict], extra: list[str] | None = None) -> Path:
    path = tmp_path / "journal.jsonl"
    lines = [json.dumps(r, ensure_ascii=False) for r in rows] + list(extra or [])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _evt_objects(rows: list[dict]) -> list[dict]:
    """把测试行送进真实解析链，保证分桶面对的是生产同款事件。"""
    events, _meta = led.build_events(rows, [])
    return events


# ---------------------------------------------------------------- 分桶与重试链


def test_buckets_counts_first_last_and_actor_normalization():
    rows = [
        _evt("2026-12-07T10:00:00", "q-1", "q-9", 7),
        _evt("2026-12-07T10:05:00", "q-1", "q-9", 7),
        _evt("2026-12-07T10:20:00", "q-2", "q-8", 5, "already_in_progress claimed_by=tick:q-2"),
    ]
    buckets = led.build_buckets(_evt_objects(rows), [], gap_minutes=10)
    b = {(x["actor"], x["target"]): x for x in buckets}
    assert b[("q-1", "q-9")]["count"] == 2
    assert b[("q-1", "q-9")]["first"] == "2026-12-07T10:00:00"
    assert b[("q-1", "q-9")]["last"] == "2026-12-07T10:05:00"
    assert b[("q-1", "q-9")]["rc7"] == 2 and b[("q-1", "q-9")]["rc5"] == 0
    assert b[("q-2", "q-8")]["rc5"] == 1


def test_gap_splits_chains_and_longest_run():
    rows = [
        _evt("2026-12-07T10:00:00", "q-1", "q-9", 7),
        _evt("2026-12-07T10:01:00", "q-1", "q-9", 7),
        _evt("2026-12-07T10:02:00", "q-1", "q-9", 7),
        # 间隔 12 分钟 > 10 分钟阈值 → 断链
        _evt("2026-12-07T10:14:00", "q-1", "q-9", 7),
        _evt("2026-12-07T10:15:00", "q-1", "q-9", 7),
    ]
    b = led.build_buckets(_evt_objects(rows), [], gap_minutes=10)[0]
    assert b["chains"] == 2
    assert b["longest_chain"] == 3
    # 墙钟上界 = 链内首末差之和 = 2 分钟 + 1 分钟，不含断链之间那 12 分钟
    assert b["wall_seconds"] == 180.0
    assert [r["count"] for r in b["runs"]] == [3, 2]


def test_gap_threshold_is_configurable():
    rows = [
        _evt("2026-12-07T10:00:00", "q-1", "q-9", 7),
        _evt("2026-12-07T10:14:00", "q-1", "q-9", 7),
    ]
    assert led.build_buckets(_evt_objects(rows), [], gap_minutes=10)[0]["chains"] == 2
    assert led.build_buckets(_evt_objects(rows), [], gap_minutes=20)[0]["chains"] == 1


def test_success_claim_between_refusals_breaks_chain():
    rows = [
        _evt("2026-12-07T10:00:00", "q-1", "q-9", 7),
        _claim("2026-12-07T10:01:00", "q-1", "q-9"),
        _evt("2026-12-07T10:02:00", "q-1", "q-9", 7),
    ]
    events = _evt_objects(rows)
    successes = led.collect_successes(rows)
    b = led.build_buckets(events, successes, gap_minutes=10)[0]
    assert b["chains"] == 2, "认领成功之后的拒绝是新的一轮，不能并进同一条链"
    assert b["longest_chain"] == 1


def test_smoke_noise_excluded_but_counted(tmp_path):
    noise = _evt("2026-12-07T10:00:00", "smoke", "q-9", 7)
    noise["detail"] = "EVT=claim_fail by=smoke id=q-9 rc=7 at=2026-12-07T10:00:00 reason=smoke｜caller=smoke"
    rows = [_evt("2026-12-07T10:01:00", "q-1", "q-9", 7), noise]
    path = _write(tmp_path, rows)
    events, meta = led.read_refusals(path)
    assert len(events) == 1 and meta["noise_excluded"] == 1
    events, meta = led.read_refusals(path, include_noise=True)
    assert len(events) == 2 and meta["noise_excluded"] == 0


# ---------------------------------------------------------------- 时间切片


def test_hourly_splits_chain_across_hour_boundary():
    rows = [
        _evt("2026-12-08T05:59:00", "q-1", "q-9", 7),
        _evt("2026-12-08T06:02:00", "q-1", "q-9", 7),
    ]
    report = led.summarize(_evt_objects(rows), {"_successes": []}, gap_minutes=10)
    hourly = {h["hour"]: h for h in report["hourly"]}
    # 3 分钟链：05:59–06:00 归 05 时 1 分钟，06:00–06:02 归 06 时 2 分钟
    assert hourly["2026-12-08T05"]["wall_seconds"] == 60.0
    assert hourly["2026-12-08T06"]["wall_seconds"] == 120.0
    assert hourly["2026-12-08T05"]["count"] == 1
    assert hourly["2026-12-08T06"]["count"] == 1


def test_saturation_windows_classify_rc7_and_rc5():
    rows = [
        _evt("2026-12-08T06:00:00", "q-1", "q-9", 7),
        _evt("2026-12-08T06:01:00", "q-2", "q-9", 7),
        _evt("2026-12-08T06:02:00", "q-3", "q-9", 5),
        _evt("2026-12-08T06:03:00", "q-4", "q-9", 6),
        _evt("2026-12-08T06:04:00", "q-5", "q-9", 7),
        _evt("2026-12-08T06:05:00", "q-6", "q-9", 7),
        _evt("2026-12-08T06:06:00", "q-7", "q-9", 7),
        _evt("2026-12-08T06:07:00", "q-8", "q-9", 5),
        # 下一个 10 分钟窗只有 1 条，低于阈值
        _evt("2026-12-08T06:11:00", "q-1", "q-9", 7),
    ]
    w = led.saturation_windows(_evt_objects(rows), window_minutes=10, min_events=8)
    assert [x["start"][11:16] for x in w["flagged"]] == ["06:00"]
    flagged = w["flagged"][0]
    assert flagged["count"] == 8 and flagged["rc7"] == 5 and flagged["rc5"] == 2
    assert flagged["other"] == 1
    assert w["peak"]["count"] == 8


# ---------------------------------------------------------------- 读不出不当 0


def test_empty_journal_is_no_data_not_zero(tmp_path, capsys):
    path = tmp_path / "journal.jsonl"
    path.write_text("", encoding="utf-8")
    assert led.main(["--journal", str(path)]) == 4
    out = capsys.readouterr().out
    assert "READ_FAILED" in out
    assert "0 条被拒" not in out and "被拒事件 | **0" not in out


def test_missing_journal_is_no_data(tmp_path, capsys):
    assert led.main(["--journal", str(tmp_path / "nope.jsonl")]) == 4
    assert "READ_FAILED" in capsys.readouterr().out


def test_day_scope_with_no_events_is_no_data(tmp_path, capsys):
    path = _write(tmp_path, [_evt("2026-12-07T10:00:00", "q-1", "q-9", 7)])
    assert led.main(["--journal", str(path), "--day", "2026-12-08"]) == 4
    assert "没有 claim_refused" in capsys.readouterr().out


def test_bad_lines_skipped_and_counted(tmp_path):
    rows = [_evt("2026-12-07T10:00:00", "q-1", "q-9", 7)]
    path = _write(tmp_path, rows, extra=["{broken json", "not a journal line"])
    events, meta = led.read_refusals(path)
    assert len(events) == 1
    assert meta["journal_lines"]["bad_json"] == 1
    assert meta["journal_lines"]["other_text"] >= 1


# ---------------------------------------------------------------- 输出与只读


def test_json_report_schema_and_out_file(tmp_path, capsys):
    rows = [
        _evt("2026-12-08T06:00:00", "q-1", "q-9", 7),
        _evt("2026-12-08T06:01:00", "q-1", "q-9", 7),
    ]
    path = _write(tmp_path, rows)
    out = tmp_path / "ledger.json"
    assert led.main(["--journal", str(path), "--format", "json", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == 1
    assert data["totals"]["refusals"] == 2
    assert data["totals"]["rc7_slot_full"] == 2
    assert data["totals"]["longest_chain"] == 2
    assert data["buckets"][0]["actor"] == "q-1"
    assert data["windows"]["window_minutes"] == 10
    assert "WROTE" in capsys.readouterr().out


def test_main_does_not_touch_journal(tmp_path):
    rows = [_evt("2026-12-08T06:00:00", "q-1", "q-9", 7)]
    path = _write(tmp_path, rows)
    before = path.read_bytes()
    mtime = path.stat().st_mtime_ns
    assert led.main(["--journal", str(path), "--out", str(tmp_path / "r.md")]) == 0
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == mtime
    # 只写出 --out 一个文件，不留其它临时产物
    assert sorted(p.name for p in tmp_path.iterdir()) == ["journal.jsonl", "r.md"]


def test_update_md_splices_once_and_keeps_existing_sections(tmp_path):
    path = _write(tmp_path, [
        _evt("2026-12-08T06:00:00", "q-1", "q-9", 7),
        _evt("2026-12-08T06:01:00", "q-1", "q-9", 7),
    ])
    report = tmp_path / "report.md"
    report.write_text("# 旧报告\n\n## 一、总览\n\n保留我。\n", encoding="utf-8")
    for _ in range(2):
        assert led.main(["--journal", str(path), "--update-md", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    assert "保留我。" in text
    assert text.count(led.SECTION_BEGIN) == 1
    assert text.count(led.SECTION_END) == 1
    assert "## 七、白干账" in text


def test_split_by_hour_zero_length_and_exact_boundary():
    t = datetime(2026, 12, 8, 6, 0, 0)
    assert led.split_by_hour(t, t) == []
    slices = led.split_by_hour(t, datetime(2026, 12, 8, 6, 30, 0))
    assert slices == [("2026-12-08T06", 1800.0)]
