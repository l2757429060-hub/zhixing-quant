"""scripts/distill_arrival_check.py 的单测：到账齐/缺样本/manifest 坏/空目录/重复样本。

全部在 tmp_path 里造假产物目录，不碰真实 data/ 与蒸馏配置；唯一的「真数据」用例
只读现有台账做冒烟，缺文件就跳过。
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import distill_arrival_check as dac  # noqa: E402

WINDOW_DATE = date(2026, 12, 7)


def sample(task: str = "kb_qa", assistant: str = '{"answer": "a", "sources": []}',
           digest: str = "h1", user: str = "问题：缩量回踩是什么意思？") -> dict:
    return {
        "task": task,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "hash": digest,
        "generated_at": "2026-12-07T04:12:10+08:00",
    }


def write_jsonl(path: Path, rows: list[dict | str]) -> None:
    lines = [row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)
             for row in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def make_case(tmp_path: Path, *, samples: list[dict | str] | None = None,
              hashes: list[str] | None = None, manifest: dict | None = None,
              ledger: list[dict] | None = None, write_samples: bool = True) -> tuple[Path, Path]:
    d = tmp_path / "distill_batch"
    d.mkdir()
    if write_samples:
        write_jsonl(d / "samples.jsonl", samples if samples is not None else [])
    if hashes is not None:
        write_jsonl(d / "hashes.jsonl",
                    [{"hash": h, "at": "2026-12-07T04:12:10+08:00"} for h in hashes])
    if manifest is not None:
        (d / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False) if isinstance(manifest, dict)
            else str(manifest), encoding="utf-8")
    ledger_path = tmp_path / "distill_window_runs.jsonl"
    rows = ledger if ledger is not None else [
        {"ts": "2026-12-07T04:12:00", "budget_s": 600, "exit": 1,
         "done_before": 0, "done_after": 3, "added": 3},
    ]
    write_jsonl(ledger_path, rows)
    return d, ledger_path


def run(d: Path, ledger: Path, **kw) -> dac.Report:
    kw.setdefault("mode", "window")
    kw.setdefault("on_date", WINDOW_DATE)
    return dac.evaluate(d, ledger, **kw)


def test_arrival_complete_rc0(tmp_path):
    """到账齐：target=done=hashes=3，窗口 04:12 有产出 → rc=0。"""
    d, ledger = make_case(
        tmp_path,
        samples=[sample(digest=f"h{i}") for i in (1, 2, 3)],
        hashes=["h1", "h2", "h3"],
        manifest={"target": 3, "done": 3, "stop_reason": "target"},
    )
    report = run(d, ledger)
    assert report.rc == 0, report.warnings + report.failures
    assert report.verdict == "PASS"
    assert report.arrived == 3 and report.target == 3
    assert report.bad_total() == 0
    assert report.session_added == 3
    assert report.session is not None and report.session.start.hour == 4


def test_missing_samples_rc2(tmp_path):
    """缺 samples.jsonl → rc=2，且指名缺哪个文件。"""
    d, ledger = make_case(tmp_path, write_samples=False,
                          manifest={"target": 3, "done": 3})
    report = run(d, ledger)
    assert report.rc == 2
    assert any("samples.jsonl" in f for f in report.failures)


def test_bad_manifest_rc2(tmp_path):
    """manifest 不是合法 JSON → rc=2，指名 manifest.json。"""
    d, ledger = make_case(tmp_path, samples=[sample()], hashes=["h1"],
                          manifest='{"target": 3, "done":')
    report = run(d, ledger)
    assert report.rc == 2
    assert any("manifest.json" in f for f in report.failures)


def test_manifest_missing_target_rc2(tmp_path):
    """manifest 缺 target → rc=2（坏样本之外的另一种「manifest 坏」）。"""
    d, ledger = make_case(tmp_path, samples=[sample()], hashes=["h1"],
                          manifest={"done": 1})
    report = run(d, ledger)
    assert report.rc == 2
    assert any("target" in f for f in report.failures)


def test_empty_dir_rc2(tmp_path):
    """samples.jsonl 0 行 → rc=2，明说数据不足。"""
    d, ledger = make_case(tmp_path, samples=[], hashes=[], manifest={"target": 3, "done": 0})
    report = run(d, ledger)
    assert report.rc == 2
    assert any("0 行" in f for f in report.failures)


def test_duplicate_samples_rc1(tmp_path):
    """两条同 hash → 重复 1，合格 2 < target 3 → rc=1。"""
    d, ledger = make_case(
        tmp_path,
        samples=[sample(digest="h1"), sample(digest="h1"),
                 sample(digest="h2", user="另一个问题")],
        hashes=["h1", "h2"],
        manifest={"target": 3, "done": 2},
        ledger=[{"ts": "2026-12-07T04:12:00", "done_before": 0, "done_after": 2, "added": 2}],
    )
    report = run(d, ledger)
    assert report.rc == 1
    assert report.bad["duplicate"] == 1
    assert report.samples_good == 2
    assert any("duplicate" in e["kind"] for e in report.bad_evidence)


def test_empty_and_truncated_samples_rc1(tmp_path):
    """空 assistant 计「空」；半截 JSON 与整行写断都计「截断」。"""
    broken = sample(digest="h3", assistant='{"answer": "半截')
    blank = sample(digest="h4", assistant="   ")
    cut_line = '{"task": "kb_qa", "messages": ['
    d, ledger = make_case(
        tmp_path,
        samples=[sample(digest="h1"), blank, broken, cut_line],
        hashes=["h1"],
        manifest={"target": 4, "done": 1},
    )
    report = run(d, ledger)
    assert report.rc == 1
    assert report.bad["empty"] == 1
    assert report.bad["truncated"] == 2
    assert report.samples_good == 1


def test_no_window_session_rc2(tmp_path):
    """ledger 只有中午的会话、04:10-04:20 没有产出 → rc=2 并指名最后一条会话。"""
    d, ledger = make_case(
        tmp_path,
        samples=[sample(digest="h1")], hashes=["h1"],
        manifest={"target": 3, "done": 1},
        ledger=[{"ts": "2026-12-07T12:00:00", "done_before": 0, "done_after": 1, "added": 1}],
    )
    report = run(d, ledger)
    assert report.rc == 2
    assert any("无产出" in f and "12:00" in f for f in report.failures)


def test_hashes_missing_degrades_to_samples(tmp_path):
    """hashes.jsonl 缺 → 已入账退回样本合格行，带告警但仍能判到账齐。"""
    d, ledger = make_case(tmp_path, samples=[sample(digest="h1")], hashes=None,
                          manifest={"target": 1, "done": 1})
    report = run(d, ledger)
    assert report.rc == 0
    assert report.arrived == 1
    assert any("hashes.jsonl" in w for w in report.warnings)


def test_stale_manifest_during_window_only_warns(tmp_path, monkeypatch):
    """窗口在跑时 manifest 比 samples 旧：账目差只告警，不判 FAIL。"""
    d, ledger = make_case(
        tmp_path,
        samples=[sample(digest=f"h{i}") for i in (1, 2, 3)],
        hashes=["h1", "h2", "h3"],
        manifest={"target": 3, "done": 1},
    )
    # 让 manifest 比 samples 旧 10 秒
    import os
    samples_mtime = (d / "samples.jsonl").stat().st_mtime
    os.utime(d / "manifest.json", (samples_mtime - 10, samples_mtime - 10))
    report = run(d, ledger)
    assert report.rc == 0, report.failures
    assert any("落后于样本文件" in w for w in report.warnings)


def test_cli_json_and_rc(tmp_path, capsys):
    """CLI：--json 输出可解析、rc 与 report 一致、stderr 指名缺失项。"""
    d, _ = make_case(tmp_path, write_samples=False, manifest={"target": 3, "done": 3})
    ledger = tmp_path / "distill_window_runs.jsonl"
    rc = dac.main(["--dir", str(d), "--ledger", str(ledger), "--date", "2026-12-07", "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["rc"] == 2 and payload["verdict"] == "CANNOT_JUDGE"
    assert payload["failures"]


def test_real_ledger_smoke():
    """真台账冒烟：只读现有 data/，缺文件就跳过；rc 必须是 0/1/2 之一。"""
    if not dac.DEFAULT_LEDGER.is_file() or not dac.DEFAULT_DIR.is_dir():
        pytest.skip("真实蒸馏产物不在本机")
    report = dac.evaluate(dac.DEFAULT_DIR, dac.DEFAULT_LEDGER, mode="last",
                          on_date=WINDOW_DATE)
    assert report.rc in (0, 1, 2)
    assert report.arrived is not None
