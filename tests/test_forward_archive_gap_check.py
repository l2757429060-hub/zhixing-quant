"""tests/test_forward_archive_gap_check.py — 22:30 归档守门（q-566）的单测。

守的判据：
  1 真机 12-04：有生产归档（20:40，早于 22:30）→ rc=0；21:58 的夹具不盖过生产归档；
  2 12-07：一个归档都没有 → rc=2 且打印 daily_pipeline 补救命令；
  3 有目录没 selection.json / selection.json 读不出 → rc=2；
  4 只有夹具 → rc=2（forward 会判 no_production_archive），不能当「已归档」；
  5 生产归档生成晚于 22:30 → rc=2，补救是「归档已存在，补跑落盘链」；
  6 生成时刻的兜底顺序：evaluation_metadata → payload.timestamp → 目录名；都无 → unknown；
  7 夹具判据与 pipeline.forward_ledger._archive_skip_reason 等价（防口径漂移）；
  8 旧结构 data/reports/<date>_* 也能找到。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, datetime, time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gap = _load("forward_archive_gap_check_under_test", "scripts/forward_archive_gap_check.py")

DAY = date(2026, 12, 7)
CUTOFF = datetime(2026, 12, 7, 22, 30)


def make_archive(root: Path, name: str, payload=None, *, raw: str | None = None, selection: bool = True):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    if selection:
        text = raw if raw is not None else json.dumps(payload if payload is not None else {}, ensure_ascii=False)
        (d / "selection.json").write_text(text, encoding="utf-8")
    return d


def prod(gen="2026-12-07T20:40:00+08:00"):
    return {"evaluation_metadata": {"generated_at": gen}, "stats": {}, "consensus": [{"code": "000001"}]}


def fixture(gen="2026-12-07T21:58:00+08:00"):
    return {"evaluation_metadata": {"generated_at": gen}, "stats": {"guards_skipped": True}, "consensus": [{"code": "1"}]}


# ---------- 真机 ----------

def test_real_2026_12_04_has_production_archive_before_cutoff():
    dirs = gap.archive_dirs(ROOT / "data", date(2026, 12, 4))
    r = gap.check(date(2026, 12, 4), dirs)
    assert r["exit_code"] == 0
    assert r["chosen"] == "2026-12-04_204049_064526"   # 最新生产归档，不是 21:58 的夹具
    assert r["chosen_generated_at"].startswith("2026-12-04T20:40")
    assert any("夹具" in m for m in r["issues"])          # 21:58 夹具确实存在，只是被跳过
    assert "可以在 22:30 直接落盘" in gap.render(r)


def test_real_today_missing_archive_rc2_with_remediation():
    dirs = gap.archive_dirs(ROOT / "data", DAY)
    r = gap.check(DAY, dirs)
    assert r["verdict"] == "missing_archive"
    assert r["exit_code"] == 2
    assert any("daily_pipeline.bat" in cmd for cmd in r["remediation"])
    assert "补救" in gap.render(r)


# ---------- 缺失/坏样本 ----------

def test_dir_without_selection_json_is_rc2(tmp_path):
    make_archive(tmp_path, "2026-12-07_210001_000001", selection=False)
    r = gap.check(DAY, gap.archive_dirs(tmp_path, DAY, tmp_path))
    assert r["verdict"] == "missing_selection_json"
    assert r["exit_code"] == 2


def test_unreadable_selection_json_is_rc2(tmp_path):
    make_archive(tmp_path, "2026-12-07_210001_000001", raw="{not json")
    r = gap.check(DAY, gap.archive_dirs(tmp_path, DAY, tmp_path))
    assert r["verdict"] == "unreadable_selection"
    assert r["exit_code"] == 2
    assert any("读不出" in m for m in r["issues"])


def test_fixture_only_is_not_counted_as_archived(tmp_path):
    make_archive(tmp_path, "2026-12-07_215800_000001", fixture())
    r = gap.check(DAY, gap.archive_dirs(tmp_path, DAY, tmp_path))
    assert r["verdict"] == "no_production_archive"
    assert r["exit_code"] == 2
    assert any("guards_skipped" in m for m in r["issues"])


def test_late_production_archive_is_rc2_and_replays_ledger(tmp_path):
    make_archive(tmp_path, "2026-12-07_231000_000001", prod("2026-12-07T23:10:00+08:00"))
    r = gap.check(DAY, gap.archive_dirs(tmp_path, DAY, tmp_path))
    assert r["verdict"] == "late_archive"
    assert r["exit_code"] == 2
    assert any("forward_ledger_daily_run.bat" in cmd for cmd in r["remediation"])


# ---------- 生成时刻兜底 ----------

def test_timestamp_field_fallback(tmp_path):
    p = {"timestamp": "2026-12-07_203000_123456", "stats": {}, "evaluation_metadata": {}}
    make_archive(tmp_path, "2026-12-07_210000_000001", p)
    r = gap.check(DAY, gap.archive_dirs(tmp_path, DAY, tmp_path))
    chosen = [d for d in r["dirs"] if d["dir"] == "2026-12-07_210000_000001"][0]
    assert chosen["generated_source"] == "payload.timestamp"
    assert chosen["before_cutoff"] is True
    assert r["exit_code"] == 0


def test_dir_name_fallback(tmp_path):
    make_archive(tmp_path, "2026-12-07_200500_000001", {"stats": {}, "evaluation_metadata": {}})
    r = gap.check(DAY, gap.archive_dirs(tmp_path, DAY, tmp_path))
    chosen = [d for d in r["dirs"] if d["dir"] == "2026-12-07_200500_000001"][0]
    assert chosen["generated_source"] == "目录名"
    assert r["exit_code"] == 0


def test_mtime_is_last_resort_and_can_flag_late(tmp_path):
    """无任何内嵌时刻 → 退回 selection.json mtime；mtime 晚于 22:30 仍是晚归档。"""
    import os
    d = make_archive(tmp_path, "nodate", {"stats": {}, "evaluation_metadata": {}})
    os.utime(d / "selection.json", (datetime(2026, 12, 7, 20, 0).timestamp(),
                                    datetime(2026, 12, 7, 20, 0).timestamp()))
    r = gap.check(DAY, [d])
    assert r["dirs"][0]["generated_source"] == "selection.json mtime"
    assert r["exit_code"] == 0

    os.utime(d / "selection.json", (datetime(2026, 12, 7, 23, 0).timestamp(),
                                    datetime(2026, 12, 7, 23, 0).timestamp()))
    r = gap.check(DAY, [d])
    assert r["verdict"] == "late_archive"
    assert r["exit_code"] == 2


# ---------- 口径等价 / 旧结构 ----------

def test_skip_reason_matches_pipeline_source_of_truth(tmp_path):
    """夹具判据必须与 pipeline.forward_ledger._archive_skip_reason 等价，否则守门和落盘会吵架。"""
    fl = pytest.importorskip("pipeline.forward_ledger")
    dirs_root = tmp_path / "selections"
    cases = {
        "fixture": ({"stats": {"guards_skipped": True}}, "guards_skipped"),
        "synthetic": ({"stats": {}, "synthetic_data": True}, "synthetic"),
        "meta_synthetic": ({"stats": {}, "evaluation_metadata": {"synthetic": True}}, "synthetic"),
        "prod": ({"stats": {}, "evaluation_metadata": {}}, ""),
    }
    for name, (payload, expected) in cases.items():
        make_archive(dirs_root, name, payload)
        assert gap.archive_skip_reason(payload) == expected, name
        assert gap.archive_skip_reason(payload) == fl._archive_skip_reason(dirs_root / name), name


def test_old_report_structure_is_found(tmp_path):
    d = make_archive(tmp_path / "reports", "2026-12-07_201500_000001", prod("2026-12-07T20:15:00+08:00"))
    found = gap.archive_dirs(tmp_path, DAY)   # 不传 selections_dir → 走 data/reports 旧结构兜底
    assert found == [d]


# ---------- CLI ----------

def test_cli_json_and_bad_date(tmp_path, capsys):
    make_archive(tmp_path, "2026-12-07_201500_000001", prod())
    rc = gap.main(["--date", "2026-12-07", "--selections-dir", str(tmp_path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0 and payload["chosen"] == "2026-12-07_201500_000001"
    assert gap.main(["--date", "not-a-date"]) == 2
