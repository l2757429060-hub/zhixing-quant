"""已知失败基线看板的守门（q-343）。

全部走 tmp 文件：不碰真实 `.pytest_cache`、不跑 pytest、不改白名单。
守住三件事：白名单必须带 reason/登记日期；added/fixed 的切分；改名残留不能当修复。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import test_baseline as tb  # noqa: E402


def _entry(nodeid: str, reason: str = "既存失败", registered: str = "2026-12-07") -> dict:
    return {"nodeid": nodeid, "reason": reason, "registered": registered}


def _write(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_validate_entries_requires_reason_and_registered():
    good = [_entry("tests/test_a.py::test_a")]
    assert tb.validate_entries(good) == []

    bad = [
        _entry("tests/test_a.py::test_a", reason=""),
        _entry("tests/test_b.py::test_b", registered="2026-13-40"),
        {"nodeid": "no_module", "reason": "x", "registered": "2026-12-07"},
        _entry("tests/test_a.py::test_a"),   # 重复
    ]
    errors = tb.validate_entries(bad)
    text = " ".join(errors)
    assert "缺 reason" in text
    assert "registered 不是 ISO 日期" in text
    assert "nodeid 非法" in text
    assert "重复" in text


def test_compare_splits_added_fixed_known():
    entries = [_entry("tests/test_a.py::test_a"), _entry("tests/test_b.py::test_b")]
    lastfailed = {"tests/test_a.py::test_a", "tests/test_c.py::test_c"}
    diff = tb.compare(lastfailed, entries)
    assert diff["added"] == ["tests/test_c.py::test_c"]
    assert diff["fixed"] == ["tests/test_b.py::test_b"]
    assert diff["known"] == ["tests/test_a.py::test_a"]


def test_nodeid_exists_strips_params_and_detects_rename(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_x.py").write_text("def test_ok(value):\n    assert value\n", encoding="utf-8")
    assert tb.nodeid_exists("tests/test_x.py::test_ok[true]", root=tmp_path) is True
    assert tb.nodeid_exists("tests/test_x.py::test_renamed_away", root=tmp_path) is False
    assert tb.nodeid_exists("tests/test_missing.py::test_ok", root=tmp_path) is False


def test_split_in_flight_by_task_files():
    mapping = {"tests/test_wip.py": "q-326"}
    keep, in_flight = tb.split_in_flight(
        ["tests/test_wip.py::test_wip", "tests/test_new.py::test_new"], mapping)
    assert keep == ["tests/test_new.py::test_new"]
    assert in_flight == [{"nodeid": "tests/test_wip.py::test_wip", "task": "q-326"}]


def test_cli_writes_report_and_returns_one_on_added(tmp_path, capsys):
    cache = tmp_path / "lastfailed"
    _write(cache, {"tests/test_a.py::test_a": True, "tests/test_new.py::test_new": True})
    baseline = tmp_path / "baseline.json"
    _write(baseline, {"version": 1, "entries": [_entry("tests/test_a.py::test_a")]})
    md = tmp_path / "report.md"
    rc = tb.main(["--cache", str(cache), "--baseline", str(baseline),
                  "--queue", str(tmp_path / "queue.json"), "--md-out", str(md)])
    assert rc == 1
    text = md.read_text(encoding="utf-8")
    assert "tests/test_new.py::test_new" in text
    assert "新增 1" in text
    out = capsys.readouterr().out
    assert "+ tests/test_new.py::test_new" in out
    assert "当前树存在=否（改名/删除残留）" in out


def test_cli_returns_two_on_invalid_baseline(tmp_path):
    cache = tmp_path / "lastfailed"
    _write(cache, {"tests/test_a.py::test_a": True})
    baseline = tmp_path / "baseline.json"
    _write(baseline, {"version": 1, "entries": [{"nodeid": "tests/test_a.py::test_a",
                                                  "reason": "", "registered": "2026-12-07"}]})
    md = tmp_path / "report.md"
    rc = tb.main(["--cache", str(cache), "--baseline", str(baseline), "--md-out", str(md)])
    assert rc == 2
    assert not md.exists()


def test_fixed_entry_without_test_file_is_not_read_as_fixed(tmp_path):
    cache = tmp_path / "lastfailed"
    _write(cache, {"tests/test_a.py::test_a": True})
    baseline = tmp_path / "baseline.json"
    _write(baseline, {"version": 1, "entries": [
        _entry("tests/test_a.py::test_a"),
        _entry("tests/test_gone.py::test_gone"),
    ]})
    payload = tb.build_payload(cache, baseline)
    item = next(x for x in payload["fixed"] if x["nodeid"] == "tests/test_gone.py::test_gone")
    assert item["exists"] is False
    assert "不能当修复读" in " ".join(payload["conclusion"])
