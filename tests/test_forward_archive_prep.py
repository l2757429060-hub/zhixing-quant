"""q-567 forward 归档前置体检单测：两面 × 五类结果，全部合成夹具，不读生产数据。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import forward_archive_prep as prep  # noqa: E402

DAY = "2026-12-07"
BAD_DAY = "2026-12-06"


def _selections(tmp_path: Path) -> Path:
    d = tmp_path / "selections"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _archive(
    tmp_path: Path,
    name: str = f"{DAY}_220000_000001",
    *,
    signal_date: str = DAY,
    pit: bool = True,
    consensus: int = 3,
    guards_skipped: bool = False,
    synthetic: bool = False,
    with_meta: bool = True,
    top_level_fields: bool = False,
) -> Path:
    d = _selections(tmp_path) / name
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": name,
        "stats": {"guards_skipped": guards_skipped},
        "consensus": [{"code": f"{i:06d}", "name": "x"} for i in range(consensus)],
        "matched": [],
    }
    if synthetic:
        payload["synthetic_data"] = True
    if with_meta:
        payload["evaluation_metadata"] = {
            "signal_date": signal_date,
            "point_in_time_complete": pit,
        }
    if top_level_fields:
        payload["signal_date"] = signal_date
        payload["point_in_time_complete"] = pit
    (d / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def _bat(
    tmp_path: Path,
    *,
    archive_line: str = r".venv\Scripts\python.exe daily_pipeline.py >> logs\pipeline.log 2>&1",
    has_archive: bool = True,
    archive_after_record: bool = False,
    archive_is_comment: bool = False,
    has_record: bool = True,
) -> Path:
    record = r".venv\Scripts\python.exe scripts\forward_ledger_daily.py record --data-dir data >> %LOG% 2>&1"
    preflight = r".venv\Scripts\python.exe scripts\forward_preflight.py --data-dir data >> %LOG% 2>&1"
    lines = [
        "@echo off",
        "setlocal",
        "chcp 65001 >nul",
        "cd /d D:\\Projects\\a-share-quant-selector",
        "set LOG=data\\logs\\forward_ledger_daily.log",
        "echo [%DATE% %TIME%] START >> %LOG%",
        preflight,
    ]
    if has_archive and not archive_after_record:
        lines.append(("rem " + archive_line) if archive_is_comment else archive_line)
    if has_record:
        lines.append(record)
    if has_archive and archive_after_record:
        lines.append(archive_line)
    lines.append(r".venv\Scripts\python.exe scripts\forward_ledger_daily.py verify --data-dir data >> %LOG% 2>&1")
    lines.append("exit /b %RC%")
    p = tmp_path / "forward_ledger_daily_run.bat"
    p.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    return p


def _run(tmp_path: Path, capsys, *extra: str) -> tuple[int, str]:
    rc = prep.main([
        "--date", DAY,
        "--selections-dir", str(tmp_path / "selections"),
        "--bat", str(tmp_path / "forward_ledger_daily_run.bat"),
        *extra,
    ])
    return rc, capsys.readouterr().out


def test_pass_when_data_and_chain_ok(tmp_path, capsys):
    _archive(tmp_path)
    _bat(tmp_path)
    rc, out = _run(tmp_path, capsys)
    assert rc == 0, out
    assert "FORWARD_ARCHIVE_PREP " + DAY + " PASS" in out
    assert "数据面=OK" in out and "链路面=OK" in out
    assert "NEXT 到点前要跑的一条：scripts\\forward_ledger_daily_run.bat" in out


def test_data_missing_is_fail_rc2(tmp_path, capsys):
    _selections(tmp_path)
    _bat(tmp_path)
    rc, out = _run(tmp_path, capsys)
    assert rc == 2, out
    assert "FAIL" in out and "数据面=MISSING" in out and "链路面=OK" in out
    assert "NEXT 到点前要跑的一条：cmd /c daily_pipeline.bat" in out


def test_archive_after_record_warns_rc1(tmp_path, capsys):
    _archive(tmp_path)
    _bat(tmp_path, archive_after_record=True)
    rc, out = _run(tmp_path, capsys)
    assert rc == 1, out
    assert "WARN" in out and "链路面=ARCHIVE_AFTER_RECORD" in out
    assert "在 record @L" in out and "之后" in out


def test_both_faces_bad_is_fail_rc3(tmp_path, capsys):
    _selections(tmp_path)
    _bat(tmp_path, has_archive=False)
    rc, out = _run(tmp_path, capsys)
    assert rc == 3, out
    assert "FAIL" in out and "数据面=MISSING" in out and "链路面=NO_ARCHIVE_SEGMENT" in out


def test_cannot_run_when_selections_dir_missing(tmp_path, capsys):
    _bat(tmp_path)
    rc, out = _run(tmp_path, capsys)
    assert rc == 4, out
    assert "CANNOT_RUN" in out and "归档目录取不到" in out


def test_cannot_run_when_bat_missing(tmp_path, capsys):
    _selections(tmp_path)
    rc, out = _run(tmp_path, capsys)
    assert rc == 4, out
    assert "CANNOT_RUN" in out and "每日链 bat 取不到" in out


def test_cannot_run_bad_date(tmp_path, capsys):
    _archive(tmp_path)
    _bat(tmp_path)
    rc = prep.main([
        "--date", "2026/12/07",
        "--selections-dir", str(tmp_path / "selections"),
        "--bat", str(tmp_path / "forward_ledger_daily_run.bat"),
    ])
    out = capsys.readouterr().out
    assert rc == 4, out
    assert "日期非法" in out


@pytest.mark.parametrize(
    "kwargs,problem",
    [
        ({"signal_date": BAD_DAY}, "signal_date="),
        ({"pit": False}, "point_in_time_complete=False"),
        ({"consensus": 0}, "consensus 为空"),
    ],
)
def test_field_failures_rc2(tmp_path, capsys, kwargs, problem):
    _archive(tmp_path, **kwargs)
    _bat(tmp_path)
    rc, out = _run(tmp_path, capsys)
    assert rc == 2, out
    assert "数据面=FIELDS" in out and problem in out


def test_newest_fixture_skipped_production_chosen(tmp_path, capsys):
    _archive(tmp_path, f"{DAY}_204049_000001")           # 生产：更早
    _archive(tmp_path, f"{DAY}_215853_000002", consensus=1, guards_skipped=True)  # 夹具：最新
    _bat(tmp_path)
    rc, out = _run(tmp_path, capsys)
    assert rc == 0, out
    assert "跳过 2026-12-07_215853_000002：guards_skipped" in out
    assert "选中：" in out and "204049" in out


def test_only_fixtures_is_non_production_rc2(tmp_path, capsys):
    _archive(tmp_path, guards_skipped=True)
    _bat(tmp_path)
    rc, out = _run(tmp_path, capsys)
    assert rc == 2, out
    assert "数据面=NON_PRODUCTION" in out and "没有可用的生产归档" in out


def test_legacy_ai_selector_schema_is_non_production(tmp_path, capsys):
    d = _selections(tmp_path) / f"{DAY}_210000_000003"
    d.mkdir(parents=True)
    (d / "selection.json").write_text(json.dumps({
        "date": DAY, "datetime": DAY + " 21:00:00", "matched_count": 0,
        "matched": [], "results": {}, "quotes": {},
    }, ensure_ascii=False), encoding="utf-8")
    _bat(tmp_path)
    rc, out = _run(tmp_path, capsys)
    assert rc == 2, out
    assert "non_pipeline_schema" in out


def test_incomplete_dir_without_selection_json_visible(tmp_path, capsys):
    d = _selections(tmp_path) / f"{DAY}_220500_000004"
    d.mkdir(parents=True)
    _bat(tmp_path)
    rc, out = _run(tmp_path, capsys)
    assert rc == 2, out
    assert "半截（无 selection.json）：2026-12-07_220500_000004" in out


def test_rem_commented_archive_line_does_not_count(tmp_path, capsys):
    _archive(tmp_path)
    _bat(tmp_path, archive_is_comment=True)
    rc, out = _run(tmp_path, capsys)
    assert rc == 1, out
    assert "链路面=NO_ARCHIVE_SEGMENT" in out


def test_top_level_metadata_fallback_accepted(tmp_path, capsys):
    _archive(tmp_path, with_meta=False, top_level_fields=True)
    _bat(tmp_path)
    rc, out = _run(tmp_path, capsys)
    assert rc == 0, out
    assert "字段取自顶层" in out


def test_json_output_is_parseable(tmp_path, capsys):
    _archive(tmp_path)
    _bat(tmp_path)
    rc, out = _run(tmp_path, capsys, "--json")
    assert rc == 0, out
    data = json.loads(out)
    assert data["verdict"] == "PASS" and data["rc"] == 0
    assert data["chain"]["status"] == "ok"


def test_production_pick_matches_forward_ledger_scan(tmp_path):
    """本脚本的「生产归档」选择必须与 record 端 scan_source_archives 同口径。"""
    scan = pytest.importorskip("pipeline.forward_ledger").scan_source_archives
    _archive(tmp_path, f"{DAY}_200000_000001")
    _archive(tmp_path, f"{DAY}_210000_000002", guards_skipped=True)
    _archive(tmp_path, f"{DAY}_220000_000003", synthetic=True)
    prod, skipped, _ = prep.scan_date_archives(tmp_path / "selections", DAY)
    expected_prod, expected_skipped = scan(tmp_path / "selections", DAY)
    assert [p.name for p in prod] == [p.name for p in expected_prod] == [f"{DAY}_200000_000001"]
    assert sorted(n for n, _ in skipped) == sorted(n for n, _ in expected_skipped)
