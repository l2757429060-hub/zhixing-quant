"""tests/test_audit_postclose.py — 盘后三处对账的干跑闸门（q-244）。

守四件事：
  1 文件缺失只降级、不抛异常，并把缺失写成 finding；
  2 三处条数不等时把差数原样报出来（gate/archive/selection 三个数都在）；
  3 --date 真的透传到三层读取，不会把别的日子的产物算进来；
  4 归档 JSON 损坏只记 unreadable，不让整份对账崩掉。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_postclose as ap  # noqa: E402


def _write_gate(path: Path, day: str, message: str, hhmmss: str = "17:30:05") -> None:
    """追加一行 gate 日志（gate 日志本来就是累积的；覆盖写会让「启动 + 退出码」这类两行用例只剩一行）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{day} {hhmmss} {message}\n")


def _archive(archive_dir: Path, day: str, aid: str, *, source="tdx", linked=None,
             declared_path: Path | None = None) -> dict:
    archive_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "archive_id": aid,
        "created_at": f"{day}T{aid.split('_')[1][:2]}:{aid.split('_')[1][2:4]}:{aid.split('_')[1][4:6]}.000000+08:00",
        "source": source,
        "reference_date": day,
        "stats": {"total_stocks": 5189, "updated": 0, "failed": 0},
        "extra": {"path": str(declared_path)} if declared_path else {},
    }
    (archive_dir / f"{aid}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    index_path = archive_dir / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        index = {"archives": [], "current": None, "linked_selections": {}}
    index["archives"].insert(0, aid)
    index["current"] = aid
    if linked:
        index["linked_selections"][aid] = linked
    index_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    return payload


def _selection(selections_dir: Path, name: str, *, with_files=True) -> None:
    d = selections_dir / name
    d.mkdir(parents=True, exist_ok=True)
    if with_files:
        (d / "report.md").write_text("report", encoding="utf-8")
        (d / "selection.json").write_text("{}", encoding="utf-8")


def _tree(tmp_path: Path) -> dict:
    data = tmp_path / "data"
    return {
        "root": tmp_path,
        "data": data,
        "gate": tmp_path / "tools" / "pipeline_gate.log",
        "selections": data / "reports" / "selections",
        "archive": data / "archive",
    }


def test_missing_files_degrade_without_crash(tmp_path):
    t = _tree(tmp_path)
    result = ap.audit("2026-12-06", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    codes = {f["code"] for f in result["findings"]}
    assert {"gate_log_missing", "archive_dir_missing", "selection_log_missing"} <= codes
    assert result["gate_log"]["lines"] == 0
    assert result["archive"]["count"] == 0
    assert result["selection"]["dirs"] == 0


def test_count_mismatch_reports_each_number(tmp_path):
    t = _tree(tmp_path)
    _write_gate(t["gate"], "2026-12-04", "CSV 覆盖=10523，启动 daily_pipeline.bat")
    _archive(t["archive"], "2026-12-04", "2026-12-04_180000")
    _archive(t["archive"], "2026-12-04", "2026-12-04_180100")
    for i in range(3):
        _selection(t["selections"], f"2026-12-04_19000{i}_000000")
    result = ap.audit("2026-12-04", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    detail = next(f["detail"] for f in result["findings"] if f["code"] == "counts_differ")
    assert "gate=1" in detail and "archive=2" in detail and "selection=3" in detail
    assert result["archive"]["count"] == 2
    assert result["selection"]["dirs"] == 3


def test_date_parameter_filters_every_source(tmp_path):
    t = _tree(tmp_path)
    _write_gate(t["gate"], "2026-12-04", "CSV 覆盖=10523，启动 daily_pipeline.bat")
    _write_gate(t["gate"], "2026-12-05", "CSV 覆盖=10523，启动 daily_pipeline.bat")
    _archive(t["archive"], "2026-12-04", "2026-12-04_180000")
    _archive(t["archive"], "2026-12-05", "2026-12-05_180000")
    _selection(t["selections"], "2026-12-04_190000_000000")
    _selection(t["selections"], "2026-12-05_190000_000000")
    result = ap.audit("2026-12-05", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    assert result["gate_log"]["lines"] == 1
    assert [i["file"] for i in result["archive"]["items"]] == ["2026-12-05_180000.json"]
    assert [i["name"] for i in result["selection"]["items"]] == ["2026-12-05_190000_000000"]
    assert result["date"] == "2026-12-05"


def test_cli_date_is_passed_through(tmp_path, capsys):
    t = _tree(tmp_path)
    day = "2026-12-04"
    _write_gate(t["gate"], day, "CSV 覆盖=10523，启动 daily_pipeline.bat")
    _archive(t["archive"], day, "2026-12-04_180000",
             linked=["2026-12-04_190000_000000"])
    _selection(t["selections"], "2026-12-04_190000_000000")
    rc = ap.main(["--date", day, "--root", str(t["root"]), "--gate-log", str(t["gate"]),
                  "--data-dir", str(t["data"]), "--no-fallback"])
    out = capsys.readouterr().out
    assert rc == 0
    assert f"## 盘后管线对账 {day}" in out
    assert "2026-12-05" not in out


def test_corrupt_archive_is_reported_not_fatal(tmp_path):
    t = _tree(tmp_path)
    t["archive"].mkdir(parents=True, exist_ok=True)
    (t["archive"] / "2026-12-04_180000.json").write_text("{broken", encoding="utf-8")
    result = ap.audit("2026-12-04", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    assert result["archive"]["unreadable"]
    assert result["archive"]["count"] == 0
    assert all(f["code"] != "archive_crash" for f in result["findings"])


def test_empty_day_falls_back_to_latest_real_date(tmp_path):
    t = _tree(tmp_path)
    _archive(t["archive"], "2026-12-04", "2026-12-04_180000")
    _selection(t["selections"], "2026-12-04_190000_000000")
    result = ap.audit("2026-12-06", root=t["root"], gate_log=t["gate"], data_dir=t["data"])
    assert result["date"] == "2026-12-06"
    assert result["archive"]["count"] == 0
    assert result["fallback"]["date"] == "2026-12-04"
    assert result["fallback"]["archive"]["count"] == 1


def test_selection_log_rows_and_incomplete_dirs(tmp_path):
    t = _tree(tmp_path)
    t["data"].mkdir(parents=True, exist_ok=True)
    (t["data"] / "system_log.md").write_text(
        "# 系统更新日志\n\n## 2026-12-04\n\n| 时间 | 类型 | 状态 | 摘要 | 耗时 |\n"
        "|---|---|---|---|---|\n| 18:01:00 | 选股 | ✓ | 全量选股完成 | 12s |\n", encoding="utf-8")
    _selection(t["selections"], "2026-12-04_190000_000000", with_files=False)
    result = ap.audit("2026-12-04", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    assert result["selection"]["log_rows"] == 1
    codes = {f["code"] for f in result["findings"]}
    assert "selection_dir_incomplete" in codes


# ── q-281：文件在、但当天一条选股行都没有 ───────────────────

def _write_selection_log(data_dir: Path, text: str) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "system_log.md").write_text(text, encoding="utf-8")


_HEADER = "# 系统更新日志\n\n| 时间 | 类型 | 状态 | 摘要 | 耗时 |\n|---|---|---|---|---|\n"


def _codes(result: dict) -> set[str]:
    return {f["code"] for f in result["findings"]}


def test_selection_log_today_missing_is_error_when_gate_started(tmp_path):
    """交易日 + 闸门真启动过 + 日志文件在，但当天小节 0 行 → FAIL。"""
    t = _tree(tmp_path)
    _write_gate(t["gate"], "2026-12-04", "CSV 覆盖=10523，启动 daily_pipeline.bat")
    _write_gate(t["gate"], "2026-12-04", "daily_pipeline.bat 退出码=0", hhmmss="17:31:02")
    # 文件存在、只有前一天的小节，当天既无小节也无行
    _write_selection_log(t["data"], _HEADER
                         + "\n## 2026-12-03\n\n| 18:01:00 | 选股 | ✓ | 前一日完成 | 12s |\n")
    result = ap.audit("2026-12-04", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    assert result["selection"]["log_exists"]
    assert result["selection"]["log_rows"] == 0
    assert not result["selection"]["log_section_exists"]
    finding = next(f for f in result["findings"] if f["code"] == "selection_log_today_missing")
    assert finding["severity"] == "error"
    assert "0 条选股行" in finding["detail"] and "小节不存在" in finding["detail"]
    assert "selection_log_missing" not in _codes(result)   # 与「文件整体缺失」分开
    assert result["errors"] >= 1

    rc = ap.main(["--date", "2026-12-04", "--root", str(t["root"]),
                  "--gate-log", str(t["gate"]), "--data-dir", str(t["data"]),
                  "--no-fallback"])
    assert rc == 1


def test_selection_log_today_rows_clears_finding(tmp_path):
    t = _tree(tmp_path)
    _write_gate(t["gate"], "2026-12-04", "CSV 覆盖=10523，启动 daily_pipeline.bat")
    _write_selection_log(t["data"], _HEADER
                         + "\n## 2026-12-04\n\n| 18:01:00 | 选股 | ✓ | 全量选股完成 | 12s |\n")
    result = ap.audit("2026-12-04", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    assert result["selection"]["log_rows"] == 1
    assert "selection_log_today_missing" not in _codes(result)


def test_selection_log_missing_file_keeps_old_finding_only(tmp_path):
    t = _tree(tmp_path)
    _write_gate(t["gate"], "2026-12-04", "CSV 覆盖=10523，启动 daily_pipeline.bat")
    result = ap.audit("2026-12-04", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    assert "selection_log_missing" in _codes(result)
    assert "selection_log_today_missing" not in _codes(result)


def test_today_missing_not_reported_on_non_trading_day(tmp_path):
    """周日闸门也会记一行「启动」，但那天不该有选股行（q-281 防误报）。"""
    t = _tree(tmp_path)
    _write_gate(t["gate"], "2026-12-06", "CSV 覆盖=10523，启动 daily_pipeline.bat")
    _write_gate(t["gate"], "2026-12-06", "daily_pipeline.bat 退出码=0", hhmmss="17:30:09")
    _write_selection_log(t["data"], _HEADER)          # 文件在，但一条选股行都没有
    result = ap.audit("2026-12-06", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    assert result["selection"]["log_exists"] and result["selection"]["log_rows"] == 0
    assert "selection_log_today_missing" not in _codes(result)


def test_today_missing_counts_selection_rows_not_any_row(tmp_path):
    """当天只有「配置」行、没有「选股」行 → 仍算缺（配置行不能顶替选股证据）。"""
    t = _tree(tmp_path)
    _write_gate(t["gate"], "2026-12-04", "CSV 覆盖=10523，启动 daily_pipeline.bat")
    _write_selection_log(t["data"], _HEADER
                         + "\n## 2026-12-04\n\n| 09:10:00 | 配置 | ✓ | 改了个阈值 | - |\n")
    result = ap.audit("2026-12-04", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    assert result["selection"]["log_rows"] == 1          # 行有
    assert result["selection"]["log_selection_rows"] == 0  # 但不是选股行
    finding = next(f for f in result["findings"] if f["code"] == "selection_log_today_missing")
    assert "0 条选股行" in finding["detail"] and "其它日志行 1 条" in finding["detail"]


def test_today_missing_needs_gate_launch_not_just_skip_line(tmp_path):
    """gate 只有「跳过」没有启动 → 管线本就没跑，缺行不算错。"""
    t = _tree(tmp_path)
    _write_gate(t["gate"], "2026-12-04", "CSV 覆盖=1200 (<4500)，全市场数据未补齐，跳过选股")
    _write_selection_log(t["data"], _HEADER)
    result = ap.audit("2026-12-04", root=t["root"], gate_log=t["gate"],
                      data_dir=t["data"], with_fallback=False)
    assert result["gate_log"]["started"] == 0
    assert "selection_log_today_missing" not in _codes(result)
