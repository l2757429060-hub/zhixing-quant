"""tests/test_review_postclose.py — 复盘包里的盘后三处（q-267）。

守四件事：
  1 三处条数原样取自 scripts/audit_postclose，不在这边另算一套；
  2 缺一处就写 MISSING，绝不把「读不到」印成 0（空跑装绿正是最贵的假象）；
  3 render 的段落里三个数字都在，位置在「自动发现」之前；
  4 老 packet 的 ev 没有 postclose 键时只印「未采集」，不崩。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import review as rv  # noqa: E402

DAY = "2026-12-04"


def _tree(tmp_path: Path) -> dict:
    data = tmp_path / "data"
    return {
        "root": tmp_path,
        "data": data,
        "gate": tmp_path / "tools" / "pipeline_gate.log",
        "archive": data / "archive",
        "selections": data / "reports" / "selections",
    }


def _gate(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{ln}\n" for ln in lines), encoding="utf-8")


def _archive(archive_dir: Path, day: str, aid: str) -> None:
    archive_dir.mkdir(parents=True, exist_ok=True)
    payload = {"archive_id": aid, "created_at": f"{day}T18:00:00+08:00", "source": "tdx",
               "reference_date": day, "stats": {"total_stocks": 5189, "updated": 0, "failed": 0}}
    (archive_dir / f"{aid}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _selection(selections_dir: Path, name: str) -> None:
    d = selections_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "report.md").write_text("report", encoding="utf-8")


def _ev(postclose) -> dict:
    return {"day": DAY, "commits": [], "dirty": [], "decisions_today": 1, "postclose": postclose}


def test_postclose_counts_come_from_audit(tmp_path):
    t = _tree(tmp_path)
    _gate(t["gate"], [f"{DAY} 17:30:05 CSV 覆盖=10523，启动 daily_pipeline.bat",
                      f"{DAY} 17:31:02 daily_pipeline.bat 退出码=0"])
    _archive(t["archive"], DAY, f"{DAY}_180000")
    _selection(t["selections"], f"{DAY}_190000_000000")
    _selection(t["selections"], f"{DAY}_191500_123456")
    pc = rv._postclose(t["root"], DAY, gate_log=t["gate"])
    assert pc["gate_lines"] == 2 and pc["gate_csv"] == [10523]
    assert pc["archive_count"] == 1
    assert pc["selection_dirs"] == 2
    assert pc["gate_exists"] and pc["archive_exists"] and pc["selection_exists"]


def test_missing_sources_render_as_missing_not_zero(tmp_path):
    t = _tree(tmp_path)   # 什么都没有：gate 文件、归档目录、选股目录全缺
    pc = rv._postclose(t["root"], DAY, gate_log=t["gate"])
    assert pc["gate_exists"] is False and pc["archive_exists"] is False
    assert pc["selection_exists"] is False and pc["selection_log_exists"] is False
    text = rv.render(_ev(pc))
    section = text.split("## 盘后三处（A 证据链）", 1)[1].split("## 自动发现", 1)[0]
    assert section.count("MISSING") >= 4
    assert "gate 日志行数：0" not in section   # 读不到不许印成 0


def test_render_prints_three_numbers_before_auto_findings(tmp_path):
    t = _tree(tmp_path)
    _gate(t["gate"], [f"{DAY} 17:30:05 CSV 覆盖=10523，启动 daily_pipeline.bat"])
    _archive(t["archive"], DAY, f"{DAY}_180000")
    _selection(t["selections"], f"{DAY}_190000_000000")
    text = rv.render(_ev(rv._postclose(t["root"], DAY, gate_log=t["gate"])))
    assert "## 盘后三处（A 证据链）" in text
    assert "gate 日志行数：1" in text
    assert "归档份数：1" in text
    assert "选股目录数：1" in text
    assert text.index("## 盘后三处（A 证据链）") < text.index("## 自动发现")


def test_render_without_postclose_key_still_works():
    ev = {"day": DAY, "commits": [], "dirty": [], "decisions_today": 1}
    text = rv.render(ev)
    assert "## 盘后三处（A 证据链）" in text
    assert "未采集" in text
    assert "## 自动发现" in text


def test_broken_audit_does_not_crash_packet(tmp_path):
    """对账脚本自身异常时只记 error + MISSING，packet 照常生成。"""
    t = _tree(tmp_path)
    pc = rv._postclose(t["root"] / "nonexistent_root", DAY, gate_log=t["gate"])
    assert pc.get("error") or pc.get("gate_exists") is False
    text = rv.render(_ev(pc))
    assert "## 自动发现" in text
