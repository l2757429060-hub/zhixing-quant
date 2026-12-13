"""q-263 的守门：选股目录必须挂到 current 归档，且「挂不上」要看得见。

index.linked_selections 长期恒为空，盘后对账只能看到「15 个选股目录一个都没挂上」
这种二手症状。这里钉四件事：
1. 成功挂上后索引里确实有该目录名；
2. current 为空时不是静默跳过——有 warning 与 archive.link 事件；
3. 写索引失败（目录不可写/索引损坏）要报出来，不许当成「没关系」；
4. 当日目录的筛选口径：只认日期前缀 + 含 selection.json 的目录。
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from daily_pipeline import _link_selections, _today_selection_dirs  # noqa: E402
from utils.data_archive import DataArchive  # noqa: E402


def _make_selection_dir(root: Path, name: str) -> Path:
    d = root / "reports" / "selections" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "selection.json").write_text('{"matched_count": 0}', encoding="utf-8")
    return d


def _link_events(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_link_success_lands_in_index(tmp_path: Path) -> None:
    d = _make_selection_dir(tmp_path, "2026-12-07_093000_123456")
    aid = DataArchive(tmp_path).snapshot()
    stats = _link_selections(tmp_path, report_dirs=[d])
    assert stats == {"status": "ok", "candidates": 1, "linked": 1,
                     "already": 0, "failed": 0}
    index = DataArchive(tmp_path).get_index()
    assert index["linked_selections"][aid] == ["2026-12-07_093000_123456"]


def test_second_link_is_idempotent(tmp_path: Path) -> None:
    d = _make_selection_dir(tmp_path, "2026-12-07_093000_123456")
    DataArchive(tmp_path).snapshot()
    _link_selections(tmp_path, report_dirs=[d])
    stats = _link_selections(tmp_path, report_dirs=[d])
    assert stats["linked"] == 0 and stats["already"] == 1 and stats["status"] == "ok"
    index = DataArchive(tmp_path).get_index()
    assert list(index["linked_selections"].values()) == [["2026-12-07_093000_123456"]]


def test_no_current_is_visible_not_silent(tmp_path: Path, caplog) -> None:
    d = _make_selection_dir(tmp_path, "2026-12-07_093000_123456")
    with caplog.at_level(logging.WARNING):
        stats = _link_selections(tmp_path, report_dirs=[d])  # 没有任何归档
    assert stats["status"] == "no_current"
    msgs = _link_events(caplog)
    assert any("current 为空" in m for m in msgs)


def test_corrupt_index_is_reported(tmp_path: Path, caplog) -> None:
    d = _make_selection_dir(tmp_path, "2026-12-07_093000_123456")
    archive = DataArchive(tmp_path)
    archive.snapshot()
    archive.index_file.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        stats = _link_selections(tmp_path, report_dirs=[d])
    assert stats["status"] == "read_failed"
    assert any("归档索引" in m for m in _link_events(caplog))


def test_write_failure_is_counted(tmp_path: Path, caplog, monkeypatch) -> None:
    d = _make_selection_dir(tmp_path, "2026-12-07_093000_123456")
    DataArchive(tmp_path).snapshot()

    def boom(self, index):
        raise OSError("disk full")

    monkeypatch.setattr(DataArchive, "_write_index", boom)
    with caplog.at_level(logging.WARNING):
        stats = _link_selections(tmp_path, report_dirs=[d])
    assert stats["status"] == "link_failed" and stats["failed"] == 1
    assert any(d.name in m for m in _link_events(caplog))


def test_today_dirs_only_pick_date_prefix_with_selection_json(tmp_path: Path) -> None:
    keep = _make_selection_dir(tmp_path, "2026-12-07_093000_123456")
    _make_selection_dir(tmp_path, "2026-12-06_093000_123456")  # 昨天：不算
    empty = tmp_path / "reports" / "selections" / "2026-12-07_100000"
    empty.mkdir(parents=True)  # 没有 selection.json：不算
    legacy = tmp_path / "reports" / "2026-12-07_101500"
    legacy.mkdir(parents=True)
    (legacy / "selection.json").write_text("{}", encoding="utf-8")  # 旧结构：算
    got = _today_selection_dirs(tmp_path, day="2026-12-07")
    assert [d.name for d in got] == [keep.name, "2026-12-07_101500"]
    assert all(d.name.startswith("2026-12-07") for d in got)
