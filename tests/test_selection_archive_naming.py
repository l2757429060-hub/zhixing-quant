"""q-266：选股目录时间戳口径统一为 6 位微秒。

守四件事：
1. 新落盘的 ``data/reports/selections`` 目录名是 ``YYYY-MM-DD_HHMMSS_%f``；
2. 同一秒内多次选股不撞名（同微秒撞了就往后挪，不共用一个目录）；
3. 历史目录不迁移、不改名（旧格式仍在原处）；
4. 其他类目（backtests/ai_analysis/...）的旧格式不变，避免顺手扩大改动面。
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_selector import selection_archive as sa  # noqa: E402

MICRO_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{6}_\d{6}$")
LEGACY_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{6}$")


def _reports(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "reports"
    monkeypatch.setattr(sa, "REPORTS_DIR", root)
    return root


def test_selection_dir_name_is_date_hhmmss_usec():
    name = sa.selection_dir_name(datetime(2026, 12, 4, 19, 0, 0, 123456))
    assert name == "2026-12-04_190000_123456"
    assert MICRO_NAME.match(name)


def test_label_prefix_keeps_microseconds():
    name = sa.selection_dir_name(datetime(2026, 12, 4, 19, 0, 0, 7), label="B1")
    assert name.startswith("B1_2026-12-04_190000_")
    assert name.endswith("_000007")


def test_create_selection_dir_uses_microseconds(tmp_path, monkeypatch):
    _reports(tmp_path, monkeypatch)
    path = sa.create_report_dir("selections", now=datetime(2026, 12, 4, 19, 0, 0, 654321))
    assert path.is_dir()
    assert MICRO_NAME.match(path.name)
    assert path.parent == tmp_path / "reports" / "selections"


def test_same_microsecond_does_not_share_directory(tmp_path, monkeypatch):
    """两次选股落在同一微秒：第二次往后挪 1µs，不共用目录（同日排序不撞名）。"""
    _reports(tmp_path, monkeypatch)
    fixed = datetime(2026, 12, 4, 19, 0, 0, 500000)
    first = sa.create_report_dir("selections", now=fixed)
    second = sa.create_report_dir("selections", now=fixed)
    assert first != second and first.is_dir() and second.is_dir()
    assert second.name.endswith("_500001")


def test_same_second_many_runs_sort_stably(tmp_path, monkeypatch):
    _reports(tmp_path, monkeypatch)
    fixed = datetime(2026, 12, 4, 9, 30, 0, 1000)
    names = [sa.create_report_dir("selections", now=fixed).name for _ in range(3)]
    assert len(set(names)) == 3
    assert names == sorted(names)               # 字典序=时间序，不打架


def test_historical_legacy_dirs_are_left_alone(tmp_path, monkeypatch):
    _reports(tmp_path, monkeypatch)
    legacy = tmp_path / "reports" / "selections" / "2026-12-04_190000"
    legacy.mkdir(parents=True)
    (legacy / "selection.json").write_text("{}", encoding="utf-8")
    new_dir = sa.create_report_dir("selections", now=datetime(2026, 12, 7, 7, 30, 0, 1))
    assert legacy.is_dir() and LEGACY_NAME.match(legacy.name)
    assert new_dir.name != legacy.name and MICRO_NAME.match(new_dir.name)


def test_other_categories_keep_legacy_format(tmp_path, monkeypatch):
    _reports(tmp_path, monkeypatch)
    path = sa.create_report_dir("backtests", "B1", now=datetime(2026, 12, 4, 19, 0, 0, 999999))
    assert path.name == "B1_2026-12-04_190000"
    assert not path.name.endswith("_999999")


def test_explicit_flag_overrides_category_default(tmp_path, monkeypatch):
    _reports(tmp_path, monkeypatch)
    micro = sa.create_report_dir("backtests", with_microseconds=True,
                                 now=datetime(2026, 12, 4, 19, 0, 0, 1))
    assert micro.name == "2026-12-04_190000_000001"
    legacy = sa.create_report_dir("selections", with_microseconds=False,
                                  now=datetime(2026, 12, 4, 19, 0, 0, 1))
    assert legacy.name == "2026-12-04_190000"
