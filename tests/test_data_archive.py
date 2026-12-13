"""数据归档系统单元测试"""
import sys, tempfile, os
from datetime import datetime, timezone, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from utils.data_archive import DataArchive


@pytest.fixture
def archive():
    d = tempfile.mkdtemp()
    yield DataArchive(d)
    # cleanup
    import shutil
    try:
        shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass


class TestDataArchive:
    def test_snapshot(self, archive):
        aid = archive.snapshot(source="test", total_stocks=100, updated=50)
        assert aid.startswith("20")
        assert archive.current()["archive_id"] == aid

    def test_snapshots_created_in_same_second_keep_distinct_audit_records(self, archive):
        first = archive.snapshot(source="first", total_stocks=100)
        second = archive.snapshot(source="second", total_stocks=200)

        assert first != second
        assert archive.get(first)["source"] == "first"
        assert archive.get(second)["source"] == "second"
        assert archive.get_index()["archives"][:2] == [second, first]

    def test_snapshot_uses_china_standard_time_for_audit_metadata(self, archive, monkeypatch):
        china_time = datetime(2026, 9, 5, 0, 30, tzinfo=timezone(timedelta(hours=8)))
        monkeypatch.setattr("utils.data_archive.shanghai_now", lambda: china_time)

        aid = archive.snapshot(source="test")

        assert aid == "2026-09-05_003000"
        assert archive.get(aid)["created_at"] == china_time.isoformat()
        assert archive.get(aid)["reference_date"] == "2026-09-05"

    def test_list_recent(self, archive):
        for i in range(5):
            archive.snapshot(source="test", total_stocks=i * 100)
        recent = archive.list_recent(3)
        assert len(recent) == 3

    def test_link_selection(self, archive):
        aid = archive.snapshot(source="test")
        archive.link_selection(aid, "data/reports/my_run")
        assert "my_run" in archive.get_selections_for(aid)

    def test_interrupted_index_write_preserves_previous_audit_index(self, archive, monkeypatch):
        aid = archive.snapshot(source="test")
        original = archive.index_file.read_text(encoding="utf-8")
        monkeypatch.setattr('utils.data_archive.json.dump',
                            lambda *args, **kwargs: (_ for _ in ()).throw(OSError('disk full')))

        with pytest.raises(OSError, match='disk full'):
            archive.link_selection(aid, 'data/reports/interrupted')

        assert archive.index_file.read_text(encoding="utf-8") == original
        assert not archive.index_file.with_suffix('.json.tmp').exists()

    def test_rollback(self, archive):
        a1 = archive.snapshot(source="v1", total_stocks=300)
        a2 = archive.snapshot(source="v2", total_stocks=400)
        assert archive.current()["archive_id"] == a2
        ok = archive.rollback(a1)
        assert ok
        assert archive.current()["archive_id"] == a1
        assert len(archive.rollback_history()) == 1

    def test_rollback_nonexistent(self, archive):
        assert archive.rollback("nonexistent") is False

    def test_audit_summary(self, archive):
        archive.snapshot(source="init", total_stocks=5000, updated=5000, failed=0)
        summary = archive.audit_summary(days=7)
        assert summary["total_updates"] >= 1
        assert summary["current_version"] is not None

    def test_format_audit(self, archive):
        archive.snapshot(source="daily", total_stocks=1000, updated=50, failed=2)
        md = archive.format_audit()
        assert "数据接入审计" in md
        assert "当前版本" in md
