"""回填复权日线时的不可逆写入防护。"""
import importlib.util
from pathlib import Path

import pandas as pd


SCRIPT = Path(__file__).parent.parent / "scripts" / "repair_kline_qfq.py"
SPEC = importlib.util.spec_from_file_location("repair_kline_qfq", SCRIPT)
repair = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(repair)


def _row(date: str) -> dict:
    row = {column: 0 for column in repair.KLINE_COLUMNS}
    row.update({
        "date": date, "open": 10.0, "high": 11.0, "low": 9.0,
        "close": 10.5, "volume": 1000,
    })
    return row


def _stub_download(monkeypatch):
    monkeypatch.setattr(
        repair, "read_local",
        lambda path: (pd.DataFrame(), {}, "2020-01-01", "2020-12-31")
    )
    monkeypatch.setattr(repair, "fetch_full_history_szsh", lambda *args: (["x"], 1))
    monkeypatch.setattr(repair, "build_records", lambda *args: [_row("2021-01-04")])


def test_history_shortening_never_overwrites_without_explicit_opt_in(tmp_path, monkeypatch):
    path = tmp_path / "000001.csv"
    path.write_text("original-data", encoding="utf-8")
    _stub_download(monkeypatch)

    record = repair.repair_one("000001", path)

    assert record["status"] == "history_shortened_blocked"
    assert record["history_shortened"] is True
    assert path.read_text(encoding="utf-8") == "original-data"


def test_explicit_opt_in_replaces_via_normal_success_path(tmp_path, monkeypatch):
    path = tmp_path / "000001.csv"
    path.write_text("original-data", encoding="utf-8")
    _stub_download(monkeypatch)

    record = repair.repair_one("000001", path, allow_history_shortening=True)

    assert record["status"] == "ok"
    assert "2021-01-04" in path.read_text(encoding="utf-8")
