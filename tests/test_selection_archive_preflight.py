"""tests/test_selection_archive_preflight.py — 选股归档预检（scripts/selection_archive_preflight.py，q-610）单测。

钉住：六类 GAP 原因各自命中；多份取最新；STALE/GENERATED_DATE_DIFF 只提示不改判；
退出码 0/1/2；--json 键位；只读（不改任何 selection.json）。
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sap = _load("selection_archive_preflight_under_test", "scripts/selection_archive_preflight.py")

TZ = sap.LOCAL_TZ
DAY = "2026-12-07"
NOW = datetime(2026, 12, 7, 22, 20, tzinfo=TZ)


def _payload(signal_date=DAY, pit=True, consensus=None,
             generated_at="2026-12-07T21:58:53+08:00"):
    return {
        "timestamp": f"{signal_date}_215853_654238",
        "evaluation_metadata": {
            "schema_version": 1,
            "generated_at": generated_at,
            "signal_date": signal_date,
            "point_in_time_complete": pit,
        },
        "stats": {"valid": 38},
        "consensus": [{"code": "000001", "name": "平安银行"}] if consensus is None else consensus,
        "matched": [],
    }


def _write(tmp_path, name="2026-12-07_215853_654238", payload=None, raw=None) -> Path:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    p = d / "selection.json"
    p.write_text(raw if raw is not None else json.dumps(payload or _payload(), ensure_ascii=False),
                 encoding="utf-8")
    return p


def test_pass(tmp_path):
    _write(tmp_path)
    r = sap.preflight(tmp_path, sap.parse_date(DAY), NOW)
    assert r["status"] == "PASS"
    assert r["reasons"] == []
    assert r["info"]["consensus"] == 1


def test_no_file(tmp_path):
    r = sap.preflight(tmp_path, sap.parse_date(DAY), NOW)
    assert r["status"] == "GAP"
    assert r["reasons"] == ["NO_FILE"]
    assert r["file"] is None
    assert "archive_not_found" in sap.DOWNSTREAM["NO_FILE"]


def test_date_mismatch(tmp_path):
    _write(tmp_path, payload=_payload(signal_date="2026-12-04",
                                      generated_at="2026-12-04T21:58:53+08:00"))
    r = sap.preflight(tmp_path, sap.parse_date(DAY), NOW)
    assert r["status"] == "GAP"
    assert "DATE_MISMATCH" in r["reasons"]


def test_pit_incomplete(tmp_path):
    _write(tmp_path, payload=_payload(pit=False))
    r = sap.preflight(tmp_path, sap.parse_date(DAY), NOW)
    assert r["status"] == "GAP"
    assert "PIT_INCOMPLETE" in r["reasons"]


def test_no_consensus(tmp_path):
    _write(tmp_path, payload=_payload(consensus=[]))
    r = sap.preflight(tmp_path, sap.parse_date(DAY), NOW)
    assert r["status"] == "GAP"
    assert "NO_CONSENSUS" in r["reasons"]
    assert r["info"]["consensus"] == 0


def test_bad_json(tmp_path):
    _write(tmp_path, raw="{not json")
    r = sap.preflight(tmp_path, sap.parse_date(DAY), NOW)
    assert r["status"] == "GAP"
    assert r["reasons"] == ["BAD_JSON"]


def test_bad_generated_at(tmp_path):
    _write(tmp_path, payload=_payload(generated_at="昨天"))
    r = sap.preflight(tmp_path, sap.parse_date(DAY), NOW)
    assert r["status"] == "GAP"
    assert "BAD_GENERATED_AT" in r["reasons"]


def test_picks_latest_of_multiple(tmp_path):
    _write(tmp_path, name="2026-12-07_090000_000001", payload=_payload(consensus=[]))
    latest = _write(tmp_path, name="2026-12-07_215853_654238", payload=_payload())
    r = sap.preflight(tmp_path, sap.parse_date(DAY), NOW)
    assert r["status"] == "PASS"
    assert r["file"] == str(latest)


def test_stale_is_warning_only(tmp_path):
    p = _write(tmp_path)
    old = (NOW - timedelta(hours=30)).timestamp()
    os.utime(p, (old, old))
    r = sap.preflight(tmp_path, sap.parse_date(DAY), NOW)
    assert r["status"] == "PASS"
    assert "STALE" in r["warnings"]

    r2 = sap.preflight(tmp_path, sap.parse_date(DAY), NOW, stale_hours=0)
    assert r2["warnings"] == []


def test_generated_date_diff_is_warning(tmp_path):
    # 21:58 生成但时钟跨零点写成次日：只提示，不判 GAP
    _write(tmp_path, payload=_payload(generated_at="2026-12-08T00:05:00+08:00"))
    r = sap.preflight(tmp_path, sap.parse_date(DAY), NOW)
    assert r["status"] == "PASS"
    assert "GENERATED_DATE_DIFF" in r["warnings"]


def test_cli_rc_and_json(tmp_path, capsys):
    _write(tmp_path)
    rc = sap.main(["--date", DAY, "--selections-dir", str(tmp_path), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "PASS" and out["date"] == DAY

    rc = sap.main(["--date", "2026-12-08", "--selections-dir", str(tmp_path), "--json"])
    assert rc == 1
    assert json.loads(capsys.readouterr().out)["reasons"] == ["NO_FILE"]


def test_cli_bad_inputs(tmp_path, capsys):
    assert sap.main(["--date", "2026/12/07", "--selections-dir", str(tmp_path)]) == 2
    assert sap.main(["--date", DAY, "--selections-dir", str(tmp_path / "nope")]) == 2
    assert sap.main(["--date", DAY, "--selections-dir", str(tmp_path), "--stale-hours", "-1"]) == 2
    capsys.readouterr()


def test_cli_text_mentions_downstream(tmp_path, capsys):
    rc = sap.main(["--date", DAY, "--selections-dir", str(tmp_path)])
    assert rc == 1
    text = capsys.readouterr().out
    assert "NO_FILE" in text
    assert "archive_not_found" in text
