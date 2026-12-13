"""tests/test_forward_tz_audit.py —— q-656 时区陷阱审计的六类夹具。

每个夹具都是「造一条坏记录 → 看它落在哪个桶、rc 是不是 1」：

1. +08:00 且同日              → ok，rc=0
2. UTC 跨日（23:30Z）         → date_mismatch，rc=1
3. 无 offset（naive）         → naive，rc=1（绝不能被当成本机时区悄悄放过）
4. 解析不了                   → invalid，rc=1
5. 字段为空                   → missing，只列不判，rc 仍 0
6. trade_date 不是 ISO 日期   → bad_trade_date，rc=1
另加：负 offset 但换算后同日必须 ok（证明我们真的做了换算，不是只认 +08 字符串）；
文件不存在 / 顶层结构坏 → CANNOT_RUN rc=2。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mod = _load("forward_tz_audit", "scripts/forward_tz_audit.py")


def _rec(**kw):
    base = {"trade_date": "2026-12-04", "predicted_at": "2026-12-04T19:43:18+08:00",
            "captured_at": "2026-12-04T19:43:18+08:00"}
    base.update(kw)
    return base


def _write(tmp_path: Path, records) -> Path:
    p = tmp_path / "snap.json"
    p.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False),
                 encoding="utf-8")
    return p


def test_ok_plus08_same_day_rc0():
    r = mod.audit_records([_rec()])
    assert r["rc"] == 0
    assert r["counts"]["ok"] == 2
    assert r["rows"] == []


def test_utc_cross_day_is_tz_cross_rc1():
    r = mod.audit_records([_rec(predicted_at="2026-12-04T23:30:00Z")])
    assert r["rc"] == 1
    assert r["counts"]["tz_cross"] == 1
    issue = r["rows"][0]["issues"][0]
    assert issue["code"] == "tz_cross"
    assert issue["shanghai_date"] == "2026-12-05"  # 上海已跨到次日
    assert issue["offset"] == "+0000"


def test_plus08_next_day_without_backfill_is_unlabeled_error():
    # 生产台账里 backfill=0 那条的形态：隔日写、却标成真实记录 → error
    r = mod.audit_records([{"trade_date": "2026-12-04",
                            "predicted_at": "2026-12-05T21:53:20+08:00",
                            "captured_at": "2026-12-05T19:43:18+08:00"}])
    assert r["rc"] == 1
    assert r["counts"]["late_write_unlabeled"] == 2
    assert r["counts"]["tz_cross"] == 0  # 关键：别把隔日写入误报成时区陷阱
    detail = r["rows"][0]["issues"][0]["detail"]
    assert "隔日补跑" in detail


def test_plus08_next_day_backfill0_is_error_not_warning():
    # 生产台账 record#1 的真实形态：隔日写 + backfill=0 → 必须判 error，不能只当提示
    r = mod.audit_records([{"trade_date": "2026-12-04", "backfill": 0,
                            "predicted_at": "2026-12-05T21:53:20+08:00",
                            "captured_at": "2026-12-05T21:53:20+08:00"}])
    assert r["rc"] == 1
    assert r["counts"]["late_write_unlabeled"] == 2
    assert r["counts"]["late_write"] == 0
    assert "backfill=0" in r["rows"][0]["issues"][0]["detail"]


def test_plus08_next_day_with_backfill1_is_only_warning():
    # 合法补录（backfill=1）：列出来但不升级成 error
    r = mod.audit_records([{"trade_date": "2026-12-04", "backfill": 1,
                            "predicted_at": "2026-12-05T19:43:18+08:00",
                            "captured_at": "2026-12-05T19:43:18+08:00"}])
    assert r["rc"] == 0
    assert r["counts"]["late_write"] == 2
    assert len(r["warnings"]) == 2
    assert r["rows"] == []


def test_naive_timestamp_is_flagged_not_coerced_rc1():
    r = mod.audit_records([_rec(captured_at="2026-12-04T19:43:18")])
    assert r["rc"] == 1
    assert r["counts"]["naive"] == 1
    # 关键：不能被当作 +08 静默通过（那会让 ok 多 1）
    assert r["counts"]["ok"] == 1


def test_invalid_string_rc1():
    r = mod.audit_records([_rec(predicted_at="not-a-time")])
    assert r["rc"] == 1
    assert r["counts"]["invalid"] == 1
    assert "解析失败" in r["rows"][0]["issues"][0]["detail"]


def test_missing_field_listed_but_not_rc1():
    r = mod.audit_records([_rec(captured_at=None)])
    assert r["rc"] == 0
    assert r["counts"]["missing"] == 1
    assert r["rows"] == []  # missing 不进 rows（无法核对，不是不一致）


def test_bad_trade_date_rc1():
    r = mod.audit_records([_rec(trade_date="2026/12/04")])
    assert r["rc"] == 1
    assert r["counts"]["bad_trade_date"] == 1
    assert r["rows"][0]["field"] == "trade_date"


def test_negative_offset_same_day_ok():
    # 2026-12-03T23:00:00-05:00 → 上海 12-04 12:00，同日，必须判 ok
    r = mod.audit_records([_rec(predicted_at="2026-12-03T23:00:00-05:00")])
    assert r["rc"] == 0
    assert r["counts"]["ok"] == 2


def test_main_rc1_on_bad_fixture_and_rc0_on_good(tmp_path, capsys):
    bad = _write(tmp_path, [_rec(predicted_at="2026-12-04T23:30:00Z")])
    assert mod.main(["--path", str(bad), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["rc"] == 1
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"records": [_rec()]}), encoding="utf-8")
    assert mod.main(["--path", str(good)]) == 0


def test_main_cannot_run_on_missing_or_broken(tmp_path):
    assert mod.main(["--path", str(tmp_path / "nope.json")]) == 2
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert mod.main(["--path", str(broken)]) == 2
    shape = tmp_path / "shape.json"
    shape.write_text(json.dumps({"records": {"a": 1}}), encoding="utf-8")
    assert mod.main(["--path", str(shape)]) == 2
