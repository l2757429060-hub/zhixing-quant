"""q-719：上市日台账最小 schema + 短历史 known/unknown 两态校验器的单测。

不读真实行情/真实台账：全部用 tmp_path 造样本。重点断言
① unknown 绝不判断档（bucket 恒为 None）；② 缺表/坏行/未来日期三类坏样本都被点名；
③ 与 oos_validate 的 data/pit_universe.json 消费契约兼容。
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from scripts import listing_date_ledger as ld
from scripts import oos_validate as ov

AS_OF = date(2026, 12, 8)
HEADER = "date,open,high,low,close,volume,amount,turnover,market_cap"


def write_bars(data_dir: Path, code: str, dates: list[str], sub: str = "60") -> Path:
    folder = data_dir / sub
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{code}.csv"
    body = "\n".join(f"{d},10,10,10,10,100,1000,0.1,1000" for d in dates)
    path.write_text(HEADER + "\n" + body + "\n", encoding="utf-8")
    return path


def write_ledger(tmp_path: Path, records: dict) -> Path:
    path = tmp_path / "pit_universe.json"
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return path


def payload_for(tmp_path: Path, ledger: ld.Ledger, data_dir: Path, **kw) -> dict:
    spans = ld.scan_bars(data_dir)
    return ld.build_payload(ledger, spans, as_of=AS_OF, **kw)


def test_missing_table_is_defect_and_unknown_never_judges(tmp_path):
    data = tmp_path / "data"
    write_bars(data, "600001", ["2026-12-01", "2026-11-28"])
    ledger = ld.load_json_ledger(tmp_path / "pit_universe.json", as_of=AS_OF)
    assert not ledger.exists
    assert any("缺表" in msg for msg in ledger.issues)

    payload = payload_for(tmp_path, ledger, data, short_limit=100)
    row = payload["codes"][0]
    assert row["state"] == "unknown"
    assert row["bucket"] is None
    assert "不判断档" in row["reason"]
    assert ld.exit_code(payload) == 2


def test_bad_row_with_impossible_date_is_named_and_unknown(tmp_path):
    data = tmp_path / "data"
    write_bars(data, "600001", ["2026-12-01"])
    ledger_path = write_ledger(
        tmp_path,
        {"600001": {"listing_date": "2026-02-30", "source": "test", "fetched_at": "2026-12-01"}},
    )
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    assert any("600001" in msg and "listing_date" in msg for msg in ledger.issues)
    row = payload_for(tmp_path, ledger, data, short_limit=100)["codes"][0]
    assert row["state"] == "unknown" and row["bucket"] is None


def test_future_listing_date_is_defect_and_unknown(tmp_path):
    data = tmp_path / "data"
    write_bars(data, "600001", ["2026-12-01"])
    ledger_path = write_ledger(
        tmp_path,
        {"600001": {"listing_date": "2099-01-01", "source": "test", "fetched_at": "2026-12-01"}},
    )
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    assert any("未来日期" in msg for msg in ledger.issues)
    row = payload_for(tmp_path, ledger, data, short_limit=100)["codes"][0]
    assert row["state"] == "unknown" and row["bucket"] is None
    assert ld.exit_code(ld.build_payload(ledger, ld.scan_bars(data), as_of=AS_OF)) == 2


def test_known_recent_listing_is_new_listing_partial(tmp_path):
    data = tmp_path / "data"
    write_bars(data, "688827", ["2026-12-04", "2026-12-03", "2026-11-26"])
    ledger_path = write_ledger(
        tmp_path,
        {"688827": {"listing_date": "2026-11-25", "source": "sse_new_listing", "fetched_at": "2026-12-04"}},
    )
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    assert not ledger.issues
    payload = ld.build_payload(ledger, ld.scan_bars(data), as_of=AS_OF, short_limit=100)
    row = payload["codes"][0]
    assert row["state"] == "known"
    assert row["bucket"] == ld.BUCKET_NEW
    assert row["first_bar"] == "2026-11-26" and row["last_bar"] == "2026-12-04"
    assert ld.exit_code(payload) == 0


def test_known_old_listing_is_data_gap(tmp_path):
    data = tmp_path / "data"
    write_bars(data, "000004", ["2026-07-13", "2026-02-06"])
    ledger_path = write_ledger(
        tmp_path,
        {"000004": {"listing_date": "1990-12-01", "source": "szse_delist_list", "fetched_at": "2026-12-07"}},
    )
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    row = payload_for(tmp_path, ledger, data, short_limit=100)["codes"][0]
    assert row["state"] == "known"
    assert row["bucket"] == ld.BUCKET_GAP


def test_null_listing_date_is_explicit_unknown_and_never_judged(tmp_path):
    """记录存在但 listing_date=null：是「明确未知」，绝不能拿首根 K 线当上市日。"""
    data = tmp_path / "data"
    write_bars(data, "000048", ["2026-12-07", "2026-10-20"])
    ledger_path = write_ledger(
        tmp_path,
        {"000048": {"listing_date": None, "source": "pending", "fetched_at": "2026-12-07"}},
    )
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    assert not ledger.issues
    row = payload_for(tmp_path, ledger, data, short_limit=100)["codes"][0]
    assert row["state"] == "unknown"
    assert row["bucket"] is None
    assert "不判断档" in row["reason"]


def test_first_bar_before_listing_is_flagged_not_silently_bucketed(tmp_path):
    data = tmp_path / "data"
    write_bars(data, "600002", ["2026-10-01", "2026-09-01"])
    ledger_path = write_ledger(
        tmp_path,
        {"600002": {"listing_date": "2026-09-15", "source": "test", "fetched_at": "2026-10-02"}},
    )
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    row = payload_for(tmp_path, ledger, data, short_limit=100)["codes"][0]
    assert row["state"] == "known"
    assert row["bucket"] == ld.BUCKET_BAR_BEFORE


def test_bad_code_key_and_non_object_record_are_reported(tmp_path):
    ledger_path = write_ledger(
        tmp_path,
        {"ABC": {"listing_date": "2020-01-01", "source": "x", "fetched_at": "2026-12-01"},
         "600001": "not-a-dict"},
    )
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    assert any("ABC" in msg for msg in ledger.issues)
    assert any("600001" in msg and "不是对象" in msg for msg in ledger.issues)
    assert not ledger.records


def test_missing_source_and_fetched_at_are_required(tmp_path):
    ledger_path = write_ledger(tmp_path, {"600001": {"listing_date": "2020-01-01"}})
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    assert any("缺 source" in msg for msg in ledger.issues)
    assert any("fetched_at" in msg for msg in ledger.issues)
    assert ledger.records["600001"].errors


def test_delisting_before_listing_is_rejected(tmp_path):
    ledger_path = write_ledger(
        tmp_path,
        {"600001": {"listing_date": "2020-01-01", "delisting_date": "2019-01-01",
                    "source": "test", "fetched_at": "2026-12-08"}},
    )
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    assert any("早于 listing_date" in msg for msg in ledger.issues)


def test_csv_bootstrap_from_members_shape(tmp_path):
    csv_path = tmp_path / "members.csv"
    csv_path.write_text(
        "code,name,listing_date,delisting_date,source,note\n"
        "000004,国华退,1990-12-01,2026-07-14,szse_delist_list,x\n"
        "000016,*ST康佳A,1992-03-27,2026-10-23,szse_delist_list,x\n",
        encoding="utf-8",
    )
    ledger = ld.load_csv_ledger(csv_path, as_of=AS_OF)
    assert not ledger.issues
    assert set(ledger.records) == {"000004", "000016"}
    assert ledger.records["000004"].listing_date == date(1990, 12, 1)
    assert ledger.records["000004"].source == "szse_delist_list"
    assert ledger.records["000004"].fetched_at  # 用文件 mtime 兜底
    assert ledger.meta["fetched_at_basis"] == "file_mtime"


def test_scan_bars_handles_newest_first_files(tmp_path):
    data = tmp_path / "data"
    write_bars(data, "688827", ["2026-12-04", "2026-12-03", "2026-11-10"], sub="68")
    span = ld.scan_bars(data)["688827"]
    assert span.rows == 3
    assert span.first == date(2026, 11, 10)
    assert span.last == date(2026, 12, 4)


def test_codes_override_limits_scope(tmp_path):
    data = tmp_path / "data"
    write_bars(data, "600001", ["2026-12-01"])
    write_bars(data, "600003", ["2026-12-01"])
    ledger_path = write_ledger(
        tmp_path,
        {"600001": {"listing_date": "1990-01-01", "source": "t", "fetched_at": "2026-12-01"},
         "600003": {"listing_date": "2026-11-30", "source": "t", "fetched_at": "2026-12-01"}},
    )
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    payload = payload_for(tmp_path, ledger, data, codes=["600003"])
    assert [r["code"] for r in payload["codes"]] == ["600003"]
    assert payload["summary"]["known"] == 1


def test_schema_is_readable_by_oos_validate(tmp_path):
    """同一份台账文件必须能被 oos_validate.load_universe_records 直接消费。"""
    data = tmp_path / "data"
    data.mkdir(parents=True)
    write_ledger(
        data,
        {"600001": {"listing_date": "1995-01-01", "delisting_date": None,
                    "source": "sse_delist_list", "fetched_at": "2026-12-08T01:00:00+08:00"},
         "_meta": {"coverage": {"as_of": "2026-12-08"}}},
    )
    records, blocked = ov.load_universe_records(str(data))
    assert not blocked
    assert records["600001"].listing_date == "1995-01-01"
    assert records["600001"].source == "sse_delist_list"


def test_main_exit_codes(tmp_path, capsys):
    data = tmp_path / "data"
    write_bars(data, "600001", ["2026-12-01"])
    missing = tmp_path / "nope.json"
    rc = ld.main(["--ledger", str(missing), "--data-dir", str(data), "--codes", "600001"])
    assert rc == 2

    good = write_ledger(
        tmp_path,
        {"600001": {"listing_date": "2026-11-28", "source": "t", "fetched_at": "2026-12-01"}},
    )
    rc = ld.main(["--ledger", str(good), "--data-dir", str(data), "--codes", "600001"])
    assert rc == 0


def test_report_marks_unknown_without_bucket(tmp_path):
    data = tmp_path / "data"
    write_bars(data, "600001", ["2026-12-01"])
    ledger = ld.load_json_ledger(tmp_path / "missing.json", as_of=AS_OF)
    payload = ld.build_payload(ledger, ld.scan_bars(data), as_of=AS_OF)
    md = ld.render_markdown(payload)
    assert "unknown" in md
    assert "| 600001 | 1 |" in md


def test_payload_is_json_serializable(tmp_path):
    """--json-out 必须能落盘：date 之类不能漏进 payload。"""
    data = tmp_path / "data"
    write_bars(data, "000004", ["2026-07-13"])
    ledger_path = write_ledger(
        tmp_path,
        {"000004": {"listing_date": "1990-12-01", "source": "t", "fetched_at": "2026-12-07"}},
    )
    ledger = ld.load_json_ledger(ledger_path, as_of=AS_OF)
    payload = ld.build_payload(ledger, ld.scan_bars(data), as_of=AS_OF)
    json.dumps(payload, ensure_ascii=False)
    assert payload["ledger"]["listing_date_range"] == ["1990-12-01", "1990-12-01"]
