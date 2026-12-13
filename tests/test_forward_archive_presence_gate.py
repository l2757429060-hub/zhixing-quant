"""tests/test_forward_archive_presence_gate.py — q-573 当日归档在位核对器

四个假目录覆盖验收要求的四种形态：齐备 / 坏 JSON / 日期不符 / 空目录；
另钉：期望交易日回推（周末、一天中的时刻）、非生产归档、最新归档字段坏时不回退、
名字不符但 payload 自称当日的提示、一行输出与 rc 口径、与真实
``pipeline.forward_ledger.scan_source_archives`` 的生产集合等价。
"""
from __future__ import annotations

import json

import pytest

import scripts.forward_archive_presence_gate as gate


def _write(dirpath, payload=None, *, raw=None):
    dirpath.mkdir(parents=True, exist_ok=True)
    text = raw if raw is not None else json.dumps(payload, ensure_ascii=False)
    (dirpath / "selection.json").write_text(text, encoding="utf-8")
    return dirpath


def _payload(signal_date="2026-12-07", pit=True, consensus=2, guards_skipped=False, synthetic=False):
    return {
        "timestamp": "2026-12-07_204049_064526",
        "evaluation_metadata": {"signal_date": signal_date, "point_in_time_complete": pit,
                                **({"synthetic": True} if synthetic else {})},
        "stats": {"guards_skipped": guards_skipped},
        "consensus": [{"code": f"00000{i}"} for i in range(consensus)],
    }


# ---------------------------------------------------------------- 期望交易日
def test_expected_day_is_as_of_when_it_is_a_trading_day():
    from datetime import date
    assert gate.expected_trading_day(date(2026, 12, 7)) == date(2026, 12, 7)


def test_expected_day_rolls_back_over_weekend():
    from datetime import date
    assert gate.expected_trading_day(date(2026, 12, 5)) == date(2026, 12, 4)  # 周六
    assert gate.expected_trading_day(date(2026, 12, 6)) == date(2026, 12, 4)  # 周日


def test_as_of_time_of_day_does_not_roll_back(tmp_path, capsys):
    """15:xx 预演不能退回上一交易日（那是 latest_completed_trading_day 的坑）。"""
    good = _write(tmp_path / "2026-12-07_204049_064526", _payload())
    assert good.is_dir()
    rc = gate.main(["--as-of", "2026-12-07T15:06:00+08:00", "--selections-dir", str(tmp_path)])
    assert rc == 0
    assert "PASS 2026-12-07" in capsys.readouterr().out


def test_default_as_of_uses_shanghai_clock():
    """默认日期必须跟 forward_ledger_daily 同一时钟（上海），不能吃本机时区。"""
    assert gate.shanghai_now is not None
    assert gate.parse_as_of(None) == gate.shanghai_now().date()


def test_tz_aware_as_of_is_converted_to_shanghai():
    """UTC 20:00 已是上海次日 04:00；按 UTC 取日期会整整差一天。"""
    assert gate.parse_as_of("2026-12-06T20:00:00+00:00").isoformat() == "2026-12-07"


# ---------------------------------------------------------------- 四种假目录
def test_complete_archive_passes_one_line(tmp_path, capsys):
    _write(tmp_path / "2026-12-07_204049_064526", _payload())
    assert gate.main(["--as-of", "2026-12-07", "--selections-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out.strip()
    assert out.count("\n") == 0, "默认输出必须只有一行"
    assert out.startswith("PASS 2026-12-07")
    assert "consensus=2" in out


def test_bad_json_dir_is_rc1(tmp_path, capsys):
    _write(tmp_path / "2026-12-07_210000_000001", raw="{not json")
    assert gate.main(["--as-of", "2026-12-07", "--selections-dir", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("BAD 2026-12-07")
    assert "archive_not_found" in out


def test_date_mismatch_dir_is_rc1(tmp_path):
    _write(tmp_path / "2026-12-07_220000_000002", _payload(signal_date="2026-12-04"))
    result = gate.check(tmp_path, gate.parse_as_of("2026-12-07"))
    assert result["status"] == "BAD"
    assert result["rc"] == 1
    assert any("signal_date" in p for p in result["rows"][0]["problems"])


def test_empty_dir_is_rc1(tmp_path):
    (tmp_path / "2026-12-07_223000_000003").mkdir()
    result = gate.check(tmp_path, gate.parse_as_of("2026-12-07"))
    assert result["status"] == "BAD"
    assert result["rc"] == 1
    assert result["rows"][0]["error"] == "missing_selection_json"


def test_no_dir_at_all_is_missing_rc2(tmp_path, capsys):
    _write(tmp_path / "2026-12-04_204049_064526", _payload(signal_date="2026-12-04"))
    assert gate.main(["--as-of", "2026-12-07", "--selections-dir", str(tmp_path)]) == 2
    out = capsys.readouterr().out.strip()
    assert out.startswith("MISSING 2026-12-07")
    assert "archive_not_found" in out


def test_absent_selections_root_is_rc2(tmp_path, capsys):
    assert gate.main(["--as-of", "2026-12-07",
                      "--selections-dir", str(tmp_path / "nope")]) == 2
    assert "MISSING" in capsys.readouterr().out


# ---------------------------------------------------------------- 生产口径与选取
def test_fixture_archive_is_not_usable(tmp_path):
    _write(tmp_path / "2026-12-07_195800_000001", _payload(guards_skipped=True))
    result = gate.check(tmp_path, gate.parse_as_of("2026-12-07"))
    assert result["status"] == "BAD"
    assert result["rows"][0]["skip_reason"] == "guards_skipped"


def test_later_fixture_does_not_shadow_earlier_production(tmp_path):
    good = _write(tmp_path / "2026-12-07_204049_064526", _payload())
    _write(tmp_path / "2026-12-07_215853_000002", _payload(guards_skipped=True))
    result = gate.check(tmp_path, gate.parse_as_of("2026-12-07"))
    assert result["status"] == "PASS"
    assert result["chosen"] == good.name


def test_latest_bad_field_archive_is_not_skipped_over(tmp_path):
    """forward 取最新生产归档；它字段坏时不会回退到更早的好的那条。"""
    _write(tmp_path / "2026-12-07_204049_064526", _payload())
    late = _write(tmp_path / "2026-12-07_215853_000002", _payload(pit=False))
    result = gate.check(tmp_path, gate.parse_as_of("2026-12-07"))
    assert result["status"] == "BAD"
    assert result["chosen"] == late.name
    assert any("更早的生产归档字段齐全" in n for n in result["notes"])


def test_consensus_not_a_list_is_bad(tmp_path):
    bad = _payload()
    bad["consensus"] = {"code": "000001"}
    _write(tmp_path / "2026-12-07_210000_000001", bad)
    result = gate.check(tmp_path, gate.parse_as_of("2026-12-07"))
    assert result["status"] == "BAD"
    assert any("consensus" in p for p in result["rows"][0]["problems"])


def test_misnamed_dir_only_hints_and_does_not_lift_missing(tmp_path):
    """目录名不是期望日、payload 却自称期望日：forward 按目录名扫描不会用。"""
    _write(tmp_path / "2026-12-06_235500_000001", _payload(signal_date="2026-12-07"))
    result = gate.check(tmp_path, gate.parse_as_of("2026-12-07"))
    assert result["status"] == "MISSING"
    assert result["rc"] == 2
    assert any("目录名不是当日" in n for n in result["notes"])


# ---------------------------------------------------------------- 输出与参数
def test_json_output_shape(tmp_path, capsys):
    _write(tmp_path / "2026-12-07_204049_064526", _payload())
    assert gate.main(["--as-of", "2026-12-07", "--selections-dir", str(tmp_path),
                      "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["status"] == "PASS"
    assert doc["expected"] == "2026-12-07"
    assert doc["chosen_fields"]["consensus_count"] == 2


def test_verbose_lists_dirs_and_next_command(tmp_path, capsys):
    _write(tmp_path / "2026-12-07_210000_000001", raw="{not json")
    assert gate.main(["--as-of", "2026-12-07", "--selections-dir", str(tmp_path),
                      "--verbose"]) == 1
    out = capsys.readouterr().out
    assert "2026-12-07_210000_000001" in out
    assert "daily_pipeline.bat" in out
    assert "只核对不生成" in out


def test_bad_as_of_is_rc2(capsys):
    assert gate.main(["--as-of", "not-a-date"]) == 2
    assert "BAD_ARG" in capsys.readouterr().out


# ---------------------------------------------------------------- 与真实实现等价
def test_production_set_matches_forward_ledger(tmp_path):
    _write(tmp_path / "2026-12-07_204049_064526", _payload())
    _write(tmp_path / "2026-12-07_210000_000001", raw="{not json")
    _write(tmp_path / "2026-12-07_215853_000002", _payload(guards_skipped=True))

    from pipeline.forward_ledger import scan_source_archives

    production, skipped = scan_source_archives(tmp_path, "2026-12-07")
    my = gate.check(tmp_path, gate.parse_as_of("2026-12-07"))
    assert {p.name for p in production} == {r["dir"] for r in my["rows"] if r["production_usable"]}
    assert {name for name, _ in skipped} == {r["dir"] for r in my["rows"] if r["skip_reason"]}
