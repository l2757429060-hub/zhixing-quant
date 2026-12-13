"""tests/test_base_price_anomaly.py — 基准价巡检的口径钉子（q-614）

验收（抄队列，不放宽）：缺价 / 非正价 / 相邻两日跳变>20% 三类都要**逐票报警**，
脏价不许静默通过。本文件把每一条检查都做成可重复的断言，并且钉住三个容易糊弄的点：

    ① 缺价记 WARN（如实声明的 null 不是脏价），但必须逐票列出，不许汇总成一行；
    ② `close=0` / 负价 / 字符串价一律 FAIL —— 0 会被下游当合法价算出假收益；
    ③ 跳变判据是**严格大于** 20%，正好 20% 不报（边界钉住，改阈值必须有人看见）。

真实 `data/forward/` 不碰：全部走 tmp_path 合成文件。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "base_price_anomaly", ROOT / "scripts" / "base_price_anomaly.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bpa = _load()


def _row(code: str, close, prev, ts: str | None = "20261207155500", name: str = "票") -> dict:
    row = {"code": code, "name": name, "close": close, "prev_close": prev}
    if ts is not None:
        row["quote_ts"] = ts
    return row


def _payload(day: str = "2026-12-07", rows: list[dict] | None = None, **override) -> dict:
    rows = list(rows or [])
    priced = sum(1 for r in rows if isinstance(r.get("close"), (int, float)))
    payload = {
        "trade_date": day,
        "collected_at": f"{day}T15:52:34+08:00",
        "source": "tencent:test",
        "universe_codes": len(rows),
        "priced_codes": priced,
        "missing_codes": [str(r.get("code")) for r in rows if r.get("close") is None],
        "rows": rows,
    }
    payload.update(override)
    return payload


def _write(directory: Path, day: str, payload: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"price_baseline_{day.replace('-', '')}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _kinds(alerts: list[dict], severity: str | None = None) -> list[str]:
    return [a["kind"] for a in alerts if severity is None or a["severity"] == severity]


# --- ① 干净文件：零报警 -------------------------------------------------------

def test_clean_file_has_no_alerts():
    payload = _payload(rows=[_row("000001", 12.18, 12.19), _row("000002", 8.0, 7.9)])
    assert bpa.audit_file(payload, name_date="2026-12-07") == []


# --- ② 缺价 / 非正价 ---------------------------------------------------------

def test_null_close_is_warn_and_listed_per_stock():
    """缺价是如实声明的 null：不算脏价，但必须逐票报警（T+0 对账那票会失败）。"""
    payload = _payload(rows=[_row("000001", 12.18, 12.19),
                             _row("000002", None, 9.9, name="停牌票"),
                             _row("000003", None, 8.8, name="另一只停牌")])
    alerts = bpa.audit_file(payload, name_date="2026-12-07")
    assert _kinds(alerts, bpa.WARN).count("MISSING_PRICE") == 2, "缺价要逐票，不是一行汇总"
    assert _kinds(alerts, bpa.FAIL) == []
    assert {a["code"] for a in alerts} == {"000002", "000003"}


def test_zero_close_is_fail_not_missing():
    """落 0 是脏价（预置口径要求 null）：必须 FAIL，不能当缺价放过。"""
    payload = _payload(rows=[_row("000001", 0.0, 9.9)])
    alerts = bpa.audit_file(payload, name_date="2026-12-07")
    assert "NON_POSITIVE" in _kinds(alerts, bpa.FAIL)
    assert "MISSING_PRICE" not in _kinds(alerts)
    assert "JUMP_INTRADAY" not in _kinds(alerts), "0 价只报根因，不再叠一条 -100% 的假跳变"


def test_negative_prev_close_is_fail():
    payload = _payload(rows=[_row("000001", 12.0, -1.0)])
    kinds = _kinds(bpa.audit_file(payload, name_date="2026-12-07"), bpa.FAIL)
    assert "NON_POSITIVE" in kinds
    assert "JUMP_INTRADAY" not in kinds, "prev_close 非正时不该再算跳变（会除零/出假百分比）"


def test_string_price_is_non_numeric():
    payload = _payload(rows=[_row("000001", "3.86", 3.9)])
    kinds = _kinds(bpa.audit_file(payload, name_date="2026-12-07"), bpa.FAIL)
    assert "NON_NUMERIC" in kinds
    assert "JUMP_INTRADAY" not in kinds


def test_absent_key_is_field_absent():
    row = {"code": "000001", "name": "票", "close": 3.86, "quote_ts": "20261207155500"}
    payload = _payload(rows=[row])
    kinds = _kinds(bpa.audit_file(payload, name_date="2026-12-07"), bpa.FAIL)
    assert "FIELD_ABSENT" in kinds, "null 也要显式写键，键消失就是契约不符"


# --- ③ 跳变：严格大于 20% -----------------------------------------------------

def test_jump_threshold_is_strictly_greater_than_20pct():
    at_limit = _payload(rows=[_row("000001", 12.0, 10.0)])        # 正好 +20%
    over = _payload(rows=[_row("000002", 12.01, 10.0)])           # +20.1%
    down = _payload(rows=[_row("000003", 7.9, 10.0)])             # -21%
    assert "JUMP_INTRADAY" not in _kinds(bpa.audit_file(at_limit, name_date="2026-12-07"))
    assert "JUMP_INTRADAY" in _kinds(bpa.audit_file(over, name_date="2026-12-07"), bpa.FAIL)
    alerts = bpa.audit_file(down, name_date="2026-12-07")
    assert alerts[0]["kind"] == "JUMP_INTRADAY" and alerts[0]["pct"] < -0.2


def test_jump_limit_is_configurable():
    payload = _payload(rows=[_row("000001", 11.0, 10.0)])         # +10%
    assert "JUMP_INTRADAY" not in _kinds(bpa.audit_file(payload, name_date="2026-12-07"))
    assert "JUMP_INTRADAY" in _kinds(
        bpa.audit_file(payload, name_date="2026-12-07", jump_limit=0.05))


def test_stale_quote_is_fail():
    payload = _payload(rows=[_row("000001", 12.18, 12.19, ts="20261206150000")])
    assert "STALE_QUOTE" in _kinds(bpa.audit_file(payload, name_date="2026-12-07"), bpa.FAIL)


def test_missing_quote_ts_is_warn():
    payload = _payload(rows=[_row("000001", 12.18, 12.19, ts=None)])
    alerts = bpa.audit_file(payload, name_date="2026-12-07")
    assert _kinds(alerts, bpa.WARN) == ["TS_ABSENT"] and _kinds(alerts, bpa.FAIL) == []


# --- 文件自洽：表头 / 重复 / 日期 ---------------------------------------------

def test_header_priced_codes_mismatch_is_fail():
    payload = _payload(rows=[_row("000001", 12.18, 12.19)], priced_codes=2)
    assert "HEADER_MISMATCH" in _kinds(bpa.audit_file(payload, name_date="2026-12-07"), bpa.FAIL)


def test_header_missing_codes_mismatch_is_fail():
    payload = _payload(rows=[_row("000001", None, 12.19)], missing_codes=[])
    assert "HEADER_MISMATCH" in _kinds(bpa.audit_file(payload, name_date="2026-12-07"), bpa.FAIL)


def test_dup_code_is_fail():
    payload = _payload(rows=[_row("000001", 12.18, 12.19), _row("000001", 12.2, 12.19)])
    assert "DUP_CODE" in _kinds(bpa.audit_file(payload, name_date="2026-12-07"), bpa.FAIL)


def test_date_mismatch_between_filename_and_trade_date():
    payload = _payload(day="2026-12-08", rows=[_row("000001", 12.18, 12.19)])
    warnings = bpa.audit_file(payload, name_date="2026-12-07")
    assert "DATE_MISMATCH" in _kinds(warnings, bpa.FAIL)


# --- 跨日：跳变 / 漂移 / 掉票 -------------------------------------------------

def test_cross_day_jump_is_fail():
    prev = _payload(day="2026-12-04", rows=[_row("000001", 10.0, 9.8)])
    cur = _payload(day="2026-12-07", rows=[_row("000001", 13.0, 10.0)])
    alerts = bpa.audit_cross_day(prev, cur)
    assert [a["kind"] for a in alerts if a["severity"] == bpa.FAIL] == ["JUMP_CROSS_DAY"]
    assert alerts[0]["pct"] > 0.2


def test_cross_day_prev_close_drift_is_warn():
    prev = _payload(day="2026-12-04", rows=[_row("000001", 10.0, 9.8)])
    cur = _payload(day="2026-12-07", rows=[_row("000001", 10.02, 10.05)])
    alerts = bpa.audit_cross_day(prev, cur)
    assert [a["kind"] for a in alerts if a["severity"] == bpa.WARN] == ["PREV_CLOSE_DRIFT"]
    assert [a["kind"] for a in alerts if a["severity"] == bpa.FAIL] == []


def test_cross_day_dropped_code_is_warn():
    prev = _payload(day="2026-12-04", rows=[_row("000001", 10.0, 9.8), _row("000002", 5.0, 5.1)])
    cur = _payload(day="2026-12-07", rows=[_row("000001", 10.0, 10.0)])
    alerts = bpa.audit_cross_day(prev, cur)
    assert [(a["kind"], a["code"]) for a in alerts] == [("CODE_DROPPED", "000002")]


# --- CLI：退出码与「跨日没得比」如实说明 ---------------------------------------

def test_main_rc2_when_directory_has_no_baseline(tmp_path):
    assert bpa.main(["--dir", str(tmp_path / "empty")]) == 2


def test_main_rc2_when_json_unreadable(tmp_path):
    (tmp_path / "price_baseline_20261207.json").write_text("{oops", encoding="utf-8")
    assert bpa.main(["--dir", str(tmp_path), "--json"]) == 2


def test_main_single_day_clean_reports_cross_day_not_run(tmp_path, capsys):
    _write(tmp_path, "2026-12-07", _payload(rows=[_row("000001", 12.18, 12.19)]))
    assert bpa.main(["--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "跨日检查 未执行" in out and "PASS" in out


def test_main_all_two_days_flags_cross_day_jump(tmp_path, capsys):
    _write(tmp_path, "2026-12-04", _payload(day="2026-12-04", rows=[_row("000001", 10.0, 9.8)]))
    _write(tmp_path, "2026-12-07", _payload(day="2026-12-07", rows=[_row("000001", 13.0, 10.0)]))
    assert bpa.main(["--dir", str(tmp_path), "--all"]) == 1
    assert "JUMP_CROSS_DAY" in capsys.readouterr().out


def test_main_json_is_parseable_and_counts(tmp_path, capsys):
    _write(tmp_path, "2026-12-07", _payload(rows=[_row("000001", 0.0, 9.9),
                                                  _row("000002", None, 8.8)]))
    assert bpa.main(["--dir", str(tmp_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False and payload["fail"] >= 1 and payload["warn"] >= 1
    assert {a["kind"] for a in payload["alerts"]} >= {"NON_POSITIVE", "MISSING_PRICE"}


def test_main_date_filter_picks_one_file(tmp_path, capsys):
    _write(tmp_path, "2026-12-04",
           _payload(day="2026-12-04", rows=[_row("000001", 10.0, 9.8, ts="20261204150000")]))
    _write(tmp_path, "2026-12-07", _payload(day="2026-12-07", rows=[_row("000002", 5.0, 5.1)]))
    assert bpa.main(["--dir", str(tmp_path), "--date", "2026-12-04"]) == 0
    out = capsys.readouterr().out
    assert "price_baseline_20261204.json" in out and "20261207" not in out


def test_file_date_parsing():
    assert bpa.file_date(Path("price_baseline_20261207.json")) == "2026-12-07"
    assert bpa.file_date(Path("price_baseline_2026-12-07.json")) is None
    assert bpa.file_date(Path("price_baseline_20261332.json")) is None
