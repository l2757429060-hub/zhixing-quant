"""tests/test_forward_precheck.py — 「一条命令跑完五项」的判据（q-322）

`ops/check_forward.py --chain` 把 22:20 复核要问的三件事收进一次调用：
环境五项（判据来自 `scripts/forward_preflight`）+ 台账断更（+ 可选当日快照）。

这里只钉两件最容易搞坏的事：

1. **坏样本不许被当成健康**：台账文件缺失、台账 0 条记录、日历空、
   没有任何非补录快照 —— 一律 UNKNOWN（rc=2），不是 PASS；
2. **五项照跑、退出码取最坏**：台账坏了也要把五项印出来，不能整条命令消失；
   退出码顺序是 FAIL(1) > UNKNOWN(2) > PASS(0)。

不碰真实环境：五项用 `env_items` 注入，端口/schtasks/日线全部不探。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_check_forward_chain_under_test", ROOT / "ops" / "check_forward.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cf = _load()

CST = timezone(timedelta(hours=8))
# 2026-11-30 周一 … 12-04 周五
CAL = [date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3), date(2026, 12, 4)]
AT = datetime(2026, 12, 4, 22, 20, tzinfo=CST)


def _env_items(statuses: list[str] = ["PASS"] * 5) -> list[dict]:
    ids = "①②③④⑤"
    return [{"id": ids[i], "title": f"项{i + 1}", "status": statuses[i], "detail": "stub",
             "action": "无需处理"} for i in range(5)]


def _calendar(tmp_path: Path, days: list[date] = CAL) -> Path:
    path = tmp_path / "cal.csv"
    path.write_text("date,close\n" + "\n".join(f"{d.isoformat()},1" for d in days), encoding="utf-8")
    return path


def _ledger(tmp_path: Path, records: list[dict], name: str = "snaps.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"version": 1, "records": records}), encoding="utf-8")
    return path


def _rec(day: str, backfill: int = 0, rtype: str = "daily_forecast_snapshot") -> dict:
    # q-358：真实前瞻要求 predicted_at 不晚于 trade_date，夹具必须带上当日落盘时刻，
    # 否则"当日 22:30 落盘"的样本会被口径判成补录，绿样本测试变成假红。
    rec = {"record_type": rtype, "trade_date": day, "predicted_at": f"{day}T22:30:00+08:00"}
    if backfill:
        rec["backfill"] = backfill
    return rec


def _full(day: str, n: int = 1) -> dict:
    """带选票的快照记录：--verify 的判据要求非空 + date/code/score/rank 齐全。

    q-578 起 ``verify_snapshot`` 还要求归档自报 ``point_in_time_complete`` 为 True
    （只有 True 才算合格前瞻），绿样本必须带上，否则样本自证「不合格」（不是门禁坏了）。
    """
    return {"record_type": "daily_forecast_snapshot", "trade_date": day, "backfill": 0,
            "predicted_at": f"{day}T22:30:00+08:00",
            "predictions_status": "ok",
            "input_summary": {"point_in_time_complete": True},
            "predictions": {"consensus": [{"rank": i + 1, "code": f"{i + 1:06d}",
                                           "composite_score": 8.0} for i in range(n)]}}


def _chain(ledger: Path, calendar: Path, **kw) -> dict:
    kw.setdefault("env_items", _env_items())
    return cf.run_chain(AT, ledger, calendar, **kw)


def test_green_chain_rc_zero_and_six_items(tmp_path):
    ledger = _ledger(tmp_path, [_rec("2026-12-04")])
    payload = _chain(ledger, _calendar(tmp_path))
    assert payload["ok"] is True and payload["rc"] == 0
    assert len(payload["items"]) == 6                     # 五项 + 台账
    assert payload["env_items"] == 5
    assert payload["items"][-1]["status"] == "PASS"
    assert "PASS（6 项全绿）" in cf.chain_verdict(payload)


def test_missing_ledger_file_is_unknown_not_pass(tmp_path):
    """坏样本 1：台账文件根本不存在。缺文件=没法判，不能记 PASS。"""
    payload = _chain(tmp_path / "none.json", _calendar(tmp_path))
    gate = payload["items"][-1]
    assert gate["status"] == "UNKNOWN" and "NOT_FOUND" in gate["detail"]
    assert payload["rc"] == 2 and payload["ok"] is False
    assert "UNKNOWN" in cf.chain_verdict(payload)


def test_empty_ledger_records_is_unknown(tmp_path):
    """坏样本 2：台账存在但 0 条记录（空数据）。"""
    payload = _chain(_ledger(tmp_path, []), _calendar(tmp_path))
    gate = payload["items"][-1]
    assert gate["status"] == "UNKNOWN" and "0 条记录" in gate["detail"]
    assert payload["rc"] == 2


def test_empty_calendar_is_unknown(tmp_path):
    payload = _chain(_ledger(tmp_path, [_rec("2026-12-04")]), _calendar(tmp_path, []))
    gate = payload["items"][-1]
    assert gate["status"] == "UNKNOWN" and "交易日历" in gate["detail"]
    assert payload["rc"] == 2


def test_only_backfill_snapshots_is_unknown(tmp_path):
    """补录不算新观测：只有 backfill=1 时同样没法判断更。"""
    payload = _chain(_ledger(tmp_path, [_rec("2026-12-04", backfill=1)]), _calendar(tmp_path))
    gate = payload["items"][-1]
    assert gate["status"] == "UNKNOWN" and "非补录" in gate["detail"]
    assert payload["rc"] == 2


def test_mislabelled_snapshot_is_unknown_and_names_the_row(tmp_path):
    """backfill=0 但 predicted_at 晚于 trade_date：不是"没快照"，是标签写错，照样没法判。"""
    payload = _chain(_ledger(tmp_path, [{
        "record_type": "daily_forecast_snapshot", "trade_date": "2026-12-04", "backfill": 0,
        "predicted_at": "2026-12-05T21:53:20+08:00"}]), _calendar(tmp_path))
    gate = payload["items"][-1]
    assert gate["status"] == "UNKNOWN", "错标的行不能被当成健康，更不能当 PASS"
    assert "没有一条真实前瞻快照" in gate["detail"]
    assert "predicted_at='2026-12-05T21:53:20+08:00'" in gate["detail"]
    assert "标签写错" in gate["action"]
    assert payload["rc"] == 2


def test_stale_gap_is_fail_and_fail_beats_unknown(tmp_path):
    """断更 >2 交易日记 FAIL；同时台账缺失（UNKNOWN）时退出码必须取 1。"""
    ledger = _ledger(tmp_path, [_rec("2026-11-30")])
    payload = _chain(ledger, _calendar(tmp_path))
    assert payload["items"][-1]["status"] == "FAIL" and payload["rc"] == 1

    payload2 = cf.run_chain(AT, tmp_path / "none.json", _calendar(tmp_path),
                            env_items=_env_items(["FAIL", "PASS", "PASS", "PASS", "PASS"]))
    assert payload2["rc"] == 1, "FAIL 优先于 UNKNOWN"


def test_env_section_failure_does_not_swallow_ledger(tmp_path):
    """五项预检自己崩了：记 UNKNOWN，但台账照判、命令不抛异常。"""
    def boom(_at):
        raise RuntimeError("import 挂了")

    payload = cf.run_chain(AT, _ledger(tmp_path, [_rec("2026-12-04")]), _calendar(tmp_path),
                           env_provider=boom)
    assert payload["items"][0]["status"] == "UNKNOWN" and "预检没能跑起来" in payload["items"][0]["detail"]
    assert payload["items"][-1]["status"] == "PASS", "台账判定不该因为五项崩了而消失"
    assert payload["rc"] == 2


def test_env_provider_is_called_with_as_of(tmp_path):
    seen = {}

    def provider(at):
        seen["at"] = at
        return _env_items()

    cf.run_chain(AT, _ledger(tmp_path, [_rec("2026-12-04")]), _calendar(tmp_path),
                 env_provider=provider)
    assert seen["at"] == AT, "五项预检必须拿到同一次 as_of，否则两边判的不是同一天"


def test_verify_adds_seventh_item_and_reuses_judgement(tmp_path):
    """--verify 加一项；当日没有非补录快照 → FAIL，退出码 1。"""
    ledger = _ledger(tmp_path, [_rec("2026-12-03")])
    payload = _chain(ledger, _calendar(tmp_path), verify=True)
    assert len(payload["items"]) == 7 and payload["items"][-1]["id"] == "⑦"
    assert payload["items"][-1]["status"] == "FAIL"
    assert payload["rc"] == 1

    good = _ledger(tmp_path, [_full("2026-12-04")], name="good.json")
    payload2 = _chain(good, _calendar(tmp_path), verify=True)
    assert payload2["items"][-1]["status"] == "PASS" and payload2["rc"] == 0


def test_cli_chain_single_command_single_rc(tmp_path, capsys, monkeypatch):
    """一条命令：五项 + 台账，打印一张表、一个退出码。"""
    ledger = _ledger(tmp_path, [_rec("2026-12-04")])
    cal = _calendar(tmp_path)
    monkeypatch.setattr(cf, "env_items_forward_chain", lambda _at: _env_items())
    rc = cf.main(["--chain", "--ledger", str(ledger), "--calendar", str(cal),
                  "--as-of", "2026-12-04"])
    out = capsys.readouterr().out
    assert rc == 0 and "结论：PASS" in out and "判据未改" in out
    assert out.count("PASS") >= 6

    rs = cf.main(["--chain", "--ledger", str(tmp_path / "none.json"), "--calendar", str(cal),
                  "--as-of", "2026-12-04", "--json", str(tmp_path / "chain.json")])
    out2 = capsys.readouterr().out
    assert rs == 2 and "NOT_FOUND" in out2
    blob = json.loads((tmp_path / "chain.json").read_text(encoding="utf-8"))
    assert blob["rc"] == 2 and blob["items"][-1]["status"] == "UNKNOWN"


def test_plain_mode_still_unchanged(tmp_path, capsys):
    """不带 --chain 时就是 q-094/q-142 的老行为，一个字节都不许变。"""
    cal = _calendar(tmp_path)
    ledger = _ledger(tmp_path, [_rec("2026-12-04")])
    assert cf.main(["--ledger", str(ledger), "--calendar", str(cal),
                    "--as-of", "2026-12-04"]) == 0
    assert "断更 0 个交易日" in capsys.readouterr().out
    old = _ledger(tmp_path, [_rec("2026-11-30")], name="old.json")
    assert cf.main(["--ledger", str(old), "--calendar", str(cal),
                    "--as-of", "2026-12-07"]) == 1
    assert "缺的交易日" in capsys.readouterr().out


def test_as_of_plain_date_gets_local_tz():
    at = cf._as_of_datetime("2026-12-07")
    assert at.tzinfo is not None and at.hour == 0 and at.date() == date(2026, 12, 7)
    zoned = cf._as_of_datetime("2026-12-07T22:20:00+08:00")
    assert zoned.utcoffset() == timedelta(hours=8)


# ── q-362：结算日覆盖哨兵接进前瞻预检（⑤b） ─────────────────────────────────
def _fp():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "scripts_forward_preflight_under_test", ROOT / "scripts" / "forward_preflight.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_settlement_gate_flags_unregistered_year():
    """2027-12-15 建仓 + 20 交易日结算落到 2028（没登记）：预检必须红并点名缺哪一年。"""
    item = _fp().check_settlement_coverage(date(2027, 12, 15), 20)
    assert item["id"] == "⑤b"
    assert item["status"] == "FAIL"
    assert "2028" in item["detail"] and "超出交易日历覆盖" in item["detail"]


def test_settlement_gate_passes_provisional_2027():
    """2026-12-04 + 20 交易日 = 2027-01-04（q-405）：PASS，但必须带 provisional 标记。"""
    item = _fp().check_settlement_coverage(date(2026, 12, 4), 20)
    assert item["status"] == "PASS"
    assert item["provisional"] is True
    assert "2027-01-04" in item["detail"] and "provisional" in item["detail"]
    assert "整年替换" in item["action"]


def test_settlement_gate_passes_inside_covered_year():
    """2026-11-20 建仓 + 20 交易日结算仍在 2026：不许误杀。"""
    item = _fp().check_settlement_coverage(date(2026, 11, 20), 20)
    assert item["status"] == "PASS"
    assert "2026-12-18" in item["detail"]


def test_settlement_gate_marks_unreadable_calendar_as_fail(tmp_path):
    item = _fp().check_settlement_coverage(date(2026, 11, 20), 20,
                                           calendar_path=tmp_path / "missing.json")
    assert item["status"] == "FAIL" and "交易日历读不了" in item["detail"]

