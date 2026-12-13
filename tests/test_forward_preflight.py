"""前瞻链预检的口径守门（q-173）。

不碰真实环境：日线扫描用临时 CSV，端口/任务时刻/快照目录全部注入假实现。
覆盖三条验收要求：全绿 rc=0；任一坏 rc=1 且写 alert；休市日豁免。
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import forward_preflight as fp  # noqa: E402


def _tz():
    from datetime import timezone, timedelta
    return timezone(timedelta(hours=8))


def _write_bars(data_dir: Path, last: str, code: str = "000001") -> None:
    sub = data_dir / code[:2]
    sub.mkdir(parents=True, exist_ok=True)
    (sub / f"{code}.csv").write_text(
        "date,open,high,low,close,volume,amount,turnover\n"
        f"{last},10.0,10.2,9.9,10.1,1000,10000,0.5\n",
        encoding="utf-8")


def _env(tmp_path: Path, last: str, as_of: datetime) -> dict:
    """一套「全绿」的注入环境：临时日线、真实快照目录、假端口、假任务时刻、假日历。

    ⑤b 结算日覆盖默认读真实 ``config/trading_calendar.json``（2027 已是 provisional，
    见 q-405）。这里仍给一份 2026–2027 的假日历，把「全绿」用例与真实配置解耦；
    真实日历的行为由 test_settlement_gate_passes_provisional_2027 单独守。
    """
    data = tmp_path / "data"
    _write_bars(data, last)
    snap = data / "reports" / "selections"
    snap.mkdir(parents=True, exist_ok=True)
    pool = tmp_path / "pool.json"
    picks = tmp_path / "picks.json"
    for p in (pool, picks):
        p.write_text("{}", encoding="utf-8")
    calendar = tmp_path / "calendar.json"
    calendar.write_text(
        json.dumps({
            "exchange": "CN_A",
            "sources": {"2026": "test://fake", "2027": "test://fake"},
            "closed_ranges": {"2026": [], "2027": [["01-01", "01-01"]]},
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"data_dir": data, "snapshot_dir": snap, "artifacts": (pool, picks),
            "probe": lambda host, port: True,
            "task_start_fn": lambda: "22:30:00",
            "calendar_path": calendar,
            "as_of": as_of,
            # ⑥ 证据防回填审计：默认用假实现，避免单测去读真实台账
            "audit_fn": lambda: {"id": "⑥", "title": "证据防回填审计", "status": fp.PASS,
                                 "detail": "0 条回放（假实现）", "action": "无需处理"}}


def test_latest_csv_bar_reads_only_tail(tmp_path):
    _write_bars(tmp_path / "data", "2026-12-04")
    bars = fp.latest_csv_bar(tmp_path / "data")
    assert bars["files"] == 1 and bars["unreadable"] == 0
    assert bars["max_date"] == date(2026, 12, 4)
    assert bars["n_at_max"] == 1


def test_parse_task_start_finds_time_by_shape():
    csv = ('"TaskName","Next Run Time","Status","Logon Mode","Start Time"\n'
           '"\\AStock-ForwardLedger-Daily","2026/12/7 22:30:00","Ready","Interactive","22:30:00"\n')
    assert fp.parse_task_start(csv) == "22:30:00"
    assert fp.parse_task_start(csv, task_name="Other") is None


def test_clock_flags_wrong_zone_and_time():
    assert fp.check_clock(8.0, "22:30:00")["status"] == fp.PASS
    assert fp.check_clock(0.0, "22:30:00")["status"] == fp.FAIL
    assert fp.check_clock(8.0, "22:20:00")["status"] == fp.FAIL
    assert fp.check_clock(8.0, None)["status"] == fp.FAIL


def test_writable_reports_missing_dir_instead_of_creating(tmp_path):
    missing = tmp_path / "nope"
    res = fp.check_writable(missing)
    assert res["status"] == fp.FAIL
    assert not missing.exists()          # 不许为了「通过」建空目录


def test_artifacts_flags_stale_inputs(tmp_path):
    import os
    pool = tmp_path / "pool.json"
    pool.write_text("{}", encoding="utf-8")
    base = datetime(2026, 12, 7, 22, 0, tzinfo=_tz())
    os.utime(pool, (base.timestamp(), base.timestamp()))
    now = datetime(2026, 12, 7, 22, 20, tzinfo=_tz())
    fresh = fp.check_artifacts((pool,), now, max_hours=24)
    assert fresh["status"] == fp.PASS
    stale = fp.check_artifacts((pool,), now + timedelta(hours=30), max_hours=24)
    assert stale["status"] == fp.FAIL and "30." in stale["detail"]
    gone = fp.check_artifacts((tmp_path / "none.json",), now)
    assert gone["status"] == fp.FAIL and "不存在" in gone["detail"]


def test_all_green_rc_zero(tmp_path):
    # 2026-12-04 是周五；16:00 后期望最近已收盘交易日 = 12-04
    as_of = datetime(2026, 12, 4, 22, 20, tzinfo=_tz())
    env = _env(tmp_path, "2026-12-04", as_of)
    payload = fp.run_checks(**env)
    assert payload["ok"] is True and payload["rc"] == 0
    # ⑥b 结算日覆盖（q-362）是第六项、⑥ 证据防回填审计（q-399）是第七项，全绿也要一起绿
    assert [i["status"] for i in payload["items"]] == [fp.PASS] * 7
    assert payload["items"][-1]["id"] == "⑥"


def test_any_fail_rc_one_and_alert(tmp_path):
    as_of = datetime(2026, 12, 4, 22, 20, tzinfo=_tz())
    env = _env(tmp_path, "2026-11-20", as_of)     # 数据停在旧日期
    env["probe"] = lambda host, port: port != 8090
    payload = fp.run_checks(**env)
    assert payload["ok"] is False and payload["rc"] == 1
    assert [i["status"] for i in payload["items"]].count(fp.FAIL) == 2

    alert = fp.append_alert(tmp_path / "alerts" / "alerts_202512.log", payload)
    text = alert.read_text(encoding="utf-8")
    assert "forward_preflight FAIL" in text
    assert "数据新鲜度" in text and "8090" in text
    assert "处置" in text
    # 同一天同一组失败项重跑不再追加（否则预检每跑一次就刷一行）
    fp.append_alert(alert, payload)
    assert alert.read_text(encoding="utf-8").count("forward_preflight FAIL") == 1


def test_holiday_is_skipped_not_failed(tmp_path):
    # 2026-12-05 周六：休市，第①项记 SKIP，整体仍可 rc=0
    as_of = datetime(2026, 12, 5, 22, 20, tzinfo=_tz())
    env = _env(tmp_path, "2026-12-04", as_of)
    payload = fp.run_checks(**env)
    statuses = [i["status"] for i in payload["items"]]
    assert statuses[0] == fp.SKIP and "非交易日" in payload["items"][0]["detail"]
    assert payload["ok"] is True and payload["rc"] == 0


def test_audit_chain_item_fail_propagates(tmp_path):
    # ⑥ 历史有污点 → 整体 rc=1，且不带偏处置建议（回填行不许计入 A 级证据）
    as_of = datetime(2026, 12, 4, 22, 20, tzinfo=_tz())
    env = _env(tmp_path, "2026-12-04", as_of)
    env["audit_fn"] = lambda: {"id": "⑥", "title": "证据防回填审计", "status": fp.FAIL,
                               "detail": "2 条回放：可疑 1 条", "action": "按可疑清单核对"}
    payload = fp.run_checks(**env)
    assert payload["ok"] is False and payload["rc"] == 1
    assert payload["items"][-1]["id"] == "⑥" and payload["items"][-1]["status"] == fp.FAIL


def test_settlement_item_flags_provisional_2027_with_real_calendar():
    """真实日历：2026-12-04 + 20 交易日 = 2027-01-04（q-405），PASS 但必须写 provisional。"""
    from datetime import date as _date
    item = fp.check_settlement_coverage(_date(2026, 12, 4))
    assert item["status"] == fp.PASS and item["provisional"] is True
    assert "2027-01-04" in item["detail"] and "provisional" in item["detail"]


def test_render_states_the_two_spec_deviations():
    as_of = datetime(2026, 12, 7, 22, 30, tzinfo=_tz())
    payload = {"as_of": as_of.isoformat(timespec="seconds"), "ok": False, "rc": 1,
               "items": [{"id": "①", "title": "数据新鲜度", "status": fp.FAIL,
                          "detail": "x", "action": "y"}],
               "data_dir": "data", "ports": [8091, 8090],
               "source_note": "验收口径写的是 data/oos，但仓库里该目录不存在；真实快照归档目录是 "
                              "data/reports/selections"}
    text = fp.render(payload)
    assert "FAIL" in text and "data/oos" in text
    assert "22:20" in text and "22:30" in text
    assert "promotion_allowed" not in text and "收益预测" not in text.split("## 结论")[-1]
