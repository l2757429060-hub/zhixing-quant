"""tests/test_forward_continuity.py — forward 台账逐日连续性核验（q-130）

守四件事：
1. 三种坏输入各算各的：缺日（没记录）/ 空预测（有记录但没出票）/ 补录（backfill≠0）；
2. 补录标记写着 0、但 `predicted_at` 晚于 trade_date 的「标签异常」不算有效——
   A 级证据只认 forward_eligible，粗看 backfill 字段会凭空多算一天；
3. 只有连续 ≥2 **交易日** 才报警：单个缺日、周末隔断都不报；
4. 写盘按签名去重：同一段断更反复跑只写一次告警与一行报告。

全部走 tmp 台账 / tmp 告警目录，不读真实台账（多路 tick 同时在改它）。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("forward_continuity_under_test",
                                               ROOT / "scripts" / "forward_continuity.py")
fc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fc)

D1, D2, D3 = "2026-12-07", "2026-12-08", "2026-12-09"


def _rec(day: str, *, backfill: int = 0, predicted_at: str | None = None,
         consensus: int = 2, status: str = "ok") -> dict:
    return {
        "trade_date": day,
        "predicted_at": predicted_at or f"{day}T22:30:05+08:00",
        "backfill": backfill,
        "predictions_status": status,
        "predictions": {
            "consensus": [{"rank": i + 1, "code": f"00000{i}"} for i in range(consensus)],
            "matched": [],
        },
        "data_cutoff": {"archive_generated_at": f"{day}T21:58:00+08:00"},
    }


def _scan(records: list[dict], start: str, end: str, min_gap: int = 2) -> dict:
    return fc.scan(records, start=start, end=end, min_gap=min_gap)


def test_normal_three_days_are_all_valid():
    """正常三日：逐日有效、无缺口、rc=0。"""
    out = _scan([_rec(D1), _rec(D2), _rec(D3)], D1, D3)
    assert out["state"] == "OK" and out["rc"] == 0
    assert out["counts"] == {"valid": 3, "missing": 0, "empty": 0, "backfill": 0, "mislabelled": 0}
    assert [d["state"] for d in out["days"]] == ["valid"] * 3


def test_missing_day_is_counted_but_single_day_does_not_alert():
    """缺一天：缺日=1，但没到 ≥2 交易日，只计数不报警。"""
    out = _scan([_rec(D1), _rec(D3)], D1, D3)
    assert out["counts"]["missing"] == 1 and out["counts"]["valid"] == 2
    assert out["state"] == "OK" and out["rc"] == 0 and out["longest_run"] == 1


def test_two_consecutive_missing_days_alert():
    """连续两日缺记录：断更 2 交易日 → ALERT（rc=1），并给出区间。"""
    out = _scan([_rec(D1)], D1, D3)
    assert out["state"] == "ALERT" and out["rc"] == 1
    assert out["counts"]["missing"] == 2
    gap = out["gaps"][0]
    assert gap["trading_days"] == 2 and (gap["start"], gap["end"]) == (D2, D3)
    assert gap["signature"] == f"gap:{D2}~{D3}"


def test_empty_predictions_counted_separately():
    """空预测：有记录、但 consensus/matched 都空（跑了等于没跑）。"""
    out = _scan([_rec(D1, consensus=0), _rec(D2), _rec(D3)], D1, D3)
    assert out["counts"]["empty"] == 1 and out["counts"]["valid"] == 2
    assert out["days"][0]["state"] == "empty"
    # status≠ok 也是空：管线自己都说没出票，不能算有效
    assert fc.classify_day([_rec(D1, consensus=0, status="no_candidates")]) == "empty"


def test_backfill_only_day_is_not_valid():
    """只有补录的日子：既不是有效日，也不能被当成缺日。"""
    out = _scan([_rec(D1), _rec(D2, backfill=1), _rec(D3)], D1, D3)
    assert out["counts"]["backfill"] == 1 and out["counts"]["missing"] == 0
    assert out["state"] == "OK" and out["rc"] == 0, "单日补录不构成断更，但也不能算有效"


def test_mislabelled_backfill_zero_is_not_valid():
    """backfill=0 但 predicted_at 晚于 trade_date：标签异常，不能算 A 级证据。"""
    bad = _rec(D1, backfill=0, predicted_at=f"{D2}T21:53:20+08:00")
    out = _scan([bad, _rec(D2)], D1, D2)
    assert out["counts"]["mislabelled"] == 1 and out["counts"]["valid"] == 1
    assert out["days"][0]["state"] == "mislabelled"


def test_empty_wins_over_backfill_on_same_day():
    """同一天既有补录又空预测：先记「空预测」——管线没出票比事后补写更严重。"""
    assert fc.classify_day([_rec(D1, backfill=1, consensus=0)]) == "empty"


def test_days_before_inception_are_not_missing():
    """台账还没开张的日子不算缺日：否则第一次跑就报「上线前十年断更」。"""
    out = _scan([_rec(D2), _rec(D3)], None, D3)
    assert out["window"][0] == D2 and out["counts"]["missing"] == 0
    assert out["inception"] == D2


def test_weekend_does_not_break_continuity():
    """12-04（五）→12-07（一）之间只有周末：不是断更。"""
    out = _scan([_rec("2026-12-04"), _rec(D1)], "2026-12-04", D1)
    assert out["counts"]["valid"] == 2 and out["counts"]["missing"] == 0
    assert out["state"] == "OK"


def test_no_records_is_no_baseline():
    """空台账判 NO_BASELINE（rc=2），不冒充「健康」，也不报警。"""
    out = fc.scan([], start=D1, end=D3)
    assert out["state"] == "NO_BASELINE" and out["rc"] == 2 and out["gaps"] == []


def test_write_alerts_is_idempotent(tmp_path):
    """同一段断更写两次：告警块与报告行各只有一份。"""
    out = _scan([_rec(D1)], D1, D3)
    alerts, report = tmp_path / "alerts", tmp_path / "continuity.md"
    now = datetime.fromisoformat(f"{D3}T23:10:00")
    first = fc.write_alerts(out, alerts_dir=alerts, report_path=report, now=now)
    second = fc.write_alerts(out, alerts_dir=alerts, report_path=report, now=now)
    assert first == [f"gap:{D2}~{D3}"] and second == []
    text = (alerts / "alerts_202612.log").read_text(encoding="utf-8")
    assert text.count(f"gap:{D2}~{D3}") == 1
    assert "forward ledger 断更" in text and "缺日=2" in text
    report_text = report.read_text(encoding="utf-8")
    assert report_text.count(f"gap:{D2}~{D3}") == 1
    assert report_text.startswith("# forward ledger 连续性核验")


def test_write_alerts_skips_healthy_result(tmp_path):
    """健康窗口不写任何文件。"""
    out = _scan([_rec(D1), _rec(D2), _rec(D3)], D1, D3)
    assert fc.write_alerts(out, alerts_dir=tmp_path / "a", report_path=tmp_path / "r.md",
                           now=datetime.now()) == []
    assert not (tmp_path / "r.md").exists()


def test_cli_write_alerts_once(tmp_path):
    """命令行 --write：第一次 rc=1 并落盘，第二次同一签名不重复写。"""
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"version": 1, "records": [_rec(D1)]}, ensure_ascii=False),
                      encoding="utf-8")
    alerts, report = tmp_path / "alerts", tmp_path / "continuity.md"
    argv = ["--ledger", str(ledger), "--start", D1, "--end", D3, "--write",
            "--alerts-dir", str(alerts), "--report", str(report), "--json"]
    assert fc.main(argv) == 1
    assert (alerts / "alerts_202612.log").exists() and report.exists()
    assert fc.main(argv) == 1, "第二次仍报 ALERT（事实没变），但不再重复写盘"
    assert (alerts / "alerts_202612.log").read_text(encoding="utf-8").count("gap:") == 1


def test_cli_missing_ledger_exits_2(tmp_path):
    """台账读不到：rc=2（判不了），不抛异常、不写告警。"""
    assert fc.main(["--ledger", str(tmp_path / "nope.json"), "--start", D1, "--end", D3]) == 2
