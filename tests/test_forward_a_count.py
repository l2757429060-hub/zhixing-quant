"""tests/test_forward_a_count.py — A 级证据计数看板（q-720）

守六件事：
1. 空账 / 账本文件不存在：返回 0 条、rc=0、不崩；
2. backfill=0 的原始条数与真正 A 级（forward_eligible）条数分开算——
   `predicted_at` 晚于 trade_date 的「标签异常」不算 A 级；
3. 同一天重复 snapshot 不虚增有效交易日，但单列重复日；
4. 断档日逐交易日扫描：周末不算断档，缺口日给出原因（缺失/补录/标签异常/空预测）；
5. `predicted_at` 覆盖率与带时区条数如实统计；
6. 6 个月目标按首条 A 级日 +183 日历日、取首个交易日；未开张只给投影。

全部走 tmp 台账，不读真实台账（多路 tick 同时在改它）。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("forward_a_count_under_test",
                                               ROOT / "scripts" / "forward_a_count.py")
fac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fac)

D1, D2, D3 = "2026-12-04", "2026-12-07", "2026-12-08"  # 五、一、二；D1~D2 跨周末
AS_OF = datetime.fromisoformat("2026-12-09T23:00:00+08:00")


def _rec(day: str, *, backfill: int = 0, predicted_at: str | None = None,
         consensus: int = 2, status: str = "ok") -> dict:
    return {
        "trade_date": day,
        "predicted_at": predicted_at if predicted_at is not None else f"{day}T22:30:05+08:00",
        "backfill": backfill,
        "predictions_status": status,
        "predictions": {
            "consensus": [{"rank": i + 1, "code": f"00000{i}"} for i in range(consensus)],
            "matched": [],
        },
        "data_cutoff": {"archive_generated_at": f"{day}T21:58:00+08:00"},
    }


def _sum(records, **kwargs) -> dict:
    return fac.summarize(records, as_of=kwargs.pop("as_of", AS_OF), **kwargs)


def test_empty_ledger_returns_zero_and_rc0():
    """空账：0 条、rc=0、无断档、无目标起点。"""
    out = _sum([])
    assert out["state"] == "EMPTY" and out["rc"] == 0
    assert out["counts"]["records"] == 0 and out["counts"]["a_records"] == 0
    assert out["ledger_window"] is None and out["gaps"] == []
    assert out["first_trade_date"] is None and out["target"]["established"] is False


def test_missing_ledger_file_is_empty(tmp_path):
    """账本文件不存在按空账处理，不抛异常。"""
    assert fac.load_records(tmp_path / "nope.json") == []


def test_three_valid_days_are_counted():
    """三个连续有效交易日：A 级 3 条 / 3 个有效日 / 无断档。"""
    out = _sum([_rec(D1), _rec(D2), _rec(D3)],
               as_of=datetime.fromisoformat("2026-12-08T23:00:00+08:00"))
    assert out["state"] == "OK" and out["rc"] == 0
    assert out["counts"]["a_records"] == 3 and out["counts"]["a_days"] == 3
    assert out["counts"]["backfill0"] == 3 and out["gaps"] == []
    assert out["first_trade_date"] == D1 and out["first_a_trade_date"] == D1


def test_duplicate_snapshot_does_not_inflate_days():
    """同一天两条 eligible 快照：记录数算 2，但有效交易日仍只 1 天。"""
    out = _sum([_rec(D1), _rec(D1, predicted_at=f"{D1}T23:10:00+08:00"), _rec(D2)],
               as_of=datetime.fromisoformat("2026-12-07T23:00:00+08:00"))
    assert out["counts"]["records"] == 3 and out["counts"]["a_records"] == 3
    assert out["counts"]["a_days"] == 2
    assert out["duplicate_days"] == [{"date": D1, "records": 2}]
    assert out["gaps"] == []


def test_backfill_row_is_not_a_level():
    """只有 backfill=1 的补录行：A 级 0，缺口原因 backfill。"""
    out = _sum([_rec(D1, backfill=1)], as_of=datetime.fromisoformat("2026-12-04T23:00:00+08:00"))
    assert out["counts"]["a_records"] == 0 and out["counts"]["backfill"] == 1
    assert out["gaps"] == [{"date": D1, "reason": "backfill"}]


def test_mislabelled_backfill0_is_not_a_level():
    """backfill=0 但 predicted_at 晚一天：原始计数 +1，A 级仍 0。"""
    out = _sum([_rec(D1, predicted_at=f"{D2}T21:53:20+08:00")],
               as_of=datetime.fromisoformat("2026-12-04T23:00:00+08:00"))
    assert out["counts"]["backfill0"] == 1 and out["counts"]["a_records"] == 0
    assert out["counts"]["mislabelled"] == 1
    assert out["gaps"] == [{"date": D1, "reason": "mislabelled"}]


def test_missing_predicted_at_lowers_coverage():
    """predicted_at 缺失：覆盖率 <100%，该条不算 A 级。"""
    out = _sum([_rec(D1), _rec(D2, predicted_at="")],
               as_of=datetime.fromisoformat("2026-12-08T23:00:00+08:00"))
    assert out["predicted_at"]["covered"] == 1 and out["predicted_at"]["missing"] == 1
    assert out["predicted_at"]["coverage"] == 0.5
    assert out["counts"]["a_records"] == 1


def test_weekend_is_not_a_gap_and_missing_day_is_listed():
    """周末不算断档；缺掉的交易日单独列出。"""
    assert _sum([_rec(D1), _rec(D2)],
                as_of=datetime.fromisoformat("2026-12-07T23:00:00+08:00"))["gaps"] == []
    out = _sum([_rec(D1), _rec(D3)],
               as_of=datetime.fromisoformat("2026-12-08T23:00:00+08:00"))
    assert out["gaps"] == [{"date": D2, "reason": "missing"}]


def test_empty_predictions_are_excluded():
    """forward_eligible 但没出票：单列空预测，不算可统计 A 级。"""
    out = _sum([_rec(D1, consensus=0)], as_of=datetime.fromisoformat("2026-12-04T23:00:00+08:00"))
    assert out["counts"]["a_records"] == 1 and out["counts"]["a_records_usable"] == 0
    assert out["counts"]["empty_predictions"] == 1
    assert out["gaps"] == [{"date": D1, "reason": "empty"}]


def test_six_month_target_from_first_a_day():
    """首条 A 级 12-08：名义日 = +183 日历日 = 2027-06-09，距今 183 天。"""
    out = _sum([_rec(D3)], as_of=datetime.fromisoformat("2026-12-08T23:00:00+08:00"))
    target = out["target"]
    assert target["established"] is True and target["projected"] is False
    assert target["start"] == D3 and target["nominal_date"] == "2027-06-09"
    assert target["days_remaining"] == 183


def test_six_month_target_projection_when_not_started():
    """A 级未开张：按下一交易日投影，明确 projected=True。"""
    out = _sum([_rec(D1, backfill=1)], as_of=datetime.fromisoformat("2026-12-07T23:00:00+08:00"))
    target = out["target"]
    assert target["established"] is False and target["projected"] is True
    assert target["start"] == D3 and target["nominal_date"] == "2027-06-09"
    assert out["state"] == "NO_START"


def test_corrupt_ledger_returns_rc2(tmp_path, capsys):
    """坏 JSON 走 rc=2 且给一行错误，不抛栈。"""
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    rc = fac.main(["--ledger", str(bad)])
    assert rc == 2
    assert "台账不可读" in capsys.readouterr().err


def test_cli_json_output_is_serialisable(tmp_path, capsys):
    """--json 输出可被 json.loads 解析，字段齐全。"""
    ledger = tmp_path / "snaps.json"
    ledger.write_text(json.dumps({"version": 1, "records": [_rec(D1)]}), encoding="utf-8")
    rc = fac.main(["--ledger", str(ledger), "--now", "2026-12-04T23:00:00+08:00", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["backfill0"] == 1 and payload["counts"]["a_days"] == 1
