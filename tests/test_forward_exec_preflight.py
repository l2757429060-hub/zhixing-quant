"""tests/test_forward_exec_preflight.py — 首条快照的次日开盘可买性预检（q-248）。

守四件事：
  1 快照缺失 → rc=2，不产出任何 30/30 数字（不编造）；
  2 全可买 → 30/30，替换与顺延拖累都为 0；
  3 一字涨停被挡 → 计数正确，且第 31 名替换后权重差为 0；
  4 次日行情未落盘 → rc=3，明确说数据不可用。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import forward_exec_preflight as fp  # noqa: E402

ARCH = "2026-12-07_223000_000000"


def _record(codes: list[str]) -> dict:
    return {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "run_id": "run-test",
        "trade_date": "2026-12-07",
        "predicted_at": "2026-12-07T22:30:05+08:00",
        "factor_snapshot_version": "consensus-v2",
        "model_fingerprint": {"fingerprint": "abc"},
        "backfill": 0,
        "source_archive": ARCH,
        "predictions_status": "ok",
        "predictions": {
            "consensus": [
                {"rank": i + 1, "code": c, "name": f"票{c[-2:]}"}
                for i, c in enumerate(codes)
            ]
        },
    }


def _ledger(tmp_path: Path, record: dict | None) -> Path:
    p = tmp_path / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"version": 1, "records": [record] if record else []},
                            ensure_ascii=False), encoding="utf-8")
    return p


def _price(data_dir: Path, code: str, *, open_=10.5, high=11.0, low=10.2,
           close=10.8, volume=1000.0, preclose=10.0) -> None:
    p = data_dir / code[:2] / f"{code}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "date,open,high,low,close,volume,amount,turnover,market_cap\n"
        f"2026-12-07,{preclose},{preclose},{preclose},{preclose},100,100,0,0\n"
        f"2026-12-08,{open_},{high},{low},{close},{volume},100,0,0\n",
        encoding="utf-8",
    )


def _codes(n: int = 30) -> list[str]:
    return [f"{i:06d}" for i in range(1, n + 1)]


def _selection(data_dir: Path, extras: list[str]) -> None:
    p = data_dir / "reports" / "selections" / ARCH / "selection.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    consensus = [{"code": c, "name": f"票{c[-2:]}"} for c in _codes(30) + extras]
    p.write_text(json.dumps({"consensus": consensus}, ensure_ascii=False), encoding="utf-8")


def test_missing_snapshot_rc2_without_fabricated_numbers(tmp_path):
    ledger = _ledger(tmp_path, None)
    result = fp.evaluate("2026-12-07", "2026-12-08", ledger_file=ledger,
                         data_dir=tmp_path / "data")
    assert result["rc"] == 2
    assert result["reason"] == "snapshot_missing"
    assert "outcome" not in result
    assert "rows" not in result


def test_all_buyable_is_30_of_30(tmp_path):
    data = tmp_path / "data"
    ledger = _ledger(tmp_path, _record(_codes(30)))
    for code in _codes(30):
        _price(data, code)
    result = fp.evaluate("2026-12-07", "2026-12-08", ledger_file=ledger, data_dir=data)
    assert result["rc"] == 0
    assert result["outcome"] == "30/30 可买"
    assert result["blocked"] == 0
    assert result["defer_drag_pp"] == 0.0
    assert result["switch"]["weight_delta"] == 0.0


def test_one_word_blocked_counts_and_substitute(tmp_path):
    data = tmp_path / "data"
    ledger = _ledger(tmp_path, _record(_codes(30)))
    for code in _codes(30):
        if code == "000007":
            _price(data, code, open_=11.0, high=11.0, low=11.0, close=11.0)
        else:
            _price(data, code)
    _selection(data, ["000031", "000032"])
    result = fp.evaluate("2026-12-07", "2026-12-08", ledger_file=ledger, data_dir=data)
    assert result["rc"] == 0
    assert result["outcome"] == "29/30 可买"
    assert result["blocked"] == 1
    blocked = next(r for r in result["rows"] if r["code"] == "000007")
    assert blocked["category"] == "一字涨停"
    assert result["switch"]["used"] == 1
    assert result["switch"]["candidates"] == ["000031"]
    assert result["switch"]["weight_delta"] == 0.0
    assert result["defer_drag_pp"] == 0.0


def test_missing_exec_data_is_rc3_not_a_verdict(tmp_path):
    data = tmp_path / "data"
    ledger = _ledger(tmp_path, _record(_codes(30)))
    for code in _codes(29):
        _price(data, code)
    result = fp.evaluate("2026-12-07", "2026-12-08", ledger_file=ledger, data_dir=data)
    assert result["rc"] == 3
    assert result["reason"] == "exec_data_unavailable"
    assert "1/30" in result["detail"]


def test_limit_pct_board_differs():
    assert fp.limit_pct("300001") == 0.20
    assert fp.limit_pct("688001") == 0.20
    assert fp.limit_pct("000001") == 0.10


def test_consensus_capped_to_top30_basket(tmp_path):
    """台账存全部共识票（12-04 生产归档 132 票），组合只买前 30 只等权。

    不截断会把 132 只按 1/132 判，既不是实际组合，也让 30/30 永远对不上；
    这里只给前 30 只落行情，第 31 名起没行情——若仍截断失败会 rc=3。
    """
    data = tmp_path / "data"
    ledger = _ledger(tmp_path, _record(_codes(132)))
    for code in _codes(30):
        if code == "000005":
            _price(data, code, open_=11.0, high=11.0, low=11.0, close=11.0)
        else:
            _price(data, code)

    p = data / "reports" / "selections" / ARCH / "selection.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"consensus": [
        {"code": c, "name": f"票{c[-3:]}"} for c in _codes(132)
    ]}, ensure_ascii=False), encoding="utf-8")

    result = fp.evaluate("2026-12-07", "2026-12-08", ledger_file=ledger, data_dir=data)

    assert result["rc"] == 0
    assert result["consensus_total"] == 132
    assert len(result["rows"]) == 30
    assert result["outcome"] == "29/30 可买"
    assert result["blocked"] == 1
    # 第 31 名（rank 31）是被挡票的唯一替换候选
    assert result["switch"]["candidates"] == ["000031"]
    assert result["switch"]["used"] == 1
    assert result["switch"]["weight_delta"] == 0.0
    assert result["basket_rule"].startswith("consensus 排名前 30")
