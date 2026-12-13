"""q-472：台账 ``cadence_obs`` 双档（月度/季度）观测列的验收单测。

四条口径各一组：
1. 换仓点：自然月/自然季**首个观测日**才换仓，其余日子持有（换手 0）；
2. 换手：双边 =（买入只数 + 卖出只数）/ 变更前只数，逐日与累计都对得上；
3. 缺数据：缺当日预测的换仓日记 ``null``（不拿 0 冒充「没动」），累计标下界；
4. 只观测：同一快照重跑逐位一致、既有字段与内容哈希都没被这一列改动。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline import forward_ledger as fl
from pipeline.forward_ledger import (
    CADENCE_TOP_N,
    build_cadence_observation,
    build_daily_snapshot,
    ledger_path,
    list_snapshots,
    record_daily_snapshot,
    verify_daily_snapshot,
)


def _codes(start: int, n: int = 30) -> list[str]:
    return [f"{start + i:06d}" for i in range(n)]


FROZEN_COST_COMPUTED_AT = "2026-12-07T12:00:00+08:00"


@pytest.fixture
def frozen_cost(monkeypatch):
    """冻结 ``predicted_cost.computed_at``。

    该字段是墙钟时间且按既有口径进 ``content_hash``（历史行不能改），所以不冻结时
    两次 build 一旦跨秒，哈希天然不同，`重跑逐位一致` 就变成看运气的假失败。
    冻结后比较的才是「同一份历史重算一遍是否同结果」。
    """
    real_block = fl.predicted_cost_block

    def _block(codes, trade_date, data_dir=None, computed_at=None):
        return real_block(codes, trade_date, data_dir, computed_at=FROZEN_COST_COMPUTED_AT)

    monkeypatch.setattr(fl, "predicted_cost_block", _block)
    return FROZEN_COST_COMPUTED_AT


def _write_archive(tmp_path: Path, trade_date: str, codes: list[str]) -> Path:
    arch = tmp_path / "reports" / "selections" / f"{trade_date}_120000_000000"
    arch.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_metadata": {
            "signal_date": trade_date,
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
        },
        "stats": {"valid": len(codes)},
        "consensus": [
            {"code": code, "name": f"票{code}", "composite_score": 9.0 - i}
            for i, code in enumerate(codes)
        ],
        "matched": [],
    }
    (arch / "selection.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    return arch


def _seed(tmp_path: Path, trade_date: str, codes: list[str]) -> dict:
    _write_archive(tmp_path, trade_date, codes)
    _path, record, created = record_daily_snapshot(trade_date, data_dir=tmp_path)
    assert created is True
    return record


# ── 1/2. 月度档：只在自然月首个观测日换仓，双边换手可对账 ───────────────────


def test_monthly_rebalancing_and_two_sided_turnover(tmp_path):
    a = _codes(1)
    b = _codes(1, 15) + _codes(31, 15)  # 换掉一半：15 进 15 出

    _seed(tmp_path, "2026-10-28", a)
    _seed(tmp_path, "2026-10-29", a)
    _seed(tmp_path, "2026-11-02", b)
    record = _seed(tmp_path, "2026-11-03", b)

    monthly = record["cadence_obs"]["cadences"]["monthly"]
    assert monthly["coverage"]["inception_date"] == "2026-10-28"
    assert monthly["coverage"]["last_rebalance_date"] == "2026-11-02"
    assert monthly["coverage"]["rebalance_count"] == 1
    # 11-03 是月内第二份观测：持有不动
    assert monthly["turnover_two_sided"]["today"] == 0.0
    # 累计：建仓日 null 不计，10-29=0 → 11-02=1.0 → 11-03=0
    assert monthly["turnover_two_sided"]["cumulative"] == 1.0
    assert monthly["turnover_two_sided"]["covered_days"] == 3
    assert monthly["basket_codes"] == b
    assert monthly["last_change"]["added"] == _codes(31, 15)
    assert monthly["last_change"]["removed"] == _codes(16, 15)
    # 季度档：四天都在 Q4，只有建仓、没有换仓
    quarterly = record["cadence_obs"]["cadences"]["quarterly"]
    assert quarterly["coverage"]["rebalance_count"] == 0
    assert quarterly["turnover_two_sided"]["today"] == 0.0
    assert quarterly["turnover_two_sided"]["cumulative"] == 0.0


def test_quarterly_rebalances_on_new_quarter_all_replaced(tmp_path):
    a = _codes(1)
    b = _codes(51)  # 30 只全换：双边 = 60/30 = 2.0

    _seed(tmp_path, "2026-09-29", a)
    record = _seed(tmp_path, "2026-10-08", b)

    quarterly = record["cadence_obs"]["cadences"]["quarterly"]
    assert quarterly["coverage"]["last_rebalance_date"] == "2026-10-08"
    assert quarterly["coverage"]["rebalance_count"] == 1
    assert quarterly["turnover_two_sided"]["today"] == 2.0
    assert quarterly["turnover_two_sided"]["cumulative"] == 2.0
    assert quarterly["today"]["rebalanced"] is True
    assert quarterly["basket_codes"] == b


# ── 3. 缺数据日：换仓日记 null，次日补换仓并标延迟 ─────────────────────────


def test_missing_predictions_on_rebalance_day_records_null(tmp_path):
    a = _codes(1)
    b = _codes(1, 15) + _codes(31, 15)

    _seed(tmp_path, "2026-11-30", a)
    # 2026-12-01 是自然月首个观测日，但没有归档（无当日预测）
    blank = _archive_less_snapshot(tmp_path, "2026-12-01")

    monthly = blank["cadence_obs"]["cadences"]["monthly"]
    assert monthly["turnover_two_sided"]["today"] is None
    assert monthly["coverage"]["missing_days"] == 1
    assert monthly["turnover_two_sided"]["cumulative_is_lower_bound"] is True
    assert monthly["degraded"] is True
    # 名单没换：缺数据不能把篮子清空
    assert monthly["basket_codes"] == a

    # 次日有数据：把本月欠的换仓补上（延迟一天，换手照记）
    delayed = _seed(tmp_path, "2026-12-02", b)
    monthly = delayed["cadence_obs"]["cadences"]["monthly"]
    assert monthly["today"]["rebalanced"] is True
    assert monthly["coverage"]["last_rebalance_date"] == "2026-12-02"
    assert monthly["turnover_two_sided"]["today"] == 1.0
    assert monthly["turnover_two_sided"]["cumulative"] == 1.0


def _archive_less_snapshot(tmp_path: Path, trade_date: str) -> dict:
    """建一条当日无归档的记录（archive_not_found），走真实落盘路径。"""
    _path, record, created = record_daily_snapshot(trade_date, data_dir=tmp_path)
    assert created is True
    assert record["predictions_status"] == "archive_not_found"
    assert record["predictions"]["consensus"] == []
    return record


def test_today_without_predictions_is_degraded_not_faked(tmp_path):
    block = build_cadence_observation("2026-12-07", [], history=[])
    assert block["degraded"] is True
    assert "today_predictions_empty" in block["degraded_reason"]
    for cadence in ("monthly", "quarterly"):
        row = block["cadences"][cadence]
        assert row["turnover_two_sided"]["today"] is None
        assert row["turnover_two_sided"]["cumulative"] is None
        assert row["basket_codes"] == []


# ── 4. 只观测：重跑逐位一致、既有字段与哈希不变 ─────────────────────────────


def test_rerun_cadence_block_is_byte_identical_and_write_is_idempotent(tmp_path, frozen_cost):
    a = _codes(1)
    _seed(tmp_path, "2026-10-28", a)
    _write_archive(tmp_path, "2026-10-29", a)

    first = build_daily_snapshot("2026-10-29", data_dir=tmp_path)
    second = build_daily_snapshot("2026-10-29", data_dir=tmp_path)

    # 观测列不含时间戳/路径：同一份历史重跑必须逐位一致
    assert json.dumps(first["cadence_obs"], sort_keys=True, ensure_ascii=False) == json.dumps(
        second["cadence_obs"], sort_keys=True, ensure_ascii=False
    )
    volatile = {"run_id", "predicted_at"}  # 每次 build 必然不同的两个字段
    rest_first = {k: v for k, v in first.items() if k not in volatile}
    rest_second = {k: v for k, v in second.items() if k not in volatile}
    assert rest_first == rest_second

    # 幂等落盘：同一 (trade_date, 模型指纹) 只允许一行
    _path, stored, created = record_daily_snapshot("2026-10-29", data_dir=tmp_path)
    assert created is True
    _path, stored_again, created_again = record_daily_snapshot("2026-10-29", data_dir=tmp_path)
    assert created_again is False
    assert stored_again["cadence_obs"] == stored["cadence_obs"]
    assert len(list_snapshots(tmp_path)) == 2
    verify_daily_snapshot("2026-10-29", data_dir=tmp_path)


def test_existing_fields_and_content_hash_unchanged_by_cadence(tmp_path, frozen_cost):
    a = _codes(1)
    _seed(tmp_path, "2026-10-28", a)
    _write_archive(tmp_path, "2026-10-29", a)

    with_cadence = build_daily_snapshot("2026-10-29", data_dir=tmp_path)
    without = build_daily_snapshot("2026-10-29", data_dir=tmp_path, with_cadence=False)

    assert "cadence_obs" not in without
    assert with_cadence["content_hash"] == without["content_hash"]
    assert "cadence_obs" not in fl._hash_body(with_cadence)
    volatile = {"run_id", "predicted_at"}  # 每次 build 必然不同的两个字段
    diff = {
        key for key in set(with_cadence) | set(without)
        if key not in volatile and with_cadence.get(key) != without.get(key)
    }
    assert diff == {"cadence_obs"}


def test_cadence_caps_at_top30_and_dedupes(tmp_path):
    codes = _codes(1, 40) + [_codes(1)[0]]  # 40 只 + 一只重复
    block = build_cadence_observation("2026-12-07", [
        {"code": code, "name": f"票{code}"} for code in codes
    ], history=[])

    assert block["top_n"] == CADENCE_TOP_N == 30
    monthly = block["cadences"]["monthly"]
    assert len(monthly["basket_codes"]) == 30
    assert monthly["basket_codes"] == _codes(1)
    assert monthly["basket"][0] == {"rank": 1, "code": "000001", "name": "票000001"}


def test_ledger_records_carry_cadence_section(tmp_path):
    record = _seed(tmp_path, "2026-10-28", _codes(1))
    payload = json.loads(ledger_path(tmp_path).read_text(encoding="utf-8"))
    stored = payload["records"][-1]
    assert stored["cadence_obs"]["observational_only"] is True
    assert stored["cadence_obs"]["not_in_content_hash"] is True
    assert set(stored["cadence_obs"]["cadences"]) == {"monthly", "quarterly"}
    expected = [row["code"] for row in stored["predictions"]["consensus"]]
    assert stored["cadence_obs"]["cadences"]["monthly"]["basket_codes"] == expected
    assert stored["cadence_obs"]["cadences"]["quarterly"]["basket_codes"] == expected
    # 只观测：评分/成本/中性列原样保留
    assert stored["predictions"]["consensus"] == record["predictions"]["consensus"]
    assert "predicted_cost" in stored and "neutral_observational" in stored
