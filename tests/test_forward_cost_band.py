"""q-219：前瞻快照的 predicted_cost —— fixed_1pct 与 event_m 并排口径。

守住四件事：
1. m = 篮子 ADV20 / 当日成交额，ADV20 **只取 trade_date 之前 20 个有效成交额**（不看当日、不看未来）；
2. 缺当日 amount → event_m 记 null 且 degraded=true，不用部分补全糊过去；
3. predicted_cost 进内容哈希：改它必被 verify_daily_snapshot 抓到；
4. 旧记录没有该键 → 哈希原值不变（迁移/历史行继续可校验）。
"""
from datetime import date, timedelta
import csv
import json
from pathlib import Path

import pytest

from pipeline.forward_ledger import (
    COST_BETA_NOMINAL,
    COST_FIXED_BP,
    COST_K_BP,
    LedgerHashMismatchError,
    basket_liquidity,
    build_daily_snapshot,
    ledger_path,
    predicted_cost_block,
    record_daily_snapshot,
    verify_daily_snapshot,
)

TRADE_DATE = "2026-12-04"


def _trading_days_before(n: int, end: str = TRADE_DATE) -> list[str]:
    end_day = date.fromisoformat(end)
    return [(end_day - timedelta(days=k)).isoformat() for k in range(n, 0, -1)]


def _write_stock(tmp_path: Path, code: str, amounts: list[tuple[str, float]]) -> None:
    shard = tmp_path / code[:2]
    shard.mkdir(parents=True, exist_ok=True)
    with (shard / f"{code}.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "open", "high", "low", "close", "volume", "amount", "turnover", "market_cap"])
        for day, amount in amounts:
            writer.writerow([day, 10, 11, 9, 10, 100, amount, 1.0, 1e9])


def _write_archive(tmp_path: Path, codes: list[str], trade_date: str = TRADE_DATE) -> Path:
    arch = tmp_path / "reports" / "selections" / f"{trade_date}_204049_064526"
    arch.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_metadata": {
            "signal_date": trade_date,
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
            "generated_at": f"{trade_date}T20:40:49+08:00",
        },
        "stats": {"valid": len(codes), "amv_timing": {"status": "validated", "allow_new_entries": False}},
        "consensus": [
            {"code": code, "name": f"票{code}", "composite_score": 9 - i}
            for i, code in enumerate(codes)
        ],
        "matched": [],
    }
    (arch / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return arch


def _two_code_data(tmp_path: Path, day_amount_2: float | None) -> None:
    prior = _trading_days_before(20)
    _write_stock(tmp_path, "000001", [(d, 100.0) for d in prior] + [(TRADE_DATE, 300.0)])
    rows = [(d, 100.0) for d in prior]
    if day_amount_2 is not None:
        rows.append((TRADE_DATE, day_amount_2))
    _write_stock(tmp_path, "600000", rows)


def test_basket_liquidity_uses_prior_20_days_and_day_amount(tmp_path):
    _two_code_data(tmp_path, day_amount_2=100.0)
    liq = basket_liquidity(["000001", "600000"], TRADE_DATE, tmp_path)

    assert liq["adv20_cny"] == pytest.approx(200.0)
    assert liq["day_amount_cny"] == pytest.approx(400.0)
    assert liq["m_adv_over_day"] == pytest.approx(0.5)
    assert (liq["adv20_covered"], liq["day_amount_covered"]) == (2, 2)
    assert liq["missing_adv20"] == [] and liq["missing_day_amount"] == []


def test_adv20_ignores_trade_date_and_future_rows(tmp_path):
    prior = _trading_days_before(20)
    # 当日 1000、未来 9999 —— 都不许进 ADV20
    _write_stock(tmp_path, "000001", [(d, 100.0) for d in prior]
                 + [(TRADE_DATE, 1000.0), ("2026-12-07", 9999.0)])
    _write_stock(tmp_path, "600000", [(d, 100.0) for d in prior] + [(TRADE_DATE, 1000.0)])
    liq = basket_liquidity(["000001", "600000"], TRADE_DATE, tmp_path)

    assert liq["adv20_cny"] == pytest.approx(200.0)   # 不是 1000/9999 掺进来的均值
    assert liq["m_adv_over_day"] == pytest.approx(0.1)


def test_missing_day_amount_is_null_and_degraded(tmp_path):
    _two_code_data(tmp_path, day_amount_2=None)
    block = predicted_cost_block(["000001", "600000"], TRADE_DATE, tmp_path)

    assert block["liquidity"]["m_adv_over_day"] is None
    assert block["calibers"]["event_m"]["cost_bp_by_turn_anchor"] is None
    assert block["diff_bp_by_turn_anchor"] is None
    assert block["degraded"] is True
    assert "missing_day_amount" in block["degraded_reason"]
    # fixed_1pct 不依赖当日 amount，照样有值
    assert block["calibers"]["fixed_1pct"]["cost_bp_by_turn_anchor"]["unit"] > 0


def test_cost_formula_matches_q180_sqrt_model(tmp_path):
    # 空目录（不是真实 data/）：没有成交额就必须标 degraded，不能编数字
    block = predicted_cost_block(["000001"], TRADE_DATE, tmp_path)
    assert block["degraded"] is True
    assert block["calibers"]["event_m"]["m"] is None

    _two_code_data(tmp_path, day_amount_2=100.0)
    block = predicted_cost_block(["000001", "600000"], TRADE_DATE, tmp_path)
    m = block["liquidity"]["m_adv_over_day"]
    assert m == pytest.approx(0.5)

    for name, turn in (("unit", 1.0), ("quarterly_median", 1.88), ("monthly_median", 1.93)):
        fixed = COST_FIXED_BP + 0.5 * COST_K_BP * (0.5 * turn * COST_BETA_NOMINAL) ** 0.5
        event = COST_FIXED_BP + 0.5 * COST_K_BP * (0.5 * turn * COST_BETA_NOMINAL * m) ** 0.5
        assert block["calibers"]["fixed_1pct"]["cost_bp_by_turn_anchor"][name] == pytest.approx(fixed, abs=5e-5)
        assert block["calibers"]["event_m"]["cost_bp_by_turn_anchor"][name] == pytest.approx(event, abs=5e-5)
        assert block["diff_bp_by_turn_anchor"][name] == pytest.approx(event - fixed, abs=2e-4)
        assert event < fixed  # m<1 → 真实参与率更低，冲击项更小


def test_snapshot_records_predicted_cost_and_hash_covers_it(tmp_path):
    _two_code_data(tmp_path, day_amount_2=100.0)
    _write_archive(tmp_path, ["000001", "600000"])

    path, record, created = record_daily_snapshot(TRADE_DATE, data_dir=tmp_path)
    assert created is True

    block = record["predicted_cost"]
    assert block["schema"] == "cost_band_v1"
    assert block["basket"]["size"] == 2
    assert block["basket"]["rule"].startswith("consensus 排名前 30")
    assert block["liquidity"]["m_adv_over_day"] == pytest.approx(0.5)
    assert block["degraded"] is False
    assert set(block["diff_bp_by_turn_anchor"]) == {"unit", "quarterly_median", "monthly_median"}

    verified = verify_daily_snapshot(TRADE_DATE, data_dir=tmp_path)
    assert verified[0]["content_hash"] == record["content_hash"]

    ledger = json.loads(path.read_text(encoding="utf-8"))
    ledger["records"][0]["predicted_cost"]["liquidity"]["m_adv_over_day"] = 1.0
    path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    with pytest.raises(LedgerHashMismatchError, match="哈希不一致"):
        verify_daily_snapshot(TRADE_DATE, data_dir=tmp_path)


def test_basket_capped_at_30(tmp_path):
    prior = _trading_days_before(20)
    codes = [f"{i:06d}" for i in range(1, 36)]
    for code in codes:
        _write_stock(tmp_path, code, [(d, 100.0) for d in prior] + [(TRADE_DATE, 100.0)])
    block = predicted_cost_block(codes, TRADE_DATE, tmp_path)

    assert block["basket"]["size"] == 30
    assert block["basket"]["adv20_covered"] == 30
    # q-308：成本篮子自带名单，与打分篮子（全量 35 只）并排可对账
    assert block["basket"]["codes"] == [code for code in codes[:30]]
    assert block["basket"]["consensus_count"] == 35
    assert block["basket"]["source"] == "predictions.consensus"


def test_basket_codes_enter_content_hash(tmp_path):
    """q-308：basket.codes 一进 predicted_cost 就受哈希保护——改名单必被 verify 抓到。"""
    _two_code_data(tmp_path, day_amount_2=100.0)
    _write_archive(tmp_path, ["000001", "600000"])

    path, record, created = record_daily_snapshot(TRADE_DATE, data_dir=tmp_path)
    assert created is True
    assert record["predicted_cost"]["basket"]["codes"] == ["000001", "600000"]
    verify_daily_snapshot(TRADE_DATE, data_dir=tmp_path)   # 原样可校验

    ledger = json.loads(path.read_text(encoding="utf-8"))
    ledger["records"][0]["predicted_cost"]["basket"]["codes"] = ["000001", "600519"]
    path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    with pytest.raises(LedgerHashMismatchError, match="哈希不一致"):
        verify_daily_snapshot(TRADE_DATE, data_dir=tmp_path)


def test_pre_q308_row_without_codes_still_verifies(tmp_path):
    """q-308 之前写的行（predicted_cost 有、basket 无 codes/consensus_count）哈希原值不变。"""
    from pipeline.forward_ledger import _content_hash, _hash_body

    _two_code_data(tmp_path, day_amount_2=100.0)
    _write_archive(tmp_path, ["000001", "600000"])
    _path, record, _created = record_daily_snapshot(TRADE_DATE, data_dir=tmp_path)

    old = json.loads(json.dumps(record))
    for key in ("codes", "consensus_count", "source"):
        old["predicted_cost"]["basket"].pop(key, None)
    old["content_hash"] = _content_hash(_hash_body(old))

    ledger = {"version": 1, "records": [old]}
    ledger_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    ledger_path(tmp_path).write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    verified = verify_daily_snapshot(TRADE_DATE, data_dir=tmp_path)
    assert verified[0]["content_hash"] == old["content_hash"]
    assert "codes" not in verified[0]["predicted_cost"]["basket"]


def test_legacy_row_without_predicted_cost_keeps_original_hash():
    """旧行没有 predicted_cost：哈希正文不得因新字段变成 null 键而改变。"""
    from pipeline.forward_ledger import _content_hash, _hash_body

    legacy = {
        "trade_date": "2026-12-04",
        "source_archive": "2026-12-04_215853_654238",
        "input_summary": {"valid_candidates": 38},
        "predictions": {"consensus": [], "matched": []},
        "amv_timing": None,
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "data_cutoff": {"signal_date": "2026-12-04"},
        "model_fingerprint": {"fingerprint": "legacy-x"},
    }
    assert "predicted_cost" not in _hash_body(legacy)
    assert _content_hash(_hash_body(legacy)) == _content_hash({
        k: legacy[k] for k in (
            "trade_date", "source_archive", "input_summary", "predictions",
            "amv_timing", "factor_snapshot_version", "data_cutoff", "model_fingerprint",
        )
    })
