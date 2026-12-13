"""tests/test_cost_band_contract.py — q-340 predicted_cost.basket 字段契约。

今晚首条快照会第一次同时写两套名单（打分篮子 ``predictions.consensus`` 全量、
成本篮子 ``predicted_cost.basket`` 前 30）。两套名单一旦对不上，成本模型
「看过的票」与「打分的票」就无从对账，而且不会让内容哈希失效（自洽的错）。

契约（写死在 ``basket_problems``，且**缺键要判 FAIL，不许 KeyError 崩**）：

1. ``predicted_cost.basket`` 必含 ``size/rule/source/consensus_count/codes``；
2. ``0 < size <= 30``；
3. ``len(codes) == size``；
4. ``codes == predictions.consensus[:size]`` 的 code 序列（逐位）；
5. ``consensus_count == len(predictions.consensus)``。

只读测 ``pipeline/forward_ledger.py`` 的输出形状，不改它；样本用合成记录，
12-04 的历史两行没有 ``predicted_cost``（q-219 之前写入），只验证「旧行不炸」。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
MAX_BASKET = 30          # pipeline.forward_ledger.COST_BASKET_MAX
REQUIRED_BASKET_KEYS = ("size", "rule", "source", "consensus_count", "codes")


def basket_problems(record: dict) -> list[str]:
    """返回契约问题清单；``[]`` 表示通过。缺键/类型不对一律报问题，不抛异常。"""
    problems: list[str] = []
    cost = record.get("predicted_cost")
    if not isinstance(cost, dict):
        return ["predicted_cost 缺失（旧行或未写成本块）"]
    basket = cost.get("basket")
    if not isinstance(basket, dict):
        return ["basket 缺失或不是对象"]
    missing = [key for key in REQUIRED_BASKET_KEYS if key not in basket]
    if missing:
        problems.append(f"basket 缺键: {', '.join(missing)}")
        return problems

    size = basket["size"]
    codes = basket["codes"]
    if not isinstance(size, int) or isinstance(size, bool):
        problems.append(f"size 不是整数: {size!r}")
    elif not (0 < size <= MAX_BASKET):
        problems.append(f"size={size} 不在 (0,{MAX_BASKET}]")
    if not isinstance(codes, list) or all(not isinstance(c, str) for c in codes):
        problems.append("codes 不是字符串列表")
    elif not isinstance(size, int) or len(codes) != size:
        problems.append(f"len(codes)={len(codes) if isinstance(codes, list) else '?'} != size={size!r}")

    consensus = ((record.get("predictions") or {}).get("consensus") or [])
    count = basket["consensus_count"]
    if not isinstance(count, int) or isinstance(count, bool):
        problems.append(f"consensus_count 不是整数: {count!r}")
    elif count != len(consensus):
        problems.append(f"consensus_count={count} != len(predictions.consensus)={len(consensus)}")
    if isinstance(size, int) and isinstance(codes, list):
        want = [str(item.get("code")) for item in consensus[:size]]
        if [str(code) for code in codes] != want:
            for i, (got, expected) in enumerate(zip(codes, want), start=1):
                if str(got) != expected:
                    problems.append(f"第{i}位 codes={got!r} != consensus={expected!r}")
                    break
            if len(codes) != len(want):
                problems.append(f"codes 长度 {len(codes)} != consensus[:size] 长度 {len(want)}")
    return problems


def _consensus(codes: list[str]) -> list[dict]:
    return [{"rank": i + 1, "code": code, "name": f"票{code}",
             "composite_score": 8.0 - i / 10} for i, code in enumerate(codes)]


def _record(codes: list[str], basket_codes: list[str] | None = None,
            size: int | None = None, count: int | None = None) -> dict:
    consensus = _consensus(codes)
    basket_codes = list(codes[:MAX_BASKET]) if basket_codes is None else basket_codes
    return {
        "trade_date": "2026-12-07",
        "predicted_cost": {
            "basket": {
                "size": len(basket_codes) if size is None else size,
                "rule": "consensus 排名前 30；不足 30 用全部",
                "source": "predictions.consensus",
                "consensus_count": len(consensus) if count is None else count,
                "codes": basket_codes,
            },
        },
        "predictions": {"consensus": consensus},
    }


def test_good_record_passes():
    codes = [f"6000{i:02d}" for i in range(1, 31)] + ["600031"]   # 31 只 → 篮子取前 30
    assert basket_problems(_record(codes)) == []


def test_missing_key_is_fail_not_keyerror():
    record = _record(["000001", "600000"])
    del record["predicted_cost"]["basket"]["rule"]
    assert basket_problems(record) == ["basket 缺键: rule"]


def test_codes_off_by_one_is_fail():
    record = _record(["000001", "600000", "600519"])
    record["predicted_cost"]["basket"]["codes"][1] = "600519"
    problems = basket_problems(record)
    assert problems and "第2位" in problems[0]


def test_size_and_codes_length_disagree():
    record = _record(["000001", "600000"], size=3)   # size 说 3 只，codes 只有 2 只
    problems = basket_problems(record)
    assert any("len(codes)=2" in p for p in problems)


def test_size_over_30_is_fail():
    codes = [f"60{i:04d}" for i in range(31)]
    record = _record(codes, basket_codes=codes, size=31)
    assert any("size=31" in p for p in basket_problems(record))


def test_consensus_count_mismatch():
    record = _record(["000001", "600000"], count=5)
    assert any("consensus_count=5" in p for p in basket_problems(record))


def test_missing_predicted_cost_does_not_crash():
    record = {"trade_date": "2026-12-04", "predictions": {"consensus": _consensus(["000001"])}}
    assert basket_problems(record) == ["predicted_cost 缺失（旧行或未写成本块）"]


def test_empty_basket_is_fail():
    record = _record(["000001"], basket_codes=[])
    assert any("size=0" in p for p in basket_problems(record))


@pytest.mark.skipif(not LEDGER.is_file(), reason="生产台账不在本机")
def test_historical_rows_predate_cost_block_and_do_not_crash():
    records = json.loads(LEDGER.read_text(encoding="utf-8")).get("records") or []
    for record in records:
        if record.get("trade_date") != "2026-12-04":
            continue
        problems = basket_problems(record)   # 12-04 两行都在 q-219 之前，注定缺成本块
        assert problems == ["predicted_cost 缺失（旧行或未写成本块）"]
