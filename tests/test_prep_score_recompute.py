"""tests/test_prep_score_recompute.py —— 准备件 q-527 / b-416 的三类样本。

守四件事：
1. **一致**：合成行情下重算与落盘分逐段相等 → PASS（且两套横截面排名互证、均值用 fsum 复核）；
2. **一位偏差**：落盘分被改 1e-4 → FAIL，且首个发散步骤必须指向「落盘分数」，不能笼统报总分差；
3. **字段/数据缺失**：票在 as_of 无行情 → BLOCKED 指 panel_row；窗口不足导致因子 NaN →
   BLOCKED 指 factor_value；两者都不许抛异常、不许签 PASS；
4. 抽样按 (as_of, seed) 可复现，抽不满就全取（不许静默少抽）。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "prep_score_recompute_under_test", ROOT / "scripts" / "prep_score_recompute.py")
kit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kit)

DAY = "2026-12-04"
DATES = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
CLOSES = {"000001": 10.0, "000002": 20.0, "000003": 30.0, "000004": 40.0}


def _raw(dates=DATES, closes=None):
    closes = closes or CLOSES
    rows = []
    for code, close in closes.items():
        for day in dates:
            rows.append({"code": code, "name": code, "date": day, "open": close,
                         "high": close + 1, "low": close - 1, "close": close,
                         "volume": 1000.0, "amount": close * 1000.0, "turnover": 1.0})
    return pd.DataFrame(rows)


def _items():
    return [
        {"name": "close_lvl", "expression": "close", "direction": 1},
        {"name": "close_ma2", "expression": "ts_mean(close,2)", "direction": 1},
    ]


def _picks(scores=None):
    scores = scores or {"000001": 0.25, "000002": 0.5, "000003": 0.75, "000004": 1.0}
    return {"signal_date": DAY,
            "picks": [{"rank": i + 1, "code": c, "name": c, "score": s}
                      for i, (c, s) in enumerate(scores.items())]}


def _trace(code, raw=None, items=None):
    raw = raw if raw is not None else _raw()
    items = items or _items()
    panel = kit.build_panel(raw, items, DAY)
    return kit.trace_one(panel, code, DAY, items)


def test_consistent_sample_passes_with_two_rank_impls_agreeing():
    panel = kit.build_panel(_raw(), _items(), DAY)
    payload = kit.audit_panel(panel, _picks(), _items(), DAY,
                              only=["000004", "000003"], min_cross=3)

    assert payload["status"] == "PASS", payload
    assert payload["summary"]["PASS"] == 2
    for row in payload["results"]:
        assert row["status"] == "PASS"
        assert row["first_divergent_step"] is None
        assert row["quantized_diff"] == 0.0
        assert row["trace"]["composite"] == row["stored_score"]
        # 两套横截面排名逐票一致，均值恒等式复核通过
        assert all(c["agree"] and c["max_abs_diff"] <= 1e-12 for c in row["trace"]["cross_rank"])
        assert abs(row["trace"]["composite"] - row["trace"]["composite_fsum"]) <= 1e-12
        assert all(step["ok"] for step in row["steps"])


def test_one_digit_deviation_flags_stored_score_first():
    payload = _picks({"000001": 0.25, "000002": 0.5, "000003": 0.75, "000004": 1.0001})
    panel = kit.build_panel(_raw(), _items(), DAY)
    result = kit.audit_panel(panel, payload, _items(), DAY, only=["000004"], min_cross=3)

    row = result["results"][0]
    assert result["status"] == "FAIL"
    assert row["status"] == "FAIL"
    # 前四段（面板/因子/横截面/合成）仍自洽，分歧锁在落盘分
    assert row["first_divergent_step"] == "stored_score"
    assert abs(row["raw_diff"] - 0.0001) < 1e-15
    failed = [s for s in row["steps"] if not s["ok"]]
    assert len(failed) == 1 and "舍入带" in failed[0]["detail"]


def test_missing_code_row_is_blocked_not_signed_pass():
    payload = _picks({"000001": 0.25, "000002": 0.5, "000003": 0.75,
                      "000004": 1.0, "000099": 0.5})
    panel = kit.build_panel(_raw(), _items(), DAY)
    result = kit.audit_panel(panel, payload, _items(), DAY, only=["000099"], min_cross=3)

    row = result["results"][0]
    assert result["status"] == "BLOCKED"
    assert row["first_divergent_step"] == "panel_row"
    assert row["trace"]["row_count"] == 0


def test_missing_window_makes_factor_nan_and_blocks():
    raw = _raw(dates=["2026-12-03", "2026-12-04"])
    items = [{"name": "lag3", "expression": "delay(close,3)", "direction": 1}]
    panel = kit.build_panel(raw, items, DAY)
    result = kit.audit_panel(panel, _picks({"000004": 0.5}), items, DAY,
                             only=["000004"], min_cross=3)

    row = result["results"][0]
    assert result["status"] == "BLOCKED"
    assert row["first_divergent_step"].startswith("factor_value")
    assert row["trace"]["factor_values"][0]["raw"] is None


def test_sampling_is_reproducible_and_caps_at_pool_size():
    picks = [{"rank": i, "code": f"{i:06d}", "name": "", "score": 0.0} for i in range(1, 11)]
    first = [p["code"] for p in kit.sample_picks(picks, 3, DAY, seed=7)]
    again = [p["code"] for p in kit.sample_picks(picks, 3, DAY, seed=7)]
    assert first == again and len(first) == 3

    all_of = kit.sample_picks(picks, 10, DAY, seed=7)
    assert len(all_of) == 10
    more = kit.sample_picks(picks, 99, DAY, seed=7)
    assert len(more) == 10


def test_empty_sample_blocks_instead_of_vacuous_pass():
    panel = kit.build_panel(_raw(), _items(), DAY)
    result = kit.audit_panel(panel, _picks(), _items(), DAY, only=["999999"], min_cross=3)
    assert result["status"] == "BLOCKED"
    assert "抽样为空" in result["reason"]
    assert result["results"] == []
