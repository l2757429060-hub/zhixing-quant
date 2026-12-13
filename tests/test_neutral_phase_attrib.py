"""tests/test_neutral_phase_attrib.py — q-465 相位归因的纯函数覆盖。

只测不依赖行情数据的口径，保证报告口径不被后续改动悄悄漂移：
1. `shift_indices` —— 首期仍锚在窗口首日、单调、越界丢弃（与 q-440 逐字同口径）；
2. `phase_windows` —— -3 取「已换、未换」的 j0-2..j0，+3 取 j0+1..j0+3，0 相位为空集；
3. `log_split` —— 窗口 + 其余 = 总差，全窗口时其余为 0；
4. `judge_month` —— 判定优先级：价格数据缺失 > 因子暴露差异 > 未知，不许把分散差值硬凑成因子暴露。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import neutral_phase_attrib as npa  # noqa: E402


def _dates(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.bdate_range(start, end))


def test_shift_indices_keeps_first_anchor_and_monotone():
    base = [0, 20, 40, 60]
    for shift in (-3, 0, 3):
        out = npa.shift_indices(base, shift, 90)
        assert out[0] == 0, "首期必须仍锚在窗口首日（与 q-440 同口径）"
        assert out == sorted(out) and len(set(out)) == len(out), "调仓日必须严格递增"
        assert max(out) < 90, "越界必须丢弃，不能顺延到窗口外"


def test_shift_indices_truncates_at_boundary():
    out = npa.shift_indices([0, 20, 40], 3, 41)
    assert out == [0, 23], "越过末日的相位必须截断丢弃，不得回卷"


def test_phase_windows_three_days_each_anchor():
    anchors = [10, 30, 50]
    neg = npa.phase_windows(anchors, -3, 80)
    assert neg == {8, 9, 10, 28, 29, 30, 48, 49, 50}, "-3 是调仓前 3 天：新名单已换、0 相位尚未换"
    pos = npa.phase_windows(anchors, 3, 80)
    assert pos == {11, 12, 13, 31, 32, 33, 51, 52, 53}, "+3 是调仓后 3 天"
    assert npa.phase_windows(anchors, 0, 80) == set(), "0 相位没有窗口"


def test_phase_windows_skips_out_of_range_anchor():
    assert npa.phase_windows([2], -3, 40) == set(), "j0-2 < 1 的锚点跳过，不能取到负索引"
    assert npa.phase_windows([39], 3, 40) == set(), "j0+3 越界的锚点跳过"


def test_log_split_adds_up_and_uses_window():
    dates = _dates("2024-01-01", "2024-12-31")
    n = len(dates)
    curve_a = [1.0 * (1.002 ** i) for i in range(n)]
    curve_b = [1.0 * (1.001 ** i) for i in range(n)]
    full = npa.log_split(curve_a, curve_b, dates, set(range(1, n)))
    assert full["annual_rest"] == pytest.approx(0.0, abs=1e-9)
    assert full["annual_window"] == pytest.approx(full["annual_total"], abs=1e-9)
    assert full["share_window"] == pytest.approx(1.0, abs=1e-6)

    half = npa.log_split(curve_a, curve_b, dates, set(range(1, n // 2)))
    assert (half["annual_window"] + half["annual_rest"]
            == pytest.approx(half["annual_total"], abs=1e-5))
    assert half["share_window"] < 1.0
    assert half["annual_total"] > 0, "a 跑赢 b 时年化对数差必须为正，方向不许反"


def _top(code: str, industry: str, size: str, diff: float, missing: int) -> dict:
    return {"code": code, "name": code, "industry": industry, "size": size,
            "diff": diff, "missing_days": missing}


def test_judge_month_price_missing_beats_exposure():
    top = [_top("600001", "银行", "large", 0.006, 5)]
    verdict, evidence = npa.judge_month(
        0.010, [("600001", 0.006)], top, 12, {}, ["600001"], ["600002"], 5, 0)
    assert verdict == "price_data_missing"
    assert "600001" in evidence


def test_judge_month_no_missing_is_factor_exposure():
    top = [_top(n, "银行", "large", 0.002, 0) for n in ("600001", "600002", "600003")]
    verdict, _ = npa.judge_month(
        0.006, [("600001", 0.002), ("600002", 0.002), ("600003", 0.002)], top, 18, {},
        ["600001", "600004"], ["600002", "600005"], 0, 0)
    assert verdict == "factor_exposure"


def test_judge_month_dispersed_with_missing_stays_unknown():
    top = [_top(n, ind, sz, 0.0005, 0)
           for n, ind, sz in (("600001", "银行", "large"), ("600002", "医药", "mid"),
                              ("600003", "电子", "small"))]
    verdict, evidence = npa.judge_month(
        0.006, [("600001", 0.0005), ("600002", 0.0005), ("600003", 0.0005)], top, 12, {},
        ["600001"], ["600002"], 4, 0)
    assert verdict == "unknown", "有缺价、主要贡献票覆盖不足 50% 时不许硬凑成因子暴露"
    assert "无法判定" in evidence


def test_judge_month_needs_coverage_before_exposure_label():
    """同样 4/5 只同规模档，但覆盖只有 25% 差值 → 不许贴「规模集中」标签。"""
    top = [_top(f"60000{k}", ind, "large", 0.0005, 0)
           for k, ind in zip(range(1, 6), ("银行", "医药", "电子", "化工", "传媒"))]
    ranked = [(t["code"], t["diff"]) for t in top]
    verdict, _ = npa.judge_month(0.010, ranked, top, 12, {}, ["600001"], ["600002"], 2, 0)
    assert verdict == "unknown", "小额噪声下的同档集中不算暴露差异"


def test_judge_month_zero_diff_is_unknown():
    verdict, _ = npa.judge_month(0.0, [], [], 12, {}, [], [], 0, 0)
    assert verdict == "unknown"


# ---------------------------------------------------------------- 产物序列化（q-670）
def test_dump_records_per_line_round_trips_and_stays_compact():
    payload = {
        "meta": {"n_codes": 300, "shifts": [-3, 0, 3]},
        "gate": {"ok": True, "phases": [{"shift": -3, "ok": True}]},
        "verdict": {"code": "factor_exposure"},
        "phases": [
            {"shift": -3, "n_months": 17,
             "months": [{"label": f"2025-{i:02d}", "diff": -0.005} for i in range(1, 18)]},
            {"shift": 0, "n_months": 17, "months": []},
        ],
    }
    text = npa.dump_records_per_line(payload)
    assert json.loads(text) == payload, "逐条一行必须与 indent=2 逐键等价，不许丢键或改键序"
    assert list(json.loads(text)) == list(payload), "顶层键序必须保持"
    assert text.count("\n") <= 40, "17 个月 × 1 相位应压到 40 行内"


def test_real_artifact_dump_fits_artifact_hard_cap():
    """真实产物重排后必须落在生成物硬顶内，否则下次重跑又会造一条规模 FAIL。"""
    path = PROJECT_ROOT / "reports" / "neutral_phase_attrib_2026.json"
    if not path.exists():
        pytest.skip("历史产物不在本机")
    payload = json.loads(path.read_text(encoding="utf-8"))
    text = npa.dump_records_per_line(payload)
    assert json.loads(text) == payload

    sys.path.insert(0, str(PROJECT_ROOT / "ops"))
    import commit_scale  # noqa: E402

    lines = text.count("\n")
    res = commit_scale.evaluate(
        [{"path": "reports/neutral_phase_attrib_2026.json", "add": lines, "del": 0}])
    assert res["level"] == "PASS", f"重排后仍越线：{commit_scale.describe(res)}"
    assert lines < 200, f"逐条一行应远小于 2000 行硬顶，实际 {lines} 行"
