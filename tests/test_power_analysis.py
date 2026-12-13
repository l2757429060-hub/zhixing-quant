"""tests/test_power_analysis.py — 功效/样本量诊断（q-227）。

守五件事：
1. 公式对齐：t = IR√n，n(t→1.96)=(1.96/IR)²、n(80%)=((1.96+0.8416)/IR)²，
   不把「显著」和「80% 把握」混成一个数。
2. 方向不为正（IR≤0）时返回哨兵 10^6，而不是负样本量或 inf 崩掉。
3. 成本档只平移均值、不动波动：13.615bp 档的月均比 16bp 档高
   `turnover_sum*(0.0016-0.0013615)/12`，所需月份相应变少但不改变量级。
4. 6 个月窗口最小可判 IR：0.800/月、年化 2.77。
5. 只读 alpha_power 台账：跑前跑后 sha256 一致；报告必须写样本内、promotion_allowed=false。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from research import power_analysis as pa

ROOT = Path(__file__).resolve().parents[1]
REAL_ALPHA = ROOT / "reports" / "alpha_power_2026.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _payload(months: list[float], turnover: float = 33.4192) -> dict:
    return {
        "meta": {"run_at": "2026-12-06T15:34:17+08:00"},
        "cost": {"turnover_sum": turnover, "current_cost_bp": 16.0, "breakeven_bp": 25.8},
        "monthly": [{"month": f"2025-{i:02d}", "excess": x} for i, x in enumerate(months, start=1)],
        "conclusion": [],
    }


def _write(tmp: Path, months: list[float], turnover: float = 33.4192) -> Path:
    p = tmp / "alpha.json"
    p.write_text(json.dumps(_payload(months, turnover), ensure_ascii=False), encoding="utf-8")
    return p


# ── 公式 ────────────────────────────────────────────────────────────────────

def test_t_and_ir_from_series():
    xs = [0.01, -0.01, 0.01, -0.01, 0.02, -0.02]
    m, sd = pa.mean_sd(xs)
    assert m == pytest.approx(0.0, abs=1e-12)
    assert sd > 0
    assert pa.t_stat(xs) == pytest.approx(0.0, abs=1e-12)
    assert pa.ir_monthly(0.003, 0.03) == pytest.approx(0.1, abs=1e-12)


@pytest.mark.parametrize("ir,want", [(0.1, 385), (0.075, 683), (0.26, 57)])
def test_months_for_t_matches_formula(ir, want):
    assert pa.months_for_t(ir * 0.03, 0.03) == want


@pytest.mark.parametrize("ir,want", [(0.1, 785), (0.075, 1396)])
def test_months_for_power_uses_both_z(ir, want):
    assert pa.months_for_power(ir * 0.03, 0.03) == want


def test_non_positive_ir_returns_sentinel():
    assert pa.months_for_t(-0.001, 0.03) == 10 ** 6
    assert pa.months_for_power(0.0, 0.03) == 10 ** 6


def test_min_detectable_ir_in_six_months():
    got = pa.min_detectable_ir(6)
    assert got["monthly"] == pytest.approx(1.959964 / 6 ** 0.5, abs=1e-12)
    assert got["monthly"] == pytest.approx(0.800, abs=1e-3)
    assert got["annual"] == pytest.approx(0.800 * 12 ** 0.5, abs=2e-3)


# ── 成本档 ──────────────────────────────────────────────────────────────────

def test_cost_rows_shift_mean_not_sd():
    # 波动按真实量级（0.03/月）构造，否则 IR 过大两档都会落在「1 个月」上看不出差别
    xs = [0.002725 + (0.03 if i % 2 else -0.03) for i in range(17)]
    rows = pa.cost_rows(xs, 33.4192)
    cur, new = rows
    assert cur["sd_monthly"] == new["sd_monthly"]
    delta = new["mean_monthly"] - cur["mean_monthly"]
    assert delta == pytest.approx(33.4192 * (0.0016 - 0.0013615) / 12, abs=1e-12)
    assert new["mean_monthly"] > cur["mean_monthly"]
    assert new["months_to_t196"] < cur["months_to_t196"]


# ── 全流程与报告 ────────────────────────────────────────────────────────────

def test_run_reproduces_real_stats_and_writes_report(tmp_path: Path):
    before = _sha(REAL_ALPHA)
    res = pa.run(REAL_ALPHA)
    assert _sha(REAL_ALPHA) == before, "本模块只读 alpha_power 台账"
    assert res["n_months"] == 17
    assert res["sample_t"] == pytest.approx(0.309, abs=0.002)
    cur, new = res["rows"]
    assert cur["months_to_t196"] == 684
    assert new["months_to_t196"] == 442
    assert res["window_min_ir"]["annual"] == pytest.approx(2.77, abs=0.01)

    text = pa.render(res)
    assert "promotion_allowed=false" in text
    assert "不是未来收益预测" in text
    assert "| 16bp" in text and "| 13.615bp" in text
    assert "684" in text and "442" in text

    out = tmp_path / "power.md"
    assert pa.main(["--alpha", str(REAL_ALPHA), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# 超额显著性的样本量与功效")


def test_run_rejects_missing_turnover(tmp_path: Path):
    p = _write(tmp_path, [0.01, -0.01, 0.02], turnover=0.0)
    with pytest.raises(ValueError):
        pa.run(p)
