"""q-622 守门：两把尺子（26.1bp/单位 与 61.96bp/轮）下的 10 万/15 万本金余量。

机制用合成 payload 验证（不依赖上游重跑）；末尾一条读真实 json，只核对
「表里的数 = json 的数」，源数据重跑后自动跟着变。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import cost_margin_two_rulers as cmr  # noqa: E402

REAL_JSON = ROOT / "reports" / "small_capital_breakeven_2026.json"


def _payload(monthly_100k: float = 63.60, monthly_150k: float = 53.63,
             quarterly_100k: float = 67.73, quarterly_150k: float = 57.58) -> dict:
    def row(cap: float, total: float) -> dict:
        return {"capital_yuan": int(cap), "total_bp": total}

    return {
        "meta": {"run_at": "2026-12-07T11:55:54+08:00", "window": ["2025-07-01", "2026-12-04"],
                 "n_codes": 300, "top_n": 30},
        "current_caliber": {"unit_bp": 13.615, "round_bp": 27.23,
                            "yardstick_gap_bp": 9.76},
        "periods": [
            {"period_months": 1, "breakeven_round_bp": 61.96, "breakeven_unit_bp": 30.98,
             "rows": [row(100_000, monthly_100k), row(150_000, monthly_150k)]},
            {"period_months": 3, "breakeven_round_bp": 244.21, "breakeven_unit_bp": 122.11,
             "rows": [row(100_000, quarterly_100k), row(150_000, quarterly_150k)]},
        ],
    }


def test_ruler_conversion() -> None:
    """26.1bp/单位 ↔ 52.2bp/轮；61.96bp/轮 ↔ 30.98bp/单位，两把尺子各自自洽。"""
    src = _payload()
    monthly = cmr.ruler_breakevens(src, 1)
    assert monthly["legacy"]["round_bp"] == 52.2
    assert monthly["legacy"]["unit_bp"] == 26.1
    assert monthly["main"]["round_bp"] == 61.96
    assert monthly["main"]["unit_bp"] == 30.98
    assert cmr.LEGACY_ROUND_BP == pytest.approx(cmr.LEGACY_UNIT_BP * 2.0)
    # 季度只有主口径尺子（历史尺子建在月度网格）
    quarterly = cmr.ruler_breakevens(src, 3)
    assert "legacy" not in quarterly
    assert quarterly["main"]["round_bp"] == 244.21


def test_100k_margins_two_rulers() -> None:
    """10 万：主口径 −1.64bp（越界），历史尺子 −11.40bp；等于上游 overshoot 字段取反。"""
    rows = cmr.build_rows(_payload())
    assert cmr.ruler_margin(rows, 1, 100_000, "main") == pytest.approx(-1.64, abs=0.01)
    assert cmr.ruler_margin(rows, 1, 100_000, "legacy") == pytest.approx(-11.40, abs=0.01)
    # 同一条真实费率 63.60bp，换尺子只差打平点本身 9.76bp
    gap = cmr.ruler_margin(rows, 1, 100_000, "main") - cmr.ruler_margin(rows, 1, 100_000, "legacy")
    assert gap == pytest.approx(9.76, abs=0.01)


def test_150k_margins_two_rulers() -> None:
    """15 万：主口径回到余量 +8.33bp，历史尺子仍微越界 −1.43bp。"""
    rows = cmr.build_rows(_payload())
    assert cmr.ruler_margin(rows, 1, 150_000, "main") == pytest.approx(8.33, abs=0.01)
    assert cmr.ruler_margin(rows, 1, 150_000, "legacy") == pytest.approx(-1.43, abs=0.01)
    verdicts = {(r["period_months"], r["capital_yuan"], r["ruler"]): r["verdict"] for r in rows}
    assert verdicts[(1, 150_000, "main")] == "余量"
    assert verdicts[(1, 150_000, "legacy")] == "越界"


def test_legacy_claim_is_unit_mixup() -> None:
    """「27.2 对 26.1 = −1.1bp」判为单位错配；同口径应为余量 +24.97bp/轮。"""
    got = cmr.legacy_claim_recheck()
    assert got["claimed_unit_mix"] is True
    assert got["margin_round_bp"] == pytest.approx(24.97, abs=0.01)
    assert got["margin_unit_bp"] == pytest.approx(12.485, abs=0.01)
    # 旧说法符号相反：它是 −1.1，同口径是正余量
    assert got["margin_round_bp"] > 0 > got["claimed_gap_bp"]
    assert "单位错配" in got["verdict"]


def test_margin_yuan_arithmetic() -> None:
    """元口径：bp 乘本金除以 1e4；10 万历史尺子每轮 −114 元，15 万主口径 +124.95 元。"""
    rows = cmr.build_rows(_payload())
    assert cmr.margin_yuan(rows, 1, 100_000, "legacy") == pytest.approx(-114.0, abs=0.01)
    assert cmr.margin_yuan(rows, 1, 150_000, "main") == pytest.approx(124.95, abs=0.01)
    assert cmr.margin_yuan(rows, 1, 100_000, "main") == pytest.approx(-16.4, abs=0.01)


def test_quarterly_uses_its_own_breakeven() -> None:
    """季度打平点 244.21bp/轮（不是月度 61.96），余量必须是 +176.48bp。"""
    rows = cmr.build_rows(_payload())
    assert cmr.ruler_margin(rows, 3, 100_000, "main") == pytest.approx(176.48, abs=0.01)
    assert cmr.ruler_margin(rows, 3, 150_000, "main") == pytest.approx(186.63, abs=0.01)


def test_csv_regeneration_byte_identical(tmp_path: Path) -> None:
    """同一上游两次落盘，CSV 逐字节相同（可引用表的前提）。"""
    a_csv, a_md = tmp_path / "a.csv", tmp_path / "a.md"
    b_csv, b_md = tmp_path / "b.csv", tmp_path / "b.md"
    res_a = cmr.build(csv_path=a_csv, md_path=a_md)
    res_b = cmr.build(csv_path=b_csv, md_path=b_md)
    assert a_csv.read_bytes() == b_csv.read_bytes()
    assert res_a["csv_sha256"] == res_b["csv_sha256"]
    assert hashlib.sha256(a_csv.read_bytes()).hexdigest() == res_a["csv_sha256"]
    # md 只有生成时间一行会变，其余逐行相同
    keep = [ln for ln in a_md.read_text(encoding="utf-8").splitlines() if not ln.startswith("> 生成时间")]
    keep_b = [ln for ln in b_md.read_text(encoding="utf-8").splitlines() if not ln.startswith("> 生成时间")]
    assert keep == keep_b


def test_missing_source_returns_rc2(tmp_path: Path) -> None:
    """上游缺失时明确 FAIL + rc=2，不产半张表。"""
    rc = cmr.main(["--source", str(tmp_path / "nope.json"),
                   "--csv", str(tmp_path / "x.csv"), "--md", str(tmp_path / "x.md")])
    assert rc == 2
    assert not (tmp_path / "x.csv").exists()


@pytest.mark.skipif(not REAL_JSON.exists(), reason="上游落盘缺失")
def test_real_source_matches_committed_numbers() -> None:
    """真机：真实 json 下 10 万/15 万四个余量与已发布报告一致（漂移即红）。"""
    src = cmr.load_source(REAL_JSON)
    rows = cmr.build_rows(src)
    expected = {(1, 100_000, "main"): -1.64, (1, 100_000, "legacy"): -11.40,
                (1, 150_000, "main"): 8.33, (1, 150_000, "legacy"): -1.43}
    for key, want in expected.items():
        assert cmr.ruler_margin(rows, *key) == pytest.approx(want, abs=0.01), key
    assert float(src["current_caliber"]["yardstick_gap_bp"]) == pytest.approx(9.76, abs=0.01)
    assert cmr.legacy_claim_recheck()["margin_round_bp"] == pytest.approx(24.97, abs=0.01)
