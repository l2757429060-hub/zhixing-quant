"""tests/test_paper_settle_dryrun.py — paper 台账 5 日结算口径预演（q-216）

守四件事：

1. `settled` 只在「入场后满 5 根 bar」置位：入场+4 必须还是 pending（已过 4），入场+5 才出数。
2. 覆盖率闸门卡在 80%：30 只里 24 只可定价就结算，23 只判 incomplete、不写绩效数字。
3. 成本口径与 q-190 对齐：13.615bp × 2 单位 Σ|Δw| = 27.230bp，台账平扣 13.0bp 少算 14.23bp
   （含卖出印花则少算 24.23bp）。
4. 预演不写正式台账：`reports/paper_ledger_2026.json` 与
   `data/reports/paper_ledger/paper_ledger.json` 跑前跑后 sha256 一致。
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("paper_settle_dryrun_under_test",
                                               ROOT / "research" / "paper_settle_dryrun.py")
dry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dry)

REAL_JSON = ROOT / "reports" / "paper_ledger_2026.json"
REAL_LEDGER = ROOT / "data" / "reports" / "paper_ledger" / "paper_ledger.json"

DATES = ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25",
         "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"


def _record(codes: list[str], signal: str = "2026-11-20") -> dict:
    return {"kind": "dryrun", "signal_date": signal,
            "picks": [{"code": c, "name": f"票{c}"} for c in codes]}


def _closes(series: dict[str, list[float]], dates: list[str] = DATES) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in series.items()},
                        index=pd.to_datetime(dates))


def test_settled_flips_only_after_five_bars():
    """入场 11-23；11-27（+4）pending，11-30（+5）settled，到期日就是 11-30。"""
    codes = ["000001", "300014"]
    closes = _closes({c: [10, 10, 10.5, 10.8, 10.9, 11.0, 11.2, 11.3] for c in codes})
    rec = _record(codes)

    at4 = dry.settle_at(rec, closes, "2026-11-27")
    assert at4["status"] == "pending"
    assert at4["reason"] == "还需 5 个交易日（已过 4）"
    assert at4["entry_date"] == "2026-11-23"

    at5 = dry.settle_at(rec, closes, "2026-11-30")
    assert at5["status"] == "settled"
    assert at5["exit_date"] == "2026-11-30"
    assert at5["n_priced"] == 2
    # 等权毛收益 = 11.2/10 - 1
    assert at5["gross_return"] == pytest.approx(0.12, abs=1e-9)

    # 截到更晚的日期，结果逐位不变（无未来函数）
    later = dry.settle_at(rec, closes, "2026-12-01")
    assert later["gross_return"] == at5["gross_return"]
    assert later["exit_date"] == at5["exit_date"]


def test_coverage_gate_is_exact_at_eighty_percent():
    """10 只 → 8 只可定价（80%）settled，7 只 incomplete。"""
    codes = [f"00000{i}" for i in range(1, 11)]
    base = [10, 10, 10, 10, 10, 10, 11, 11]
    series = {c: base for c in codes}
    closes = _closes(series)
    rec = _record(codes)

    need = math.ceil(10 * dry.pl.MIN_COVERAGE)
    assert need == 8

    ok = closes.copy()
    ok[codes[:10 - need]] = np.nan          # 8/10 可定价
    settled = dry.settle_at(rec, ok, "2026-11-30")
    assert settled["status"] == "settled" and settled["n_priced"] == 8

    bad = closes.copy()
    bad[codes[:10 - need + 1]] = np.nan     # 7/10 可定价
    incomplete = dry.settle_at(rec, bad, "2026-11-30")
    assert incomplete["status"] == "incomplete"
    assert incomplete["reason"].startswith("可定价 7/10")


def test_unit_cost_matches_q190_caliber():
    """预演时的台账平扣 13.0bp（冻结）；13.615bp×2 单位 = 27.230bp；差值 14.23bp（含印花 24.23bp）。"""
    row = dry.cost_row(0.05)
    assert dry.ROUND_TRIP_UNITS == 2.0 and dry.UNIT_COST_BP == 13.615
    assert dry.LEGACY_COST_BP == 13.0
    # 冻结值不随 pipeline 后续改动漂移；当前常量单独报，供报告标注
    assert row["pipeline_now_bp"] == pytest.approx(dry.pl.COST_ROUND_TRIP * 1e4)
    assert row["unit_net"] == pytest.approx(0.05 - 0.0027230, abs=1e-12)
    assert row["unit_stamp_net"] == pytest.approx(0.05 - 0.0037230, abs=1e-12)
    assert row["pipeline_vs_unit_bp"] == pytest.approx(14.23, abs=1e-9)
    assert row["pipeline_vs_stamp_bp"] == pytest.approx(24.23, abs=1e-9)


def test_future_calendar_flips_on_1214():
    """真实记录 12-04：12-11 仍 pending（已过 4），12-14 才 settled。"""
    codes = ["000001", "300014"]
    closes = _closes({c: [10, 10, 10, 10, 10, 10, 10] for c in codes},
                     DATES[:6] + ["2026-12-04"])
    frame = dry.extend_weekdays(closes, "2026-12-07", "2026-12-14")
    rec = _record(codes, signal="2026-12-04")

    rows = {r["as_of"]: r["item"] for r in dry._future_calendar(rec, frame)}
    assert rows["2026-12-11"]["status"] == "pending"
    assert rows["2026-12-11"]["reason"] == "还需 5 个交易日（已过 4）"
    assert rows["2026-12-14"]["status"] == "settled"
    assert rows["2026-12-14"]["exit_date"] == "2026-12-14"


def test_real_run_leaves_ledgers_untouched(tmp_path):
    """预演只读：报告写 tmp，两张真实台账 sha256 不变。"""
    before = {p: _sha(p) for p in (REAL_JSON, REAL_LEDGER)}
    out = tmp_path / "paper_settle_dryrun.md"
    rc = dry.main(["--out", str(out)])
    assert rc == 0
    assert out.exists() and "首个 5 日兑现前的结算口径预演" in out.read_text(encoding="utf-8")
    assert {p: _sha(p) for p in (REAL_JSON, REAL_LEDGER)} == before
