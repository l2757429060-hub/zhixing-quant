"""paper 结算日历（q-252）：节点算法、与预演对账、只读性。

守五件事：
1. 入场日 = 信号日的**下一个**交易日（信号日自己不能被算进去，这个 off-by-one
   是 2026-12-07 首跑时真实踩到的：算成 12-04 入场会让 5 日节点落到 12-11）；
2. 第 N 根 bar = 入场后第 N 个工作日：12-07 入场 → 5 日 12-14、20 日 2027-01-04；
3. 扣元旦（`--apply-holidays`）后第 20 根 bar 顺延到 2027-01-05——差异要能被看见，
   而不是悄悄改口径；
4. 与 `paper_settle_dryrun_2026.md §四.3` 的两个节点对账 PASS；
5. 只读：跑前跑后台账 sha256 不变。
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from scripts import paper_calendar as pc

LEDGER = Path(pc.LEDGER)


def test_next_trading_day_is_strictly_after_signal():
    assert pc.next_trading_day(date(2026, 12, 4)) == date(2026, 12, 7)   # 周五 → 下周一
    assert pc.next_trading_day(date(2026, 12, 5)) == date(2026, 12, 7)   # 周六
    assert pc.next_trading_day(date(2026, 12, 7)) == date(2026, 12, 8)   # 周一 → 周二


def test_nth_trading_day_nodes_match_dryrun():
    entry = date(2026, 12, 7)
    assert pc.nth_trading_day(entry, 5) == date(2026, 12, 14)
    assert pc.nth_trading_day(entry, 20) == date(2027, 1, 4)
    assert pc.nth_trading_day(entry, 0) == entry


def test_holiday_shift_is_visible_not_silent():
    entry = date(2026, 12, 7)
    assert pc.nth_trading_day(entry, 20, apply_holidays=True) == date(2027, 1, 5)
    assert pc.nth_trading_day(entry, 5, apply_holidays=True) == date(2026, 12, 14)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.skipif(not LEDGER.exists(), reason="本地没有 paper 台账")
def test_reconciles_with_dryrun_and_is_read_only(tmp_path):
    before = _sha(LEDGER)
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    rows, by_day = pc.build_calendar(ledger)
    checks = pc.reconcile(rows)
    assert all(ok for _, _, _, ok in checks), checks
    # 每个节点都落到聚合计里，票数等于名单长度
    for r in rows:
        assert date.fromisoformat(r["node"]) in by_day
        assert r["n_picks"] == len(ledger["records"][0]["picks"])
    assert _sha(LEDGER) == before


def test_missing_ledger_returns_rc2(tmp_path):
    missing = tmp_path / "nope.json"
    assert pc.main(["--ledger", str(missing), "--check"]) == 2
