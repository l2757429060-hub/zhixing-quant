"""tests/test_forward_settle_preview.py — 结算对照表骨架/自动填数（q-480）

守四件事：

1. 未到期时 realized 列必须是 `pending`（不是 0、不是数字），原因只出现一次而不是每行一遍；
2. 行情补到到期日后，**同一函数**自动填出逐票 realized，且组合毛均值与
   `pipeline.paper_ledger.settle` 逐位一致（不另立一套结算逻辑）；
3. 计划日期跟台账口径走：信号日 2026-12-04 → 入场 2026-12-07 → 5 日 2026-12-14、
   20 日 2027-01-05；且真跑 `settle` 时 exit_date 与计划一致；
4. 跑 `main` 只写目标 md，真实 paper/forward 台账 sha256 不变。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("forward_settle_preview_under_test",
                                               ROOT / "scripts" / "forward_settle_preview.py")
preview = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(preview)

from pipeline import paper_ledger as pl  # noqa: E402

REAL_LEDGER = Path(pl.DEFAULT_LEDGER)
REAL_FORWARD = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
CODES = ("000001", "000002", "000003")


def _record(signal: str = "2026-11-20") -> dict:
    return {"kind": "test", "signal_date": signal,
            "picks": [{"code": c, "name": f"票{c[-1]}", "score": 0.9 - 0.1 * i}
                      for i, c in enumerate(CODES)]}


def _closes(start: str, end: str, codes=CODES) -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    data = {}
    for k, code in enumerate(codes):
        data[code] = [10.0 * (1.0 + 0.005 * (k + 1) * i) for i in range(len(dates))]
    return pd.DataFrame(data, index=dates)


def _plan(signal: str, horizon: int) -> dict:
    cal = preview._load_calendar_module()
    return {p["horizon"]: p for p in preview.planned_rows(cal, signal, (horizon,))}[horizon]


def test_pending_rows_have_no_numbers_and_reason_once():
    record = _record()
    closes = _closes("2026-11-20", "2026-11-26")          # 入场 11-23 有 bar，到期 11-30 没有
    block = preview.block_for(record, closes, 5, _plan("2026-11-20", 5))
    assert block["verdict"]["status"] == "pending"
    assert "还需" in block["pending_reason"]
    assert all(r["realized"] is None and r["excess"] is None for r in block["rows"])
    md = preview.render(record, [block], {"records": []}, [], "2026-12-07T00:00:00+08:00")
    body = [ln for ln in md.splitlines() if ln.startswith("| 1 |") or ln.startswith("| 2 |")]
    assert body and all(ln.split("|")[7].strip() == "pending" for ln in body)
    assert md.count("全表 pending 原因") == 1


def test_auto_fill_matches_real_settle_after_maturity():
    record = _record()
    plan = _plan("2026-11-20", 5)
    closes = _closes("2026-11-20", plan["settle_date"])    # 到期日有 bar
    block = preview.block_for(record, closes, 5, plan)
    verdict = pl.settle(record, closes, horizons=(5,))["5"]
    assert verdict["status"] == "settled"
    assert verdict["exit_date"] == plan["settle_date"]
    assert block["verdict"]["gross_return"] == verdict["gross_return"]
    for r in block["rows"]:
        expected = closes[r["code"]].loc[plan["settle_date"]] / closes[r["code"]].loc[plan["entry_date"]] - 1
        assert r["realized"] == pytest_approx(expected)
        assert r["excess"] == pytest_approx(expected - verdict["gross_return"])
    md = preview.render(record, [block], {"records": []}, [], "2026-12-07T00:00:00+08:00")
    body = [ln for ln in md.splitlines() if ln.startswith("| 1 |")]
    assert body and "%" in body[0].split("|")[7]
    assert "全表 pending 原因" not in md


def test_planned_dates_follow_ledger_convention():
    plans = {p["horizon"]: p for p in preview.planned_rows(preview._load_calendar_module(), "2026-12-04")}
    assert plans[5]["entry_date"] == "2026-12-07"
    assert plans[5]["settle_date"] == "2026-12-14"
    assert plans[20]["settle_date"] == "2027-01-05"
    # 台账 settle 用 entry_i + horizon：补到 12-14 时 5 日必须落在 12-14
    closes = _closes("2026-12-04", "2026-12-14")
    verdict = pl.settle(_record("2026-12-04"), closes, horizons=(5,))["5"]
    assert verdict["entry_date"] == plans[5]["entry_date"]
    assert verdict["exit_date"] == plans[5]["settle_date"]


def test_main_only_writes_target_md(tmp_path):
    before = {p: preview._sha(p) for p in (REAL_LEDGER, REAL_FORWARD)}
    out = tmp_path / "preview.md"
    rc, info = preview.run(None, out, (5, 20))
    assert rc == 0 and out.exists()
    assert all(ok for _, ok, _ in info["checks"])
    assert {p: preview._sha(p) for p in (REAL_LEDGER, REAL_FORWARD)} == before
    assert "pending" in out.read_text(encoding="utf-8")


def test_main_fills_realized_when_bars_reach_settle_date(tmp_path):
    """端到端：把行情补到 12-14（tmp 数据目录），同一条命令必须自己填出 30 只的 realized。"""
    ledger = json.loads(REAL_LEDGER.read_text(encoding="utf-8"))
    codes = [p["code"] for p in ledger["records"][-1]["picks"]]
    data_dir = tmp_path / "data"
    dates = pd.bdate_range("2026-12-07", "2026-12-14")
    for k, code in enumerate(codes):
        folder = data_dir / code[:2]
        folder.mkdir(parents=True, exist_ok=True)
        lines = ["date,open,close"]
        for i, d in enumerate(dates):
            close = round(10.0 * (1.0 + 0.002 * (k + 1) * i), 4)
            lines.append(f"{d.date().isoformat()},{close},{close}")
        (folder / f"{code}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    before = preview._sha(REAL_LEDGER)
    out = tmp_path / "preview.md"
    rc, info = preview.run(None, out, (5,), str(data_dir))
    md = out.read_text(encoding="utf-8")
    block = info["blocks"][0]
    assert rc == 0 and block["status"] == "settled"
    assert preview._sha(REAL_LEDGER) == before
    body = [ln for ln in md.splitlines() if ln.startswith("| 1 |")]
    assert body and "%" in body[0].split("|")[7]
    assert "全表 pending 原因" not in md


def pytest_approx(value: float):
    import pytest
    return pytest.approx(value, abs=1e-12)
