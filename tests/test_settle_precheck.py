"""tests/test_settle_precheck.py — paper 结算预检（q-752）

守四件事（accept 里的四个情形）+ 两个日期口径：
1. 可结算：入场/到期两根 bar 都有 → 逐票「可结算」、闸门 PASS。
2. 缺日线：`data` 里没有该票文件 → 该票单独报「缺日线」，不是静默剔除。
3. 缺票：票在名单里但到期日没有 bar（最常见）→「缺到期 bar」，覆盖率跌破 80% 判缺件。
4. 空账本：没有记录可预检 → rc=0、输出「空账本」，不当成错误。
5. 日历错位：实际第 5 根 bar 与预期/工作日投影对不上要标出来。
6. 未到期：第 5 根 bar 还没出现时是 not_yet，不能报缺件。
另有一条集成测试：`--rehearse` rc=0 且只读（台账 sha256 不变）。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("settle_precheck_under_test",
                                               ROOT / "ops" / "settle_precheck.py")
pre = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pre)

REAL_JSON = ROOT / "reports" / "paper_ledger_2026.json"

# 信号 11-20 → 入场 11-23 → 第 5 根 bar = 11-30（与 q-216 预演同一窗口）
DATES = ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25",
         "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01"]
SIGNAL = "2026-11-20"
ENTRY = pd.Timestamp("2026-11-23")
EXIT5 = pd.Timestamp("2026-11-30")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"


def _record(codes: list[str], signal: str = SIGNAL) -> dict:
    return {"kind": "test", "signal_date": signal,
            "picks": [{"code": c, "name": f"票{c}", "score": 0.5} for c in codes]}


def _closes(series: dict[str, list[float]], dates: list[str] = DATES) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in series.items()},
                        index=pd.to_datetime(dates))


# ---------- 1. 可结算 ----------

def test_settleable_when_both_bars_present():
    codes = ["000001", "300014", "600000"]
    closes = _closes({c: [10, 10, 10.2, 10.4, 10.5, 10.6, 11.0, 11.1] for c in codes})
    item = pre.check_horizon(_record(codes), closes, 5)

    assert item["status"] == "ready"
    assert item["entry_date"] == "2026-11-23" and item["exit_date"] == "2026-11-30"
    assert item["n_settleable"] == 3 and item["counts"] == {pre.OK: 3}
    assert item["gate_pass"] is True
    # 等权口径同 settle：11.0/10 - 1 = 10%
    assert item["verdicts"][0]["ret"] == pytest.approx(0.10, abs=1e-9)
    assert item["calendar"]["actual_exit_gap"] == 0
    assert item["calendar"]["flag"] is None


# ---------- 2. 缺日线 ----------

def test_missing_daily_file_reported_as_no_series():
    codes = ["000001", "300014", "600000"]
    # 600000 在名单里但 data 里没有它的列
    closes = _closes({"000001": [10] * 8, "300014": [10] * 8})
    item = pre.check_horizon(_record(codes), closes, 5)

    verdicts = {v["code"]: v for v in item["verdicts"]}
    assert verdicts["600000"]["verdict"] == pre.NO_SERIES
    assert "日线" in verdicts["600000"]["detail"]
    assert item["n_settleable"] == 2
    assert item["counts"] == {pre.OK: 2, pre.NO_SERIES: 1}
    # 3 只缺 1 只 → 2/3 < 80% → 缺件（不是静默按 0 收益算）
    assert item["status"] == "short" and item["gate_pass"] is False


# ---------- 3. 缺票（到期日无 bar）与 80% 闸门 ----------

def test_missing_exit_bar_gate_flips_at_eighty_percent():
    codes = [f"00000{i}" for i in range(1, 11)]
    base = [10, 10, 10, 10, 10, 10, 11, 11]
    closes = _closes({c: base for c in codes})
    rec = _record(codes)

    assert pre.check_horizon(rec, closes, 5)["min_needed"] == 8

    drop2 = closes.copy()
    drop2.loc[EXIT5, codes[:2]] = np.nan           # 8/10 可定价
    ok = pre.check_horizon(rec, drop2, 5)
    assert ok["status"] == "ready" and ok["n_settleable"] == 8
    assert {v["code"] for v in ok["verdicts"] if v["verdict"] == pre.NO_EXIT_BAR} == set(codes[:2])
    assert "无 bar" in next(v["detail"] for v in ok["verdicts"] if v["verdict"] == pre.NO_EXIT_BAR)

    drop3 = closes.copy()
    drop3.loc[EXIT5, codes[:3]] = np.nan           # 7/10 可定价
    bad = pre.check_horizon(rec, drop3, 5)
    assert bad["status"] == "short" and bad["gate_pass"] is False
    assert bad["n_settleable"] == 7 and bad["counts"][pre.NO_EXIT_BAR] == 3


def test_missing_entry_bar_is_its_own_verdict():
    codes = ["000001", "300014"]
    closes = _closes({c: [10] * 8 for c in codes})
    closes.loc[ENTRY, "300014"] = np.nan            # 入场日停牌、到期日有
    item = pre.check_horizon(_record(codes), closes, 5)
    v = next(x for x in item["verdicts"] if x["code"] == "300014")
    assert v["verdict"] == pre.NO_ENTRY_BAR
    assert "2026-11-23" in v["detail"]


# ---------- 4. 空账本 ----------

def test_empty_ledger_is_ok_not_error(tmp_path, capsys):
    ledger = tmp_path / "empty_ledger.json"
    ledger.write_text(json.dumps({"version": 1, "records": []}), encoding="utf-8")

    rc = pre.main(["--ledger", str(ledger), "--horizons", "5"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "空账本" in out
    payload = pre.precheck(ledger, ROOT / "data", horizons=(5,))
    assert payload["summary"]["records"] == 0


def test_missing_ledger_file_is_rc2(tmp_path):
    assert pre.main(["--ledger", str(tmp_path / "nope.json"), "--horizons", "5"]) == 2


# ---------- 5. 日历错位 ----------

def test_calendar_offset_flagged_when_exit_date_differs():
    codes = ["000001"]
    closes = _closes({c: [10] * 8 for c in codes})
    item = pre.check_horizon(_record(codes), closes, 5, expect_exit="2026-12-01")
    assert item["status"] == "ready"
    assert item["calendar"]["actual_exit"] == "2026-11-30"
    assert item["calendar"]["flag"] == "预期日期不符"


def test_holiday_gap_is_reported_but_not_a_fail():
    codes = ["000001"]
    # 11-30 缺（节假日/停市），第 6 根 bar 落在 12-01 → 实际到期日比工作日投影晚 1 天
    dates = ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25",
             "2026-11-26", "2026-11-27", "2026-12-01"]
    closes = _closes({c: [10, 10, 10.2, 10.4, 10.5, 10.6, 11.0] for c in codes}, dates)
    item = pre.check_horizon(_record(codes), closes, 5)
    assert item["exit_date"] == "2026-12-01"
    assert item["calendar"]["actual_exit_gap"] == 1
    assert "节假日" in item["calendar"]["note"]
    assert item["calendar"]["flag"] is None


# ---------- 6. 未到期 ----------

def test_not_yet_before_fifth_bar_with_gap_flag():
    codes = ["000001"]
    # 入场 11-23 后只有 3 根，且行情末日 12-18 已在工作日投影 11-30 之后 → 标行情缺口
    dates = ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-12-18"]
    closes = _closes({c: [10] * len(dates) for c in codes}, dates)
    item = pre.check_horizon(_record(codes), closes, 5)

    assert item["status"] == "not_yet"
    assert item["passed"] == 4 and item["needed"] == 1
    assert item["calendar"]["projected_exit"] == "2026-11-30"
    assert item["calendar"]["flag"] == "行情缺口"


def test_strict_returns_one_when_not_yet(capsys):
    # 真实台账（信号 12-04）在行情只到 12-04 时是 no_entry，--strict 必须 rc=1（到点告警不能沉默）
    rc = pre.main(["--ledger", str(REAL_JSON), "--data", str(ROOT / "data"),
                   "--asof", "2026-12-04", "--strict", "--horizons", "5"])
    assert rc == 1
    assert "STRICT" in capsys.readouterr().out


# ---------- 集成：预演只读且全 PASS ----------

def test_rehearse_passes_and_leaves_ledger_untouched(tmp_path):
    before = _sha(REAL_JSON)
    md = tmp_path / "settle_precheck_dryrun.md"

    rc = pre.main(["--rehearse", "--md", str(md)])

    assert rc == 0
    text = md.read_text(encoding="utf-8")
    assert "12-14 置位且到期日=12-14" in text
    gate_section = text.split("守门（全 PASS 才算预演通过）")[-1]
    assert "| FAIL |" not in gate_section and gate_section.count("| PASS |") >= 5
    assert _sha(REAL_JSON) == before


def test_asof_and_extend_to_give_1214_settleable():
    payload = pre.precheck(REAL_JSON, ROOT / "data", asof="2026-12-14",
                           extend_to="2026-12-14", horizons=(5,), expect_exit="2026-12-14")
    item = payload["records"][0]["horizons"]["5"]
    assert item["status"] == "ready"
    assert item["exit_date"] == "2026-12-14"
    assert payload["input"]["synthetic"] is True
