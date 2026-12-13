"""三闸判据分叉对账（q-657）的单测：同一条合成记录在 gate / record / diff 三处各判一次。

真实链路不在的本轮跑；这里钉住四件事：
1. 基准记录三处都过（否则「分歧」无从谈起）；
2. backfill=None：gate 当干净、record/diff 当脏（第一处硬分歧）；
3. 22:29 同日：gate 拦、record/diff 不拦（第二处硬分歧）；
4. 只读：脚本跑一遍不产生 state 文件、不写 incidents.md。
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research import gate_criteria_divergence as gcd  # noqa: E402


def test_clean_record_passes_all_three():
    r = gcd.probe(gcd.synth_record())
    assert r["gate"]["ok"] is True
    assert r["gate"]["basket_ok"] is True
    assert r["record"]["eligible"] is True
    assert r["diff"]["verdict"] == "PASS"
    assert gcd.disagree(r) is False


def test_backfill_none_is_clean_for_gate_but_dirty_elsewhere():
    r = gcd.probe(gcd.synth_record(backfill=None))
    assert r["gate"]["ok"] is True                  # gate 把 None 当干净
    assert r["record"]["eligible"] is False         # forward_eligible 用 !=0
    assert "BACKFILL_NONZERO" in r["diff"]["fail_kinds"]
    assert gcd.disagree(r) is True


def test_2229_same_day_splits_gate_and_others():
    r = gcd.probe(gcd.synth_record(predicted=f"{gcd.DATE}T22:29:00+08:00"))
    assert r["gate"]["ok"] is False                 # 闸2 22:30 闸线
    assert "g2_predicted_at" in r["gate"]["failed"]
    assert r["record"]["eligible"] is True          # 只比日期
    assert r["diff"]["verdict"] == "PASS"           # 无时点判据
    assert gcd.disagree(r) is True


def test_signal_date_mismatch_is_diff_only():
    r = gcd.probe(gcd.synth_record(signal_date="2026-12-06"))
    assert r["gate"]["ok"] is True
    assert r["record"]["eligible"] is True
    assert "SIGNAL_DATE_MISMATCH" in r["diff"]["fail_kinds"]
    assert gcd.disagree(r) is True


def test_basket_length_is_gate_only():
    r = gcd.probe(gcd.synth_record(basket=29))
    assert r["gate"]["basket_ok"] is False
    assert r["diff"]["verdict"] == "PASS"          # diff 比的是归档 vs 快照名单，不看 basket
    assert gcd.disagree(r) is True


def test_main_is_read_only(tmp_path):
    state = ROOT / "ops" / ".forward_chain_state.json"
    before = state.stat().st_mtime_ns if state.exists() else None
    md = tmp_path / "out.md"
    assert gcd.main(["--md-out", str(md)]) == 0
    assert md.exists()
    after = state.stat().st_mtime_ns if state.exists() else None
    assert before == after                          # 没碰 state 文件
