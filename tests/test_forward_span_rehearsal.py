"""tests/test_forward_span_rehearsal.py — q-523 跨度边界预演的单测。

覆盖：182/183/184 三档的 gate 翻转点、远端记录 5/10/20 日兑现与手算逐位一致、
backfill=1 不能冒充真实前瞻（跨度不得凭空成立）、跑预演前后生产台账字节不变、
CLI 退出码与 --json 结构。
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from scripts.forward_span_rehearsal import (
    CODES,
    PROD_LEDGER,
    expected_settlement,
    ledger_sha256,
    main,
    make_bars,
    run_case,
)


def test_span_boundary_flips_at_183():
    """182 天差一天不认；183/184 天才 PASS——判据直接取 check_forward 的结论。"""
    case_182 = run_case(182)
    assert case_182.gate == "MISSING"
    assert case_182.span == 182
    assert "182" in case_182.gate_evidence

    for span in (183, 184):
        case = run_case(span)
        assert case.gate == "PASS", case.problems
        assert case.span == span
        assert case.real_records == "PASS"


def test_remote_record_settles_all_horizons():
    """6 个月跨度末条记录在有后续行情时必须能平仓，且净收益与手算一致。"""
    for span in (183, 184):
        case = run_case(span)
        for horizon in (5, 10, 20):
            row = case.horizons[horizon]
            assert row["status"] == "closed", (span, horizon, row)
            assert row["days_held"] == horizon
            assert row["net_return"] is not None
            assert abs(row["net_return"] - row["manual_net"]) <= 1e-6
        assert case.ok, case.problems


def test_backfill_does_not_count_toward_span():
    """backfill=1 的 184 天跨度仍是 MISSING：跨度不能被补录记录撑起来。"""
    case = run_case(184, backfill=1)
    assert case.real_records == "MISSING"
    assert case.gate == "MISSING"
    assert case.problems


def test_production_ledger_untouched():
    """预演只写 tmp：生产台账 sha256 与 mtime 前后一致。"""
    before_sha = ledger_sha256()
    before_stat = PROD_LEDGER.stat() if PROD_LEDGER.exists() else None

    assert main([]) == 0

    assert ledger_sha256() == before_sha
    if before_stat is not None:
        after_stat = PROD_LEDGER.stat()
        assert after_stat.st_size == before_stat.st_size
        assert after_stat.st_mtime_ns == before_stat.st_mtime_ns


def test_cli_json_shape_and_bad_args(capsys):
    assert main(["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_ok"] is True
    assert payload["prod_ledger_sha_before"] == payload["prod_ledger_sha_after"]
    assert [c["span"] for c in payload["cases"]] == [182, 183, 184]
    assert payload["cases"][0]["gate"] == "MISSING"
    assert payload["cases"][1]["gate"] == "PASS"

    assert main(["--spans", "abc"]) == 2
    assert main(["--spans", "0"]) == 2


def test_manual_settlement_matches_entry_next_open():
    """手算口径自检：入场=trade_date 后第一个交易日开盘，出场=第 horizon 日收盘。"""
    frames = make_bars(date(2026, 1, 5))
    bars = frames[CODES[0]]
    result = expected_settlement(bars, "2026-01-05", 5)
    assert result["status"] == "closed"
    assert result["days_held"] == 5
    # 入场日必须严格晚于 trade_date
    assert result["entry_date"] > "2026-01-05"
