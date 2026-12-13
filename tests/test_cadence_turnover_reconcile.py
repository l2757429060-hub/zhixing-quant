"""q-478：cadence 双档换手 vs paper_ledger 结算换手对账脚本的单测。

对账最容易犯的四个错，各有一组用例钉住：

1. 把「本期没有 cadence_obs」和「本期只有建仓、期内没换仓」混成一类——
   前者不可判（null），后者是换手 0（建仓日 null 不摊进来）；
2. 拿 paper 首条记录的 0 当「没换手」——首条没有前序名单，重叠换手必须 null；
3. 把 paper 的结算单位（2.0/条：买 + 到期清仓）当成换手误差——
   它和重叠换手之差是结构，不是数据错误；
4. 名单只数不足（夹具/降级行）还去算重合率结论。

另加：落盘换手与名单进出一致性校验、报告必带重算命令、CLI 只读不改台账。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pipeline.forward_ledger import build_cadence_observation
from scripts import cadence_turnover_reconcile as ctr
from scripts import cadence_turnover_report as ctrp


def _codes(start: int, n: int = 30) -> list[str]:
    return [f"{start + i:06d}" for i in range(n)]


A = _codes(1)
B_HALF = _codes(1, 15) + _codes(31, 15)   # 换掉一半：15 进 15 出 → 1.0
C_ALL = _codes(51)                        # 30 只全换 → 2.0


def _consensus(rows: list[str]) -> list[dict]:
    return [{"code": code, "name": f"票{code}"} for code in rows]


def _cadence_record(day: str, rows: list[str],
                    history: list[dict]) -> dict:
    """用真实现算 cadence_obs 的记录（与台账落盘字段一致）。"""
    return {
        "trade_date": day,
        "predictions": {"consensus": _consensus(rows)},
        "cadence_obs": build_cadence_observation(day, _consensus(rows), history=history),
    }


def _paper(day: str, rows: list[str]) -> dict:
    return {"signal_date": day, "picks": [{"code": code} for code in rows]}


def _write(path: Path, records: list[dict]) -> Path:
    path.write_text(
        json.dumps({"version": 1, "records": records}, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── 周期键 ───────────────────────────────────────────────────────────────────


def test_period_key_month_and_quarter_boundaries():
    assert ctr._period_key("2026-12-31", "monthly") == (2026, 12)
    assert ctr._period_key("2027-01-04", "monthly") == (2027, 1)
    assert ctr._period_key("2026-12-31", "quarterly") == (2026, 4)
    assert ctr._period_key("2027-01-04", "quarterly") == (2027, 1)
    assert ctr._period_key("bad-date", "monthly") is None
    assert ctr.period_label((2026, 4), "quarterly") == "2026Q4"
    assert ctr.period_label((2026, 12), "monthly") == "2026-12"


# ── cadence 侧 ───────────────────────────────────────────────────────────────


def test_cadence_events_recompute_prev_n_and_turnover():
    r1 = _cadence_record("2026-10-28", A, [])
    r2 = _cadence_record("2026-11-02", B_HALF, [r1])
    events = ctr.cadence_events([r1, r2])
    monthly = [e for e in events if e["cadence"] == "monthly"]
    assert len(monthly) == 1
    ev = monthly[0]
    assert (ev["rebalance_date"], ev["prev_n"], ev["new_n"]) == ("2026-11-02", 30, 30)
    assert ev["turnover"] == 1.0
    assert ev["consistent"] is True
    assert (len(ev["added"]), len(ev["removed"])) == (15, 15)


def test_cadence_event_flags_inconsistent_stored_turnover():
    r1 = _cadence_record("2026-10-28", A, [])
    r2 = _cadence_record("2026-11-02", B_HALF, [r1])
    r2["cadence_obs"]["cadences"]["monthly"]["last_change"]["turnover_two_sided"] = 1.5
    ev = ctr.cadence_events([r1, r2])[0]
    assert ev["turnover"] == 1.0          # 从名单进出反算，不信落盘值
    assert ev["stored_turnover"] == 1.5
    assert ev["consistent"] is False
    result = ctr.reconcile([r1, r2], [_paper("2026-11-02", B_HALF)])
    codes = " ".join(sum((r["attributions"] for r in result["rows"]), []))
    assert "CADENCE_TURNOVER_INCONSISTENT" in codes


def test_cadence_same_day_multi_rows_last_wins():
    """同一交易日多行（不同指纹）取最后一行，与 _cadence_history 同口径。"""
    first = _cadence_record("2026-10-28", A, [])
    other = _cadence_record("2026-10-28", C_ALL, [])
    evs = ctr.cadence_events([first, other])
    assert evs == []  # 两行都只是建仓，没有 last_change


# ── paper 侧 ─────────────────────────────────────────────────────────────────


def test_paper_events_first_null_then_overlap_and_units():
    events = ctr.paper_events([
        _paper("2026-10-28", A),
        _paper("2026-11-02", B_HALF),
        _paper("2027-01-04", C_ALL),
    ])
    assert [e["turnover"] for e in events] == [None, 1.0, 2.0]
    assert [e["units"] for e in events] == [2.0, 2.0, 2.0]
    assert events[1]["prev_n"] == 30
    assert len(events[1]["added"]) == len(events[1]["removed"]) == 15


def test_paper_units_constant_matches_pipeline():
    """报告里写的 2.0/条必须与 pipeline 常量同源，不能各写一个数。"""
    pl = pytest.importorskip("pipeline.paper_ledger")
    assert ctr.PAPER_UNITS_PER_RECORD == pl.ROUND_TRIP_UNITS == 2.0


# ── 对账行 ───────────────────────────────────────────────────────────────────


def test_inception_only_period_is_zero_not_missing():
    r1 = _cadence_record("2026-10-28", A, [])
    r2 = _cadence_record("2026-10-29", A, [r1])  # 月内持有
    result = ctr.reconcile([r1, r2], [_paper("2026-10-28", A)])
    row = next(r for r in result["rows"] if r["label"] == "2026-10")
    assert row["cadence_turnover"] == 0.0
    joined = " ".join(row["attributions"])
    assert "INCEPTION_ONLY_IN_PERIOD" in joined
    assert "MISSING_CADENCE_OBS" not in joined
    # 首条 paper：重叠换手 null，不得写 0
    assert row["paper_overlap_turnover"] is None
    assert "PAPER_NO_PRIOR" in joined


def test_missing_cadence_obs_is_null_not_zero():
    forward = [{"trade_date": "2026-12-04", "predictions": {"consensus": _consensus(A)}}]
    result = ctr.reconcile(forward, [_paper("2026-12-04", A)])
    row = next(r for r in result["rows"] if r["label"] == "2026-12")
    assert row["cadence_turnover"] is None
    assert "MISSING_CADENCE_OBS" in " ".join(row["attributions"])
    assert row["paper_units"] == 2.0


def test_half_swap_cadence_equals_paper_overlap_structure_gap_is_liquidation():
    r1 = _cadence_record("2026-10-28", A, [])
    r2 = _cadence_record("2026-11-02", B_HALF, [r1])
    result = ctr.reconcile([r1, r2], [_paper("2026-10-28", A), _paper("2026-11-02", B_HALF)])
    row = next(r for r in result["rows"] if r["label"] == "2026-11")
    assert row["cadence_turnover"] == row["paper_overlap_turnover"] == 1.0
    assert row["gaps"]["cadence_minus_paper_overlap"] == 0.0
    assert row["gaps"]["paper_units_minus_paper_overlap"] == 1.0
    joined = " ".join(row["attributions"])
    assert "STRUCTURE_SETTLE_FULL_LIQUIDATION" in joined
    assert "DIFF_" not in joined


def test_full_swap_both_sides_2_and_no_structure_gap():
    r1 = _cadence_record("2026-12-29", A, [])
    r2 = _cadence_record("2027-01-04", C_ALL, [r1])
    result = ctr.reconcile(
        [r1, r2],
        [_paper("2026-12-29", A), _paper("2027-01-04", C_ALL)],
    )
    row = next(r for r in result["rows"] if r["label"] == "2027-01")
    assert row["cadence_turnover"] == row["paper_overlap_turnover"] == 2.0
    assert row["gaps"]["paper_units_minus_paper_overlap"] == 0.0


def test_quarterly_inception_only_vs_paper_rerank():
    r1 = _cadence_record("2026-10-28", A, [])
    r2 = _cadence_record("2026-11-02", B_HALF, [r1])
    result = ctr.reconcile(
        [r1, r2],
        [_paper("2026-10-28", A), _paper("2026-11-02", B_HALF)],
    )
    row = next(r for r in result["rows"] if r["label"] == "2026Q4")
    assert row["cadence_turnover"] == 0.0
    assert row["paper_overlap_turnover"] == 1.0
    assert row["gaps"]["cadence_minus_paper_overlap"] == -1.0
    joined = " ".join(row["attributions"])
    assert "STRUCTURE_PAPER_RERANKS_CADENCE_HOLDS" in joined
    assert row["paper_units"] == 4.0


# ── 名单口径 ─────────────────────────────────────────────────────────────────


def test_roster_not_comparable_on_fixture_single_name():
    forward = [{"trade_date": "2026-12-04", "predictions": {"consensus": _consensus(["000999"])}}]
    rows = ctr.roster_comparison(forward, [_paper("2026-12-04", A)])
    assert rows and rows[0]["comparable"] is False
    assert rows[0]["overlap"] == 0


def test_roster_comparable_overlap_count():
    shared = A[:20] + _codes(901, 10)
    forward = [{"trade_date": "2026-12-04", "predictions": {"consensus": _consensus(A)}}]
    rows = ctr.roster_comparison(forward, [_paper("2026-12-04", shared)])
    assert rows[0]["comparable"] is True
    assert rows[0]["overlap"] == 20
    assert rows[0]["only_cadence"] == A[20:]
    assert rows[0]["only_paper"] == _codes(901, 10)


# ── 报告与 CLI ───────────────────────────────────────────────────────────────


def test_render_has_recompute_command_and_demo_label(tmp_path):
    forward = _write(tmp_path / "f.json", [_cadence_record("2026-10-28", A, [])])
    paper = _write(tmp_path / "p.json", [_paper("2026-10-28", A)])
    result = ctr.reconcile(ctr.load_records(forward, "forward"), ctr.load_records(paper, "paper"))
    report = ctrp.render(result, forward, paper, _sha(forward), _sha(paper))
    assert "python scripts/cadence_turnover_reconcile.py" in report
    assert "不是真实数据" not in report        # 真实报告不混预演
    assert "INCEPTION_ONLY_IN_PERIOD" in report

    demo = ctr.reconcile(*ctrp._demo_ledgers())
    report_demo = ctrp.render(result, forward, paper, _sha(forward), _sha(paper), demo)
    assert "格式预演（合成台账，不是真实数据）" in report_demo
    assert "INCEPTION_ONLY_IN_PERIOD" in report_demo
    assert "2027-01" in report_demo


def test_cli_writes_report_and_keeps_ledgers_byte_identical(tmp_path):
    forward = _write(tmp_path / "f.json", [
        _cadence_record("2026-10-28", A, []),
        _cadence_record("2026-11-02", B_HALF, []),
    ])
    paper = _write(tmp_path / "p.json", [_paper("2026-10-28", A), _paper("2026-11-02", B_HALF)])
    before = (_sha(forward), _sha(paper))
    out = tmp_path / "report.md"
    rc = ctr.main([
        "--forward", str(forward), "--paper", str(paper),
        "--out", str(out), "--no-demo",
    ])
    assert rc == 0
    assert out.exists()
    assert (_sha(forward), _sha(paper)) == before
    text = out.read_text(encoding="utf-8")
    assert "逐期对照：月度档" in text and "2026-11" in text


def test_cli_bad_ledger_returns_input_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    rc = ctr.main(["--forward", str(bad), "--paper", str(bad), "--no-demo",
                   "--out", str(tmp_path / "x.md")])
    assert rc == ctr.EXIT_BAD_INPUT
