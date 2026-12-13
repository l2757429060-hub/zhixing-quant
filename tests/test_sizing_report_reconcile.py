"""q-767：sizing_report_reconcile（sizing_full_ab 自报指标 vs dump 逐日复算）单测。

钉住三类事情：

1. 复算公式与 `research/sizing_fuse_ab.metrics()` 同口径（含首行建仓快照、均敞口算全序列）；
2. 一致样本 → rc=0；dump rows 或报告正文任一处被改动、差 >0.01pp → rc=1 并点名该来源；
3. 输入不可解析（缺 navs 臂 / 报告没有对照表）→ rc=2，不静默当一致。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import sizing_report_reconcile as srr

PROJECT = Path(__file__).resolve().parents[1]
REAL_DUMP = PROJECT / "data" / "logs" / "q387_b020_engine.json"
REAL_REPORT = PROJECT / "reports" / "sizing_full_ab_2026.md"

# 三天样本：100 万 → 101 万 → 95 万；敞口 0% → 50% → 80%
SAMPLE_NAVS = [
    {"date": "2021-12-03 00:00:00", "nav": 1_000_000.0, "cash": 1_000_000.0},
    {"date": "2021-12-06 00:00:00", "nav": 1_010_000.0, "cash": 505_000.0},
    {"date": "2021-12-07 00:00:00", "nav": 950_000.0, "cash": 190_000.0},
]
EXPECTED = {
    "total_return_pct": -5.0, "max_dd_pct": -5.94,
    "avg_exposure_pct": 43.33, "end_exposure_pct": 80.0,
}


def _dump(total: float = -5.0, max_dd: float = -5.94, avg_exp: float = 43.33,
          end_exp: float = 80.0, days: int = 3, meta_days: int | None = None) -> dict:
    row_tpl = {
        "total_return_pct": total, "max_dd_pct": max_dd,
        "avg_exposure_pct": avg_exp, "end_exposure_pct": end_exp, "days": days,
    }
    return {
        "at": "2026-12-08T01:56:52",
        "meta": {"start": "2021-12-06", "end": "2021-12-07",
                 "days": days if meta_days is None else meta_days,
                 "grid": "b020", "fuse_override": "research"},
        "rows": [{"sizing": "cash", **row_tpl}, {"sizing": "nav", **row_tpl}],
        "navs": {"cash": list(SAMPLE_NAVS), "nav": list(SAMPLE_NAVS)},
    }


def _report(total: float = -5.00, max_dd: float = -5.94,
            avg_exp: float = 43.33, end_exp: float = 80.00) -> str:
    return "\n".join([
        "# 合成报告",
        "",
        "```",
        "仓位口径 × 熔断语义 A/B｜2021-12-06→2021-12-07｜3 只（production）｜3 交易日｜2 策略",
        "  配置 | 净值(元) | 总收益% | 年化% | 最大回撤% | 均敞口% | 末敞口% | 均权重%",
        f"  cash/research | 950000.0 | {total} | -10.00 | {max_dd} | {avg_exp} | {end_exp} | 6.0",
        f"  nav/research | 950000.0 | {total} | -10.00 | {max_dd} | {avg_exp} | {end_exp} | 6.0",
        "",
        "  差异归因（cash → nav，3 个共同交易日）：",
        "```",
    ])


def _write_inputs(tmp_path: Path, dump: dict, report: str) -> tuple[Path, Path]:
    dump_p, report_p = tmp_path / "dump.json", tmp_path / "report.md"
    dump_p.write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
    report_p.write_text(report, encoding="utf-8")
    return dump_p, report_p


# ── 复算与解析 ───────────────────────────────────────────────────────────────


def test_recompute_matches_engine_formula() -> None:
    rec = srr.recompute_arm(SAMPLE_NAVS)
    for key, want in EXPECTED.items():
        assert rec[key] == want, key
    assert rec["days"] == 3
    assert rec["final_nav"] == 950_000.0
    assert rec["dd_peak_date"].startswith("2021-12-06")
    assert rec["dd_trough_date"].startswith("2021-12-07")


def test_parse_report_table_reads_two_arms() -> None:
    arms = srr.parse_report_table(_report())
    assert set(arms) == {"cash", "nav"}
    assert arms["cash"]["total_return_pct"] == -5.0
    assert arms["nav"]["end_exposure_pct"] == 80.0


# ── 一致 / 不一致 ────────────────────────────────────────────────────────────


def test_consistent_sample_is_clean() -> None:
    state = srr.reconcile(_dump(), _report())
    assert state["status"] == "CONSISTENT"
    assert len(state["checks"]) == 8          # 2 臂 × 4 指标
    assert all(c["dump_ok"] and c["report_ok"] for c in state["checks"])
    assert state["differences"] == []


def test_dump_row_mismatch_is_named() -> None:
    state = srr.reconcile(_dump(total=-5.02), _report())
    assert state["status"] == "DIVERGENT"
    diffs = [d for d in state["differences"] if d["code"] == "RECOMPUTE_VS_DUMP"]
    assert diffs and diffs[0]["arm"] == "cash"
    assert diffs[0]["metric"] == "total_return_pct"
    assert diffs[0]["diff"] == pytest.approx(0.02, abs=1e-9)


def test_report_mismatch_is_named() -> None:
    state = srr.reconcile(_dump(), _report(max_dd=-6.00))
    assert state["status"] == "DIVERGENT"
    diffs = [d for d in state["differences"] if d["code"] == "RECOMPUTE_VS_REPORT"]
    assert {d["metric"] for d in diffs} == {"max_dd_pct"}
    assert {d["arm"] for d in diffs} == {"cash", "nav"}


def test_tolerance_boundary_001_passes_and_002_fails() -> None:
    edge = srr.reconcile(_dump(total=-5.01), _report(total=-5.01))
    assert edge["status"] == "CONSISTENT", "差 0.01 是舍入内，必须通过"
    over = srr.reconcile(_dump(total=-5.02), _report(total=-5.02))
    assert over["status"] == "DIVERGENT", "差 0.02 必须报差异"


def test_days_mismatch_flagged() -> None:
    state = srr.reconcile(_dump(meta_days=1213), _report())
    codes = {d["code"] for d in state["differences"]}
    assert "DAYS_MISMATCH" in codes


def test_render_lists_fail_and_zero_diff_wording() -> None:
    clean = srr.render(srr.reconcile(_dump(), _report()), Path("d.json"), Path("r.md"),
                       ("a", "a"), ("b", "b"))
    assert "一致（0 条差异）" in clean and "| FAIL |" not in clean
    bad = srr.render(srr.reconcile(_dump(total=-5.02), _report()), Path("d.json"), Path("r.md"),
                     ("a", "a"), ("b", "b"))
    assert "RECOMPUTE_VS_DUMP" in bad and "**FAIL**" in bad


# ── 输入不可用 ───────────────────────────────────────────────────────────────


def test_load_dump_rejects_missing_arm(tmp_path: Path) -> None:
    dump = _dump()
    del dump["navs"]["nav"]
    p = tmp_path / "dump.json"
    p.write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(srr.InputError, match="navs.nav"):
        srr.load_dump(p)


def test_report_without_table_is_input_error() -> None:
    with pytest.raises(srr.InputError, match="找不到"):
        srr.parse_report_table("# 只有判读，没有对照表\n\n- nav 更差\n")


def test_report_with_one_arm_is_input_error() -> None:
    text = _report().replace("  nav/research", "  xxx/research")
    with pytest.raises(srr.InputError, match="缺臂"):
        srr.parse_report_table(text)


# ── CLI：rc 与落盘 ───────────────────────────────────────────────────────────


def test_cli_rc0_writes_report_and_json(tmp_path: Path) -> None:
    dump_p, report_p = _write_inputs(tmp_path, _dump(), _report())
    out_p, json_p = tmp_path / "out.md", tmp_path / "out.json"
    rc = srr.main(["--dump", str(dump_p), "--report", str(report_p),
                   "--out", str(out_p), "--json", str(json_p)])
    assert rc == srr.EXIT_OK
    assert out_p.exists() and "结论：一致" in out_p.read_text(encoding="utf-8")
    payload = json.loads(json_p.read_text(encoding="utf-8"))
    assert payload["status"] == "CONSISTENT"
    assert payload["inputs"]["dump_sha256"]["before"] == payload["inputs"]["dump_sha256"]["after"]


def test_cli_rc1_on_mismatch(tmp_path: Path) -> None:
    dump_p, report_p = _write_inputs(tmp_path, _dump(total=-5.02), _report())
    rc = srr.main(["--dump", str(dump_p), "--report", str(report_p),
                   "--out", str(tmp_path / "out.md")])
    assert rc == srr.EXIT_DIVERGENT


def test_cli_rc2_missing_report(tmp_path: Path) -> None:
    dump_p, _ = _write_inputs(tmp_path, _dump(), _report())
    rc = srr.main(["--dump", str(dump_p), "--report", str(tmp_path / "nope.md"),
                   "--out", str(tmp_path / "out.md")])
    assert rc == srr.EXIT_CANNOT_RUN


# ── 真实输入回归（dump/报告在盘上才跑）─────────────────────────────────────


@pytest.mark.skipif(not (REAL_DUMP.exists() and REAL_REPORT.exists()),
                    reason="真实 dump 或报告不在盘上")
def test_real_sizing_full_ab_reconciles_clean() -> None:
    dump = srr.load_dump(REAL_DUMP)
    state = srr.reconcile(dump, REAL_REPORT.read_text(encoding="utf-8"))
    assert state["status"] == "CONSISTENT", state["differences"]
    assert state["check_count"] == 8
    assert all(c["dump_ok"] and c["report_ok"] for c in state["checks"])
    # 顺带钉住报告里两臂的关键读数，防止脚本悄悄换了指标定义
    cash = state["arms"]["cash"]["recomputed"]
    nav = state["arms"]["nav"]["recomputed"]
    assert (cash["total_return_pct"], nav["total_return_pct"]) == (-56.39, -76.79)
    assert (cash["max_dd_pct"], nav["max_dd_pct"]) == (-56.95, -77.34)
