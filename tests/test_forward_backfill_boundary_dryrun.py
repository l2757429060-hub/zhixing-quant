"""tests/test_forward_backfill_boundary_dryrun.py — 补跑边界预演（q-664）。

守七件事：

1. 基线 12-07 成功：A 级起点 12-07、名义满 6 月 2027-06-08、首个可达成 2027-06-09；
2. 12-08 补录 12-07 后，A 级起点只能从 12-08 起算——补录行永远不恢复 12-07；
3. 次日补跑的名义节点 +1 日历日，但因 2027-06-08 是 provisional 休市日，
   首个可达成交易日与基线同为 2027-06-09（节点平移 0 交易日）；
4. 两晚都失败：哨兵 CANNOT_RUN、连续性 ALERT，起点未建立，只能投影到 12-09；
5. 当晚成功另有补录行：起点/节点不变，补录行只进 continuity 的 backfill 计数；
6. ``evaluate`` 是纯函数：不修改输入场景/记录，也不写台账；
7. 渲染与 JSON 输出包含全部四种情形，CLI rc=0。

2027 年日历目前是 provisional（端午 06-08 为推算休市）。若官方休市表落地后
``config/trading_calendar.json`` 变了，第 3 条与本文件会一起失败——这是有意的：
届时必须重跑预演、更新报告里的节点表，而不是让旧结论悄悄漂移。
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "forward_backfill_boundary_dryrun_under_test",
    ROOT / "scripts" / "forward_backfill_boundary_dryrun.py",
)
dry = importlib.util.module_from_spec(_spec)
sys.modules["forward_backfill_boundary_dryrun_under_test"] = dry
_spec.loader.exec_module(dry)


def _by_key(result: dict, key: str) -> dict:
    return next(row for row in result["scenarios"] if row["key"] == key)


def test_baseline_start_and_six_month_boundary():
    row = _by_key(dry.run(), "on_time")
    assert row["a_start"] == "2026-12-07"
    assert row["node"]["target_calendar"] == "2027-06-08"
    assert row["node"]["first_possible_day"] == "2027-06-09"
    assert row["node"]["first_possible_provenance"] == "provisional"
    assert row["sentinel"]["verdict"] == "OK" and row["sentinel"]["rc"] == 0
    assert row["continuity"]["state"] == "OK"
    assert row["shift"]["start_trading_days"] == 0
    assert row["shift"]["node_trading_days"] == 0


def test_backfill_never_restores_a_level_start():
    row = _by_key(dry.run(), "next_day_backfill")
    assert row["a_start"] == "2026-12-08"
    assert row["sentinel"]["backfill0_real_rows"] == 1
    excluded = {item["trade_date"]: item["reason"] for item in row["sentinel"]["excluded"]}
    assert excluded["2026-12-07"].startswith("backfill=1")
    assert row["shift"]["start_trading_days"] == 1
    # 名义 +1 日历日，但首个可达成交易日仍是 2027-06-09（06-08 休市顺延）
    assert row["shift"]["target_calendar_days"] == 1
    assert row["node"]["first_possible_day"] == "2027-06-09"
    assert row["shift"]["node_trading_days"] == 0
    # 单晚缺口只被记成 1 个补录日，未到 min_gap=2，所以不告警
    assert row["continuity"]["state"] == "OK"
    assert row["continuity"]["counts"]["backfill"] == 1


def test_both_nights_failed_cannot_run_and_alert():
    row = _by_key(dry.run(), "both_failed")
    assert row["a_start"] is None and row["a_start_projected"] is True
    assert row["sentinel"]["verdict"] == "CANNOT_RUN" and row["sentinel"]["rc"] == 2
    assert row["sentinel"]["backfill0_real_rows"] == 0
    assert row["continuity"]["state"] == "ALERT" and row["continuity"]["rc"] == 1
    assert row["continuity"]["counts"]["backfill"] == 2
    assert row["continuity"]["longest_run"] == 2
    assert row["continuity"]["gaps"][0]["signature"] == "gap:2026-12-07~2026-12-08"
    assert row["projection"]["start"] == "2026-12-09"
    assert row["projection"]["first_possible_day"] == "2027-06-10"
    assert row["shift"]["start_trading_days"] == 2
    assert row["shift"]["node_trading_days"] == 1


def test_extra_backfill_row_leaves_start_and_node_unchanged():
    row = _by_key(dry.run(), "on_time_plus_backfill")
    assert row["a_start"] == "2026-12-07"
    assert row["node"]["target_calendar"] == "2027-06-08"
    assert row["node"]["first_possible_day"] == "2027-06-09"
    assert row["shift"]["start_trading_days"] == 0
    assert row["shift"]["node_trading_days"] == 0
    assert [item["trade_date"] for item in row["sentinel"]["excluded"]] == ["2026-12-04"]
    assert row["continuity"]["counts"]["backfill"] == 1
    assert row["continuity"]["state"] == "OK"


def test_evaluate_is_pure_and_does_not_mutate_inputs():
    scenario = copy.deepcopy(dry.SCENARIOS[1])
    before = copy.deepcopy(scenario)
    records_snapshot = copy.deepcopy(scenario["records"])
    dry.evaluate(scenario)
    assert scenario == before
    assert scenario["records"] == records_snapshot


def test_render_markdown_lists_all_four_scenarios():
    text = dry.render_markdown(dry.run())
    lines = [line for line in text.splitlines() if line.startswith("|")]
    assert len(lines) == 6  # 表头 + 分隔 + 四行
    for title in ("当晚成功（基线）", "次日补跑", "两晚都失败", "当晚成功另有补录行"):
        assert title in text
    assert "未建立（投影 2026-12-09）" in text
    assert "2027-06-10" in text


def test_json_payload_roundtrips():
    payload = json.loads(json.dumps(dry.run(), ensure_ascii=False))
    assert payload["six_month_days"] == 183
    assert [row["key"] for row in payload["scenarios"]] == [
        "on_time", "next_day_backfill", "both_failed", "on_time_plus_backfill",
    ]
    assert all(isinstance(line, str) for line in payload["headline"])


def test_cli_prints_table_and_returns_zero(capsys):
    assert dry.main([]) == 0
    out = capsys.readouterr().out
    assert "补跑边界预演（合成台账，不写盘）" in out
    assert "2027-06-09" in out and "CANNOT_RUN" in out
    assert "2026-12-08" in out


def test_2027_06_08_is_currently_a_provisional_holiday():
    """本预演的关键前提；官方日历替换后此测失败，提醒重跑并更新报告。"""
    config = json.loads((ROOT / "config" / "trading_calendar.json").read_text(encoding="utf-8"))
    assert ["06-08", "06-08"] in config["closed_ranges"]["2027"]
    assert "2027" in config.get("provisional", {})
