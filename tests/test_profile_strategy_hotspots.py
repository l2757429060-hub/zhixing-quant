"""tests/test_profile_strategy_hotspots.py — q-704 准备件。

钉住三件事：
1. 合成慢函数夹具必须被判为 top1 且自身时间占比 >20%（profiler 真的能定位热点）；
2. 报告结构（top10 自身/累计、分桶、关键锚点、select_stocks 直接子调用）可被消费；
3. Markdown 报告必须写出「前三热点 + 策略内部占位 + 168us 基线」，缺一段就不算交付。
"""
from __future__ import annotations

import cProfile
import json

import pytest

from scripts import profile_strategy_hotspots as ps


def _profile(fn, label="t", focus=""):
    prof = cProfile.Profile()
    prof.enable()
    try:
        fn()
    finally:
        prof.disable()
    return ps.build_report(prof, 1.0, label, focus)

def test_synthetic_hotspot_is_top1_over_20pct():
    fx = ps.run_self_test()
    assert fx["pass"] is True
    assert str(fx["hotspot_function"]).endswith("_synthetic_hotspot")
    assert fx["hotspot_self_pct"] > ps.HOTSPOT_MIN_PCT
    assert fx["top3"][0]["function"].endswith("_synthetic_hotspot")


def test_self_test_cli_returns_zero(capsys):
    rc = ps.main(["--self-test"])
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out[out.index("{"):])
    assert payload["pass"] is True


def test_bucket_classification():
    assert ps._bucket("strategy/single_needle.py") == "strategy"
    assert ps._bucket("utils/technical.py") == "technical"
    assert ps._bucket("backtest/engine.py") == "engine"
    assert ps._bucket("/x/pandas/core/generic.py") == "pandas"
    assert ps._bucket("~") == "builtin"
    assert ps._bucket("mystery/thing.py") == "other"


def test_report_schema_top10_and_buckets():
    arm = _profile(ps.synthetic_workload, "synthetic")
    assert len(arm["top10_self"]) <= 10
    assert len(arm["top10_cum"]) <= 10
    # 自身时间排序单调不增
    selfs = [r["self_s"] for r in arm["top10_self"]]
    assert selfs == sorted(selfs, reverse=True)
    # 分桶自身时间占比合计应接近 100%（四舍五入误差内）
    assert 98.0 <= sum(b["self_pct"] for b in arm["buckets"]) <= 102.0
    assert arm["profiled_self_s"] > 0
    assert arm["prep_calls_observed"] == 0  # 合成负载没有 _signal_frame


def test_callee_breakdown_attributes_child_time():
    def child():
        return sum(range(200_000))

    def parent():
        for _ in range(4):
            child()

    arm = _profile(parent, "p", focus="tests/test_profile_strategy_hotspots.py")
    # parent 名字不叫 select_stocks，这里只验证底层聚合逻辑
    raw = cProfile.Profile()
    raw.enable()
    parent()
    raw.disable()
    import pstats
    stats = pstats.Stats(raw)
    callees = ps._callee_breakdown(stats.stats, "parent",
                                   "tests/test_profile_strategy_hotspots.py",
                                   stats.total_tt)
    assert callees and callees[0]["function"] == "child"
    assert callees[0]["cum_s"] > 0
    assert arm["top10_self"]


def test_key_functions_pick_focus_file(tmp_path):
    src = tmp_path / "fake_strategy.py"
    src.write_text(
        "def select_stocks(df, name=''):\n"
        "    return sum(range(10000))\n"
        "def calculate_indicators(df):\n"
        "    return list(range(3000))\n"
        "def run_all():\n"
        "    return select_stocks(None)\n",
        encoding="utf-8")
    import importlib.util
    spec = importlib.util.spec_from_file_location("fake_strategy_mod", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    prof = cProfile.Profile()
    prof.enable()
    mod.run_all()
    prof.disable()
    import pstats
    stats = pstats.Stats(prof)
    report = ps.build_report(prof, 1.0, "fake", focus_file="fake_strategy.py")
    names = {f["function"] for f in report["key_functions"]}
    assert "select_stocks" in names
    assert all(f["cum_us_per_call"] >= 0 for f in report["key_functions"])


def _fake_report():
    return {
        "generated_at": "2026-12-08T00:00:00",
        "window": ["2021-12-01", "2026-12-04"],
        "universe_loaded": 50,
        "universe_requested": 50,
        "load_precompute_s": 9.9,
        "prep_baseline_us_reference": ps.ENGINE_PREP_BASELINE_US,
        "prep_bench": {"us_per_call": 171.0},
        "synthetic_fixture": {"hotspot_function": "_synthetic_hotspot",
                             "hotspot_self_pct": 99.0,
                             "top3": [{"function": "_synthetic_hotspot", "self_pct": 99.0}]},
        "arms": [{
            "label": "SingleNeedleStrategy",
            "wall_s": 70.0,
            "profiled_self_s": 71.0,
            "cprofile_inflation": 1.01,
            "trades": 4515,
            "nav_rows": 1156,
            "top10_self": [
                {"function": "to_datetime", "file": "pandas/…", "line": 1, "ncalls": 100,
                 "self_s": 10.0, "self_pct": 14.0, "cum_pct": 15.0},
                {"function": "_slice", "file": "pandas/…", "line": 2, "ncalls": 100,
                 "self_s": 9.0, "self_pct": 12.0, "cum_pct": 13.0},
                {"function": "head", "file": "pandas/…", "line": 3, "ncalls": 100,
                 "self_s": 8.0, "self_pct": 11.0, "cum_pct": 12.0},
            ],
            "select_callees": [
                {"function": "to_datetime", "file": "pandas/…", "line": 1, "cum_s": 20.0,
                 "cum_pct": 28.0},
            ],
            "buckets": [{"bucket": "pandas", "self_s": 50.0, "self_pct": 70.0}],
            "attribution": {"select_stocks_cum_s": 55.0, "select_stocks_cum_pct": 77.0,
                            "select_stocks_cum_us_per_call": 950.0,
                            "engine_get_signals_cum_s": 58.0,
                            "engine_get_signals_cum_pct": 81.0,
                            "engine_exclusive_s": 3.0},
            "prep": {"calls": 57800, "us_per_call": 171.0, "estimated_total_s": 9.9,
                     "estimated_share_pct": 14.1},
        }],
        "attribution_note": "准备段已不是瓶颈；剩余时间在策略子树里。",
    }


def test_markdown_contains_top3_and_attribution():
    md = ps.render_markdown(_fake_report())
    assert "前三热点" in md
    assert "to_datetime" in md and "head" in md and "_slice" in md
    assert "策略内部占位" in md
    assert "77.0%" in md
    assert f"{ps.ENGINE_PREP_BASELINE_US} us/次" in md
    assert "准备段已不是瓶颈" in md
    assert "合成夹具自检" in md


def test_markdown_written_roundtrip(tmp_path):
    md = ps.render_markdown(_fake_report())
    out = tmp_path / "r.md"
    out.write_text(md, encoding="utf-8")
    assert out.read_text(encoding="utf-8").startswith("# 策略热点分解")
