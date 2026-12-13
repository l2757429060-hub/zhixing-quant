"""q-863：q-847 的 TS 旁证 vs 逐月序列 sd/√n 对账。

覆盖验收要求的三档判词（一致 / 差5%内 / 超5%点名）、缺数据 rc2，以及
sd/√n 与年化 ×12、相对差与相位因子、q-847 输入校验、端到端真机 rc。
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "holding_phase_ts_crosscheck.py"


def _load():
    spec = importlib.util.spec_from_file_location("holding_phase_ts_crosscheck_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


x = _load()


def test_series_stats_two_point_se_equals_half_range():
    # [-a, +a]：sd=√2·a，se=sd/√2=a → se_pp=100·a
    st = x.series_stats([-0.01, 0.01])
    assert st["n"] == 2
    assert st["se"] == pytest.approx(0.01)
    assert st["se_pp"] == pytest.approx(1.0, abs=1e-4)
    assert st["se_annual_pp"] == pytest.approx(12.0, abs=1e-3)


def test_series_stats_rejects_short_and_nonfinite():
    with pytest.raises(x.InputError):
        x.series_stats([0.01])
    with pytest.raises(x.InputError):
        x.series_stats([0.01, float("nan"), 0.02])


def test_series_stats_matches_manual_variance():
    vals = [0.02, -0.01, 0.03, 0.00, -0.02]
    st = x.series_stats(vals)
    n = len(vals)
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    assert st["sd"] == pytest.approx(sd)
    assert st["se"] == pytest.approx(sd / math.sqrt(n))


def test_se_ts_from_phase_matches_q847_report():
    # 参照窗 N=5：alpha16=-0.132557，t16=-2.147 → 6.174pp
    assert x.se_ts_from_phase(-0.132557, -2.147) == pytest.approx(6.174, abs=0.01)


def test_se_ts_from_phase_guards_zero_and_nonfinite():
    assert x.se_ts_from_phase(-0.1, 0.0) is None
    assert x.se_ts_from_phase(float("nan"), -1.0) is None
    assert x.se_ts_from_phase(-0.1, None) is None


@pytest.mark.parametrize("rel,bucket", [
    (0.0, "一致"),
    (0.009, "一致"),
    (-0.008, "一致"),
    (0.03, "差5%内"),
    (-0.05, "差5%内"),
    (0.20, "超5%（点名）"),
    (-0.40, "超5%（点名）"),
])
def test_classify_three_buckets(rel, bucket):
    assert x.classify(rel) == bucket


def test_classify_boundaries():
    assert x.classify(0.01 + 1e-9) == "差5%内"   # 略超 1% → 差5%内
    assert x.classify(0.05 + 1e-9) == "超5%（点名）"  # 略超 5% → 点名
    assert x.classify(None) == "不可判"


def _two_point_se_pp(se_pp: float) -> dict:
    """构造一条 se_pp（月度，pp 单位）恰好给定的两月序列。"""
    a = se_pp / 100.0
    return x.series_stats([-a, a])


def test_compare_raw_contains_annualization():
    stats = _two_point_se_pp(1.0)            # 月度 se=1pp → 年化 12pp
    cmp = x.compare(6.0, stats)              # se_ts 6pp
    assert cmp["multiple"] == pytest.approx(6.0)
    assert cmp["rel_raw"] == pytest.approx(5.0)            # 6/1 - 1
    assert cmp["rel_ann"] == pytest.approx(6.0 / 12.0 - 1.0)  # 6/12 - 1 = -0.5
    assert cmp["phase_factor"] == pytest.approx(0.5)


def test_compare_buckets_by_annualized_rel():
    stats = _two_point_se_pp(1.0)            # 年化=12pp
    assert x.compare(12.06, stats)["bucket"] == "一致"     # +0.5%
    assert x.compare(12.36, stats)["bucket"] == "差5%内"    # +3%
    assert x.compare(14.4, stats)["bucket"] == "超5%（点名）"  # +20%


def test_compare_none_is_undefined():
    stats = _two_point_se_pp(1.0)
    cmp = x.compare(None, stats)
    assert cmp["bucket"] == "不可判" and cmp["rel_raw"] is None


def test_cadence_note_same_and_cross():
    assert "同频" in x.cadence_note(20, 1)      # p=1≈N21 ↔ N=20
    assert "跨频" in x.cadence_note(5, 1)
    assert "同频" in x.cadence_note(60, 3) or "跨频" in x.cadence_note(60, 3)


def _syn_q847(alpha16: float, t16: float, win: str = "reference", tier: int = 20) -> dict:
    return {
        "meta": {"tiers": [5, 10, 20, 40]},
        "sweep": {win: [{
            "every_days": tier,
            "phases": 3,
            "net16": {"mean": alpha16, "span": 0.0},
            "phase_avg_alpha16": alpha16,
            "phase_avg_t16": t16,
        }]},
    }


def _syn_series(se_pp: float) -> dict:
    a = se_pp / 100.0
    return {"reference": [{
        "window": "reference", "label": "syn", "file": "syn.json",
        "period_months": 1, "values": [-a, a], "primary": True, "desc": "",
    }]}


def test_analyse_synthetic_match_bucket():
    # se_ts = |α|*100/|t|；令 α=-0.1206、t=-1 → 12.06pp，序列年化 12pp → rel_ann +0.5% 一致
    res = x.analyse(_syn_q847(-0.1206, -1.0), _syn_series(1.0))
    row = res["rows"][0]
    assert row["se_ts_pp"] == pytest.approx(12.06, abs=0.01)
    assert row["bucket"] == "一致"


def test_analyse_synthetic_near_bucket():
    res = x.analyse(_syn_q847(-0.1236, -1.0), _syn_series(1.0))
    assert res["rows"][0]["bucket"] == "差5%内"


def test_analyse_synthetic_far_bucket():
    res = x.analyse(_syn_q847(-0.144, -1.0), _syn_series(1.0))
    row = res["rows"][0]
    assert row["bucket"] == "超5%（点名）"
    assert row["rel_raw"] > 1.0   # 原始口径必然远大于 5%


def test_analyse_without_series_is_undefined_but_not_error():
    res = x.analyse(_syn_q847(-0.12, -1.0), {"reference": [], "under_test": []})
    assert res["rows"][0]["bucket"] == "不可判"
    assert res["rows"][0]["series_se_pp"] is None


def test_load_q847_missing_file_raises(tmp_path):
    with pytest.raises(x.InputError):
        x.load_q847(tmp_path / "nope.json")


def test_load_q847_bad_structure_raises(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"sweep": {}, "meta": {}}), encoding="utf-8")
    with pytest.raises(x.InputError):
        x.load_q847(p)


def test_main_missing_input_returns_rc2(tmp_path):
    rc = x.main(["--input", str(tmp_path / "missing.json"), "--json"])
    assert rc == 2


def test_load_default_series_empty_root_returns_empty(tmp_path):
    (tmp_path / "reports").mkdir()
    got = x.load_default_series(tmp_path)
    assert got == {"reference": [], "under_test": []}


def test_self_check_detects_alpha_mismatch():
    doc = {
        "meta": {"tiers": [5]},
        "sweep": {"reference": [{
            "every_days": 5, "phases": 2,
            "net16": {"mean": -0.10, "span": 0.0},
            "phase_avg_alpha16": -0.13,   # 与 net16.mean 不等 → 报问题
            "phase_avg_t16": -1.5,
        }]},
    }
    sc = x.self_check(doc, [5])
    assert sc["ok"] is False and sc["problems"]


def test_real_run_produces_two_windows_four_tiers():
    q = x.load_q847(ROOT / "reports" / "holding_period_ab_2026.json")
    series = x.load_default_series(ROOT)
    res = x.analyse(q, series)
    assert set(res["windows"]) == {"reference", "under_test"}
    assert len(res["rows"]) == 8
    # 每个（窗×档）都应有 se_ts，且主序列可用
    for r in res["rows"]:
        assert r["se_ts_pp"] is not None
        assert r["series_se_pp"] is not None
    # 参照窗 N=20 数值锚点（q-847 报告 5.16pp），防数据漂移
    ref20 = [r for r in res["rows"] if r["window"] == "reference" and r["tier"] == 20][0]
    assert ref20["se_ts_pp"] == pytest.approx(5.16, abs=0.05)
    # 剥年化后 N=20 残差为负（相位平均压低 σ）
    assert ref20["rel_ann"] < 0


def test_real_self_check_passes():
    q = x.load_q847(ROOT / "reports" / "holding_period_ab_2026.json")
    sc = x.self_check(q, q["meta"]["tiers"])
    assert sc["ok"] is True, sc["problems"]


def test_real_cli_writes_report(tmp_path):
    out = tmp_path / "rep.md"
    rc = x.main(["--report", str(out)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "逐窗逐档对账表" in text
    assert "年化" in text and "自由度" in text
    assert text.count("| N=") >= 8   # 两窗四档
