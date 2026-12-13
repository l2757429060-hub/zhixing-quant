"""q-749 单测：5% 切段（枢轴延伸/首尾相接）、两臂涨幅放大、无上行段不崩、验收对账与只读。

全部离线：合成小 JSON 夹具 + 一条只读真实落盘端到端；不跑回测、不写报告。
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rebound_symmetry_audit as m

REAL_DUMP = Path(__file__).resolve().parent.parent / "data" / "logs" / "q387_b020_engine.json"


def _row(d, nav, cash):
    return {"date": f"{d} 00:00:00", "nav": float(nav), "cash": float(cash)}


def _series(pairs, day0=1):
    return [_row(f"2020-01-{day0 + i:02d}", nav, cash) for i, (nav, cash) in enumerate(pairs)]


def _doc(nav_pairs, cash_pairs=None):
    cash_pairs = cash_pairs or nav_pairs
    return {"at": "2026-12-08T03:00:00", "meta": {"start": "2020-01-01", "end": "2020-12-31"},
            "navs": {"nav": _series(nav_pairs), "cash": _series(cash_pairs)}}


# ---------- 切段 ----------

def test_legs_tile_and_alternate():
    # 100 -> 80（跌）-> 95（涨 18.75%）-> 90.2（回落 5.05%）-> 80（再跌）-> 95（再涨）
    pairs = [(100, 100), (95, 95), (90, 90), (85, 85), (80, 80), (84, 84), (90, 90),
             (95, 95), (90.2, 90.2), (85, 85), (80, 80), (84, 84), (90, 90), (95, 95)]
    legs, tail = m.find_legs(_series(pairs))
    assert [l["kind"] for l in legs] == ["down", "up", "down", "up"]
    assert all(legs[i]["end_idx"] == legs[i + 1]["start_idx"] for i in range(len(legs) - 1))
    assert legs[0]["start_idx"] == 0
    # 上行段涨幅按构造 ≥5%，下行段跌幅 ≥5%
    for l in legs:
        g = pairs[l["end_idx"]][0] / pairs[l["start_idx"]][0] - 1.0
        assert (g >= 0.05 - 1e-9) if l["kind"] == "up" else (g <= -0.05 + 1e-9)
    assert tail["last_idx"] == len(pairs) - 1


def test_small_rebound_is_not_a_leg():
    # 100 -> 80 -> 83（只反弹 3.75%，不到 5%）-> 98（跨过 84 才确认）
    legs, _ = m.find_legs(_series([(100, 100), (95, 95), (90, 90), (85, 85), (80, 80),
                                   (83, 83), (86, 86), (98, 98)]))
    ups = [l for l in legs if l["kind"] == "up"]
    assert len(ups) == 1
    assert ups[0]["start_idx"] == 4          # 起点仍是 80 那个谷，不是 83
    assert ups[0]["end_idx"] == 7


def test_monotone_decline_has_no_up_leg():
    legs, _ = m.find_legs(_series([(100, 100), (96, 96), (92, 92), (88, 88), (84, 84), (80, 80)]))
    assert [l["kind"] for l in legs] == ["down"]
    assert not [l for l in legs if l["kind"] == "up"]


def test_find_legs_rejects_short_or_nonpositive():
    with pytest.raises(ValueError):
        m.find_legs([])
    with pytest.raises(ValueError):
        m.find_legs(_series([(100, 100)]))
    with pytest.raises(ValueError):
        m.find_legs(_series([(100, 100), (0, 50), (90, 40)]))


# ---------- 单段统计 ----------

def test_segment_amplification_math():
    nav_rows = _series([(100, 50), (110, 55)])
    cash_rows = _series([(50, 25), (52.5, 26.25)])
    s = m.segment_stats(nav_rows, cash_rows, {"start_idx": 0, "end_idx": 1, "kind": "up"})
    assert s["nav_gain_pct"] == pytest.approx(10.0)
    assert s["cash_gain_pct"] == pytest.approx(5.0)
    assert s["amplify_x"] == pytest.approx(2.0)
    assert s["exposure_ratio"] == pytest.approx(1.0, abs=1e-9)   # 两臂敞口都是 50%
    assert s["trading_days"] == 2 and s["steps"] == 1


def test_segment_rejects_empty_span():
    rows = _series([(100, 50), (110, 52.5)])
    with pytest.raises(ValueError):
        m.segment_stats(rows, rows, {"start_idx": 1, "end_idx": 1, "kind": "up"})


# ---------- 对账与总账 ----------

def test_coverage_reconciles_to_total_log():
    pairs = [(100, 100), (80, 90), (95, 95), (90.2, 92), (80, 88), (95, 90)]
    rows = _series(pairs)
    legs, _ = m.find_legs(rows)
    cov = m.coverage(rows, legs)
    assert cov["reconcile_gap"] == pytest.approx(0.0, abs=1e-9)
    assert cov["coverage_pct"] > 90.0
    assert cov["legs_log"] + cov["lead_log"] + cov["tail_log"] == pytest.approx(cov["total_log"], abs=1e-9)


def test_coverage_without_legs_is_total_lead():
    rows = _series([(100, 100), (90, 90), (80, 80)])
    cov = m.coverage(rows, [])
    assert cov["covered_steps"] == 0 and cov["coverage_pct"] == 0.0
    assert cov["lead_log"] == pytest.approx(math.log(0.8), abs=1e-6)


# ---------- 主审计 ----------

def test_audit_flags_when_no_up_leg_and_does_not_crash():
    doc = _doc([(100, 100), (96, 96), (92, 92), (88, 88), (84, 84), (80, 80)])
    res = m.audit(doc)
    assert res["summary"]["up"]["count"] == 0
    assert res["summary"]["up"]["gain_pct_mean"] is None
    assert any("up_legs=0<3" in f for f in res["flags"])
    assert res["checks"][0]["ok"] is False
    # 空上行表也能渲染，不崩
    res["meta"]["fp_nav"] = {"sha256": "a" * 64, "size": 1, "mtime": "2026-12-08T03:00:00", "path": "x"}
    md = m.render_markdown(res)
    assert "0 段" in md and "上行段逐段明细" in md


def test_audit_rejects_misaligned_arms():
    doc = _doc([(100, 100), (90, 90), (80, 80)])
    doc["navs"]["cash"][1]["date"] = "2020-02-01 00:00:00"
    with pytest.raises(ValueError):
        m.audit(doc)


def test_audit_counts_up_segments_and_random_walk_reconciles():
    # 合成锯齿：连续 3 个 ≥5% 反弹，应能数出 ≥3 段且对账差 0
    pairs = [(100, 100), (80, 82), (90, 90), (85, 86), (80, 82), (90, 90),
             (85, 86), (80, 82), (95, 92)]
    res = m.audit(_doc(pairs))
    assert res["summary"]["up"]["count"] >= 3
    assert abs(res["coverage"]["reconcile_gap"]) <= 1e-9
    assert res["checks"][1]["ok"] is True


def test_main_rc_codes(tmp_path):
    good = _doc([(100, 100), (80, 82), (90, 90), (85, 86), (80, 82), (90, 90), (95, 92)])
    p = tmp_path / "good.json"
    p.write_text(json.dumps(good), encoding="utf-8")
    # 合成数据的 1.358×/1.647× 基准必然漂移 → rc=1（不是崩）
    assert m.main(["--dump", str(p), "--out", "", "--json-out", ""]) == 1
    assert m.main(["--dump", str(tmp_path / "nope.json"), "--out", "", "--json-out", ""]) == 2
    assert m.main(["--dump", str(p), "--expect-sha", "deadbeef", "--out", "", "--json-out", ""]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"foo": 1}), encoding="utf-8")
    assert m.main(["--dump", str(bad), "--out", "", "--json-out", ""]) == 2


# ---------- 真实落盘（只读端到端） ----------

@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-387 dump 不在本机")
def test_real_dump_up_legs_and_refs():
    fp_before = m.dea.fingerprint(str(REAL_DUMP))
    doc = m.dea.load_dump(str(REAL_DUMP))
    doc["_source_path"] = str(REAL_DUMP)
    res = m.audit(doc)

    up, down = res["summary"]["up"], res["summary"]["down"]
    assert up["count"] >= 3                                   # 验收：至少 3 段上行
    assert up["gain_pct_min"] >= 5.0 - 1e-6                   # 按构造 ≥5%
    assert up["count"] >= down["count"] - 1                   # 锯齿段数应相近
    assert 1.5 <= up["amplify_median"] <= 1.7                 # 段级放大 ~1.6×
    assert 1.5 <= up["exposure_ratio_median"] <= 1.7
    assert res["checks"][0]["ok"] is True
    assert abs(res["coverage"]["reconcile_gap"]) <= 1e-6
    assert res["coverage"]["coverage_pct"] > 99.0

    ref = res["reference"]
    assert ref["dd_pct_ratio"] == pytest.approx(1.358, abs=0.01)
    assert ref["exposure_ratio"] == pytest.approx(1.647, abs=0.01)
    assert ref["log_decline_ratio"] == pytest.approx(1.762, abs=0.01)

    assert res["flags"] == []
    assert all(c["ok"] for c in res["checks"])
    # 只读：读一遍前后指纹不变
    assert m.dea.fingerprint(str(REAL_DUMP))["sha256"] == fp_before["sha256"]
