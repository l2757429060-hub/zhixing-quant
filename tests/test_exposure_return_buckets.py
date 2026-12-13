"""q-742 tests：敞口分桶×次日收益的分桶边界、次日对齐、空桶、小样本与真实落盘端到端。

全部离线：小 JSON 夹具 + 只读真实 dump；不跑回测、不写报告。
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import exposure_return_buckets as m

REAL_DUMP = Path(__file__).resolve().parent.parent / "data" / "logs" / "q387_b020_engine.json"


def _row(date, nav, cash):
    return {"date": date, "nav": nav, "cash": cash}


def _rows(navs, start_day=1):
    """nav 序列 -> navs 行；cash 固定 0（敞口 100%），只关心收益时用。"""
    return [_row(f"2021-12-{start_day + i:02d}", nav, 0.0) for i, nav in enumerate(navs)]


def _doc(rows, days=None, arm="nav"):
    return {"meta": {"days": days if days is not None else len(rows)},
            "navs": {arm: rows}}


# ---------- 分桶边界（左闭右开） ----------

@pytest.mark.parametrize("exposure,expected", [
    (0.0, "<40"), (39.999, "<40"),
    (40.0, "40-60"), (59.999, "40-60"),
    (60.0, "60-80"), (79.999, "60-80"),
    (80.0, ">=80"), (99.999, ">=80"), (100.0, ">=80"),
])
def test_bucket_boundaries_are_left_closed(exposure, expected):
    assert m.bucket_of(exposure) == expected


def test_bucket_edges_are_the_documented_numbers():
    assert m.EDGES == (40.0, 60.0, 80.0)
    assert set(m.BUCKET_ORDER) == {"<40", "40-60", "60-80", ">=80"}


# ---------- 敞口换算 ----------

def test_exposure_pct_uses_nav_and_cash():
    assert m.exposure_pct(_row("2021-12-01", 100, 100)) == pytest.approx(0.0)
    assert m.exposure_pct(_row("2021-12-01", 100, 40)) == pytest.approx(60.0)
    assert m.exposure_pct(_row("2021-12-01", 100, 0)) == pytest.approx(100.0)


def test_exposure_rejects_nonpositive_nav_and_nan():
    with pytest.raises(ValueError):
        m.exposure_pct(_row("2021-12-01", 0, 0))
    with pytest.raises(ValueError):
        m.exposure_pct(_row("2021-12-01", -5, 1))
    with pytest.raises(ValueError):
        m.exposure_pct({"date": "2021-12-01", "nav": float("nan"), "cash": 1.0})


# ---------- 次日对齐 ----------

def test_next_day_returns_align_to_t_plus_1_and_drop_last():
    rows = _rows([100.0, 101.0, 99.99])
    rets = m.next_day_returns(rows)
    assert len(rets) == 3
    assert rets[-1] is None                      # 末日没有次日
    assert rets[0] == pytest.approx(0.01)
    assert rets[1] == pytest.approx(99.99 / 101.0 - 1)


def test_bucket_uses_exposure_of_day_t_not_t_plus_1():
    # 敞口：day0 0% -> day1 90%；次日收益挂在 day0 的桶里，不是 day1 的
    rows = [_row("2021-12-01", 100.0, 100.0),
            _row("2021-12-02", 110.0, 11.0),
            _row("2021-12-03", 121.0, 12.1)]
    panel = m.arm_panel(rows)
    # day0 敞口 0 -> <40 桶拿到 100->110 的收益；day1 敞口 90 -> >=80 桶拿到 110->121
    assert panel["counts"]["<40"] == 1
    assert panel["counts"][">=80"] == 1           # 只有 day1 进桶；末日 day2 只计入 counts_all
    # 末日不进桶：两桶合计 = 行数-1
    assert sum(panel["counts"].values()) == len(rows) - 1
    assert sum(panel["counts_all"].values()) == len(rows)


def test_last_day_has_no_next_day_so_buckets_sum_to_rows_minus_one():
    rows = _rows([100.0, 101.0, 102.0, 103.0])
    panel = m.arm_panel(rows)
    assert sum(panel["counts"].values()) == 3
    assert panel["counts_all"][">=80"] == 4      # 四行敞口都是 100%


# ---------- 空桶 / 小样本 ----------

def test_empty_bucket_returns_none_instead_of_fake_numbers():
    s = m.bucket_stats([], [0.01, -0.02])
    assert s["n"] == 0 and s["empty"] is True
    for key in ("mean_pct", "win_pct", "t0", "std_pct", "delta_pct", "t_delta", "mde_pct"):
        assert s[key] is None


def test_single_sample_bucket_has_no_t_and_no_std():
    s = m.bucket_stats([0.02], [0.01, -0.01])
    assert s["n"] == 1
    assert s["mean_pct"] == pytest.approx(2.0)
    assert s["win_pct"] == pytest.approx(100.0)
    assert s["t0"] is None and s["std_pct"] is None and s["mde_pct"] is None
    assert s["delta_pct"] == pytest.approx(2.0)   # 均值差仍可定义（rest 均值 0）
    assert s["t_delta"] is None                    # 但 t 没有定义


def test_zero_variance_bucket_yields_no_t():
    assert m.one_sample_t([0.0, 0.0, 0.0]) is None
    assert m.welch_t([0.0, 0.0], [0.0, 0.0]) is None


def test_welch_t_matches_hand_computation():
    a = [0.02, 0.04, 0.06]
    b = [0.00, 0.01, 0.02]
    ma, mb = sum(a) / 3, sum(b) / 3
    va = sum((x - ma) ** 2 for x in a) / 2 / 3
    vb = sum((x - mb) ** 2 for x in b) / 2 / 3
    assert m.welch_t(a, b) == pytest.approx((ma - mb) / math.sqrt(va + vb))


# ---------- 装配与覆盖核验 ----------

def test_coverage_checks_pass_on_fixture():
    rows = [_row("2021-12-01", 100.0, 100.0),
            _row("2021-12-02", 105.0, 52.5),      # 敞口 50%
            _row("2021-12-03", 110.0, 22.0)]      # 敞口 80%
    panel = m.arm_panel(rows)
    checks = m.coverage_checks(panel, meta_days=3, expect_days=3)
    assert [c["name"] for c in checks] == [
        "行数=meta.days", "行数=预期", "桶覆盖全部行", "进桶日数=行数-1", "敞口∈[0,100]"]
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]


def test_coverage_flags_day_count_mismatch():
    rows = _rows([100.0, 101.0, 102.0])
    panel = m.arm_panel(rows)
    checks = {c["name"]: c for c in m.coverage_checks(panel, meta_days=3, expect_days=5)}
    assert checks["行数=meta.days"]["ok"] is True
    assert checks["行数=预期"]["ok"] is False


def test_coverage_flags_out_of_range_exposure():
    rows = [_row("2021-12-01", 100.0, -10.0),     # 敞口 110%
            _row("2021-12-02", 100.0, 0.0)]
    panel = m.arm_panel(rows)
    checks = {c["name"]: c for c in m.coverage_checks(panel, meta_days=2, expect_days=2)}
    assert checks["敞口∈[0,100]"]["ok"] is False


def test_evaluate_rejects_arm_length_mismatch():
    doc = {"meta": {"days": 2},
           "navs": {"cash": _rows([100.0, 101.0]), "nav": _rows([100.0, 101.0, 102.0])}}
    with pytest.raises(ValueError):
        m.evaluate(doc, expect_days=2)


def test_evaluate_rejects_missing_navs():
    with pytest.raises(ValueError):
        m.evaluate({"meta": {}})


def test_empty_bucket_is_note_not_flag():
    doc = {"meta": {"days": 3},
           "navs": {"cash": [{"date": "2021-12-01", "nav": 100.0, "cash": 100.0},
                             {"date": "2021-12-02", "nav": 100.0, "cash": 30.0},     # 敞口 70%
                             {"date": "2021-12-03", "nav": 100.0, "cash": 30.0}],    # 敞口 70%
                    "nav": [{"date": "2021-12-01", "nav": 100.0, "cash": 100.0},
                            {"date": "2021-12-02", "nav": 100.0, "cash": 0.0},
                            {"date": "2021-12-03", "nav": 100.0, "cash": 0.0}]}}
    res = m.evaluate(doc, expect_days=3)
    res["fingerprint_drift"] = False
    flags, notes = m.find_flags(res)              # cash 最高 70% -> >=80 空桶（仅此一桶空）
    assert flags == []
    assert any("EMPTY cash/>=80" in n for n in notes)


def test_fingerprint_drift_is_a_flag():
    doc = _doc([{"date": "2021-12-01", "nav": 100.0, "cash": 100.0},
                {"date": "2021-12-02", "nav": 101.0, "cash": 0.0}], days=2)
    res = m.evaluate({**doc, "navs": {**doc["navs"], "cash": doc["navs"]["nav"]}}, expect_days=2)
    res["fingerprint_drift"] = True
    flags, _ = m.find_flags(res)
    assert any("DUMP_CHANGED" in f for f in flags)


# ---------- 真实落盘端到端（只读） ----------

@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-387 dump 不在本机")
def test_real_dump_end_to_end():
    doc = json.loads(REAL_DUMP.read_text(encoding="utf-8"))
    res = m.evaluate(doc, expect_days=1213)
    assert sum(res["arms"]["nav"]["counts"].values()) == 1212
    assert sum(res["arms"]["nav"]["counts_all"].values()) == 1213
    assert res["arms"]["nav"]["buckets"][">=80"]["n"] > 0
    assert res["arms"]["cash"]["buckets"][">=80"]["n"] == 0     # cash 吃不满仓，空桶
    for arm, p in res["arms"].items():
        assert all(c["ok"] for c in p["coverage"]), (arm, p["coverage"])
        n_bucked = sum(p["counts"].values())
        assert sum(p["buckets"][b]["n"] for b in m.BUCKET_ORDER) == n_bucked


@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-387 dump 不在本机")
def test_real_dump_script_does_not_touch_dump(tmp_path):
    before = m.fingerprint(str(REAL_DUMP))
    out = tmp_path / "report.md"
    rc = m.main(["--dump", str(REAL_DUMP), "--out", str(out)])
    after = m.fingerprint(str(REAL_DUMP))
    assert before == after, "只读 dump 被改动了"
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "覆盖核验" in text and "PASS" in text
    assert "≥80%" in text


# ---------- 结论判据 ----------

@pytest.mark.parametrize("delta,t,state", [
    (-0.001, -2.5, "confirmed"),     # 负且显著
    (-0.001, -1.0, "not_significant"),
    (+0.001, 0.5, "reversed"),
])
def test_verdict_requires_both_negative_and_significant(delta, t, state):
    panel = {"buckets": {">=80": {"n": 100, "delta_pct": delta, "t_delta": t}}}
    assert m.verdict_of("nav", panel)["state"] == state


def test_verdict_no_sample_when_bucket_empty():
    panel = {"buckets": {">=80": {"n": 0, "delta_pct": None, "t_delta": None}}}
    assert m.verdict_of("cash", panel)["state"] == "no_sample"
