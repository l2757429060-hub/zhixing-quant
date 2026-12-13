"""q-743 单测：nav 最大回撤定位、区间敞口统计、无回撤样本、分带与验收对账。

全部离线：合成小 JSON 夹具 + 一条只读真实落盘端到端；不跑回测、不写报告。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import drawdown_exposure_audit as m

REAL_DUMP = Path(__file__).resolve().parent.parent / "data" / "logs" / "q387_b020_engine.json"


def _row(d, nav, cash):
    return {"date": f"{d} 00:00:00", "nav": float(nav), "cash": float(cash)}


def _series(pairs, day0=1):
    """pairs = [(nav, cash), ...]，日期按 2020-01-01 起逐日（只用于相对定位，不必是交易日）。"""
    return [_row(f"2020-01-{day0 + i:02d}", nav, cash) for i, (nav, cash) in enumerate(pairs)]


def _doc(nav_pairs, cash_pairs=None, day0=1):
    cash_pairs = cash_pairs or nav_pairs
    return {"at": "2026-12-08T02:00:00", "meta": {"start": "2020-01-01", "end": "2020-01-31"},
            "navs": {"nav": _series(nav_pairs, day0), "cash": _series(cash_pairs, day0)}}


# ---------- 回撤定位 ----------

def test_max_drawdown_peak_trough_and_depth():
    # 100 -> 120(峰) -> 90 -> 60(谷) -> 80：dd = 60/120-1 = -50%
    s = _series([(100, 0), (120, 0), (90, 0), (60, 0), (80, 0)])
    r = m.find_max_drawdown(s)
    assert r["peak_idx"] == 1 and r["trough_idx"] == 3
    assert r["dd_pct"] == pytest.approx(-50.0)
    assert r["interval_steps"] == 2 and r["interval_rows"] == 3
    assert r["peak_date"] == "2020-01-02" and r["trough_date"] == "2020-01-04"
    assert r["calendar_days"] == 2


def test_max_drawdown_uses_running_max_not_global_min():
    # 峰在后：100 -> 80 -> 120 -> 60。runmax 在 120，谷 60，dd=-50%（不是 60/100-1=-40%）
    s = _series([(100, 0), (80, 0), (120, 0), (60, 0)])
    r = m.find_max_drawdown(s)
    assert r["peak_idx"] == 2 and r["trough_idx"] == 3
    assert r["dd_pct"] == pytest.approx(-50.0)


def test_max_drawdown_tie_keeps_earliest():
    # 两处同样深 -50%：120->60 与 100->50，取最早那段
    s = _series([(120, 0), (60, 0), (100, 0), (120, 0), (60, 0)])
    r = m.find_max_drawdown(s)
    assert r["peak_idx"] == 0 and r["trough_idx"] == 1


def test_no_drawdown_sample_is_flagged_not_crash():
    s = _series([(100, 100), (105, 0), (110, 0), (120, 0)])
    r = m.find_max_drawdown(s)
    assert r["is_drawdown"] is False
    assert r["dd_pct"] == 0.0
    assert r["interval_steps"] == 0
    assert r["peak_idx"] == r["trough_idx"] == 3


def test_max_drawdown_rejects_short_series():
    with pytest.raises(ValueError):
        m.find_max_drawdown([])
    with pytest.raises(ValueError):
        m.find_max_drawdown(_series([(100, 0)]))


# ---------- 敞口 ----------

def test_exposure_formula_and_guard():
    assert m.exposure({"nav": 100.0, "cash": 40.0, "date": "x"}) == pytest.approx(0.6)
    assert m.exposure({"nav": 100.0, "cash": 0.0, "date": "x"}) == pytest.approx(1.0)
    assert m.exposure({"nav": 100.0, "cash": 100.0, "date": "x"}) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        m.exposure({"nav": 0.0, "cash": 0.0, "date": "x"})


def test_band_boundaries():
    assert m.band_of(0.0) == 0
    assert m.band_of(0.001) == 1
    assert m.band_of(0.5) == 2          # 左闭
    assert m.band_of(0.8) == 3
    assert m.band_of(0.95) == 4
    assert m.band_of(1.0) == 4


# ---------- 区间统计 ----------

def _iv_fixture():
    # 3 行：nav 100(exp 0.00) -> 100(exp 0.50) -> 50(exp 1.00)
    nav = [(100, 100), (100, 50), (50, 0)]
    cash = [(100, 100), (100, 50), (50, 0)]
    s = _series(nav)
    return m.interval_stats(s, 0, 2, pre_days=20), s


def test_interval_stats_basics():
    iv, _ = _iv_fixture()
    assert iv["rows"] == 3
    assert iv["exposure_at_peak_pct"] == pytest.approx(0.0)
    assert iv["exposure_at_trough_pct"] == pytest.approx(100.0)
    assert iv["avg_exposure_pct"] == pytest.approx(50.0)
    assert iv["median_exposure_pct"] == pytest.approx(50.0)
    assert iv["max_exposure_pct"] == pytest.approx(100.0)
    assert iv["min_exposure_pct"] == pytest.approx(0.0)
    # 对数跌幅 = ln(50/100) = -0.6931；累计收益 -50%
    assert iv["log_decline"] == pytest.approx(-0.693147, abs=1e-6)
    assert iv["cum_return_pct"] == pytest.approx(-50.0, abs=1e-6)
    # 分带覆盖全部转移，share 之和 = 100%
    assert sum(b["steps"] for b in iv["bands"]) == 2
    assert sum(b["share_of_decline_pct"] for b in iv["bands"]) == pytest.approx(100.0, abs=0.1)


def test_pre_window_clips_and_marks_short():
    iv, _ = _iv_fixture()                # 峰在 0 行 -> 峰前窗口 0 行
    assert iv["pre_window"]["rows"] == 0
    assert iv["pre_window"]["short"] is True
    assert iv["pre_window"]["avg_exposure_pct"] is None
    # 峰在 2 行、窗口 20 -> 只有 2 行，short=True 且均值只算这 2 行
    s2 = _series([(100, 100), (100, 0), (120, 0), (60, 0)])
    iv3 = m.interval_stats(s2, 2, 3, pre_days=20)
    assert iv3["pre_window"]["rows"] == 2
    assert iv3["pre_window"]["avg_exposure_pct"] == pytest.approx(50.0)   # (0% + 100%)/2


def test_interval_stats_rejects_empty_span():
    s = _series([(100, 0), (90, 0)])
    with pytest.raises(ValueError):
        m.interval_stats(s, 1, 1)


# ---------- 读盘 ----------

def test_load_dump_rejects_bad_structures(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"foo": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        m.load_dump(str(p))
    p.write_text(json.dumps({"navs": {"nav": [_row("2020-01-01", 100, 50)]}}), encoding="utf-8")
    with pytest.raises(ValueError):
        m.load_dump(str(p))            # 缺 cash 臂
    p.write_text(json.dumps({"navs": {"nav": [{"date": "2020-01-01", "nav": 100}],
                              "cash": [{"date": "2020-01-01", "nav": 100}]}}), encoding="utf-8")
    with pytest.raises(ValueError):
        m.load_dump(str(p))            # 行缺 cash


# ---------- 端到端（合成） ----------

def test_audit_passes_and_flags():
    doc = _doc([(100, 100), (120, 0), (90, 20), (60, 10), (80, 40)])
    res = m.audit(doc, expected_dd=-50.0, tol=0.01)
    assert res["nav"]["max_drawdown"]["dd_pct"] == pytest.approx(-50.0)
    assert res["flags"] == []
    assert all(c["ok"] for c in res["checks"])
    # 期望值故意写错 -> dd_drift flag
    bad = m.audit(doc, expected_dd=-45.0, tol=0.01)
    assert any("dd_drift" in f for f in bad["flags"])
    assert bad["checks"][0]["ok"] is False
    # 无回撤样本 -> no_drawdown flag、区间检查失败但不抛
    flat = m.audit(_doc([(100, 100), (110, 0), (120, 0)]), expected_dd=0.0)
    assert "no_drawdown" in flat["flags"]


def test_audit_rejects_misaligned_arms():
    doc = _doc([(100, 100), (90, 0), (80, 0)])
    doc["navs"]["cash"][1]["date"] = "2020-02-01 00:00:00"
    with pytest.raises(ValueError):
        m.audit(doc)


def test_main_rc_codes(tmp_path):
    good = _doc([(100, 100), (120, 0), (90, 20), (60, 10), (80, 40)])
    p = tmp_path / "good.json"
    p.write_text(json.dumps(good), encoding="utf-8")
    assert m.main(["--dump", str(p), "--expected-dd", "-50", "--out", "", "--json-out", ""]) == 0
    assert m.main(["--dump", str(p), "--expected-dd", "-45", "--out", "", "--json-out", ""]) == 1
    assert m.main(["--dump", str(tmp_path / "nope.json"), "--out", "", "--json-out", ""]) == 2
    assert m.main(["--dump", str(p), "--expect-sha", "deadbeef", "--out", "", "--json-out", ""]) == 2


def test_render_markdown_mentions_verdicts():
    doc = _doc([(100, 100), (120, 0), (90, 20), (60, 10), (80, 40)])
    res = m.audit(doc, expected_dd=-50.0)
    res["meta"]["fp_nav"] = {"sha256": "a" * 64, "size": 1, "mtime": "2026-12-08T02:00:00",
                             "path": "x"}
    md = m.render_markdown(res)
    assert "最大回撤" in md and "-50.00%" in md
    assert "峰前窗口" in md and "分带" in md


# ---------- 真实落盘（只读端到端） ----------

@pytest.mark.skipif(not REAL_DUMP.exists(), reason="q-387 dump 不在本机")
def test_real_dump_reproduces_q387_7734():
    fp_before = m.fingerprint(str(REAL_DUMP))
    doc = m.load_dump(str(REAL_DUMP))
    doc["_source_path"] = str(REAL_DUMP)
    res = m.audit(doc)

    nav_dd = res["nav"]["max_drawdown"]
    assert nav_dd["dd_pct"] == pytest.approx(-77.34, abs=0.01)          # 验收：差 ≤ 0.01pp
    assert nav_dd["peak_date"] == "2021-12-14"
    assert nav_dd["trough_date"] == "2026-12-02"
    assert nav_dd["interval_steps"] > 0                                 # 验收：区间天数 > 0

    iv = res["nav"]["interval"]
    assert iv["avg_exposure_pct"] == pytest.approx(80.13, abs=0.01)
    assert iv["median_exposure_pct"] == pytest.approx(87.88, abs=0.02)
    assert iv["exposure_at_peak_pct"] == pytest.approx(99.99, abs=0.01)
    assert iv["pre_window"]["rows"] == 7 and iv["pre_window"]["short"] is True
    assert iv["pre_window"]["avg_exposure_pct"] == pytest.approx(81.15, abs=0.02)

    cash_dd = res["cash"]["max_drawdown"]
    assert cash_dd["dd_pct"] == pytest.approx(-56.95, abs=0.01)
    assert cash_dd["peak_date"] == nav_dd["peak_date"]
    assert cash_dd["trough_date"] == nav_dd["trough_date"]

    assert res["flags"] == []
    assert all(c["ok"] for c in res["checks"])
    # 只读：读一遍前后指纹不变
    assert m.fingerprint(str(REAL_DUMP))["sha256"] == fp_before["sha256"]
