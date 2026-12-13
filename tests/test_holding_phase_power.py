"""q-847 持有期档位最小可辨识差：极差法 sd、两种门槛、三态判词。

覆盖验收要求的三种情形：sd=0（退化）、单点（n=1，sd 估不出）、正常多相位。
d2 常数与数值积分对账（2.326/3.078/3.735/4.322），以及输入结构校验和端到端 rc。
"""
from __future__ import annotations

import importlib.util
import json

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "holding_phase_power.py"


def _load():
    spec = importlib.util.spec_from_file_location("holding_phase_power_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


hpp = _load()


# ---------------------------------------------------------------- d2 常数

@pytest.mark.parametrize("n,ref", [(5, 2.326), (10, 3.078), (20, 3.735), (40, 4.322)])
def test_expected_range_matches_textbook(n, ref):
    assert hpp.expected_range(n) == pytest.approx(ref, abs=0.01)


def test_range_quantiles_bracket_median():
    lo, hi = hpp.range_quantile(10, 0.05), hpp.range_quantile(10, 0.95)
    assert 0 < lo < hpp.range_quantile(10, 0.5) < hi


# ---------------------------------------------------------------- sd 三情形

def test_sd_normal_case_from_span():
    # 参照窗 N=5：span 17.86pp、n=5 → 17.86/2.326 ≈ 7.6776
    sd = hpp.sd_from_span(17.86, 5)
    assert sd == pytest.approx(7.68, abs=0.01)
    ci = hpp.sd_ci90(17.86, 5)
    assert ci[0] < sd < ci[1]
    assert ci[0] == pytest.approx(4.63, abs=0.05)


def test_sd_zero_case_is_zero_and_thresholds_follow_other_tier():
    assert hpp.sd_from_span(0.0, 5) == 0.0
    assert hpp.sd_ci90(0.0, 5) is None
    # 一档 sd=0：门槛只剩另一档
    mdd_single = hpp.mdd(hpp.se_single(0.0, 4.0))
    mdd_avg = hpp.mdd(hpp.se_average(0.0, 4.0, 5, 10))
    assert mdd_single == pytest.approx(1.96 * 4.0)
    assert mdd_avg == pytest.approx(1.96 * 4.0 / (10 ** 0.5))
    # 两档都 sd=0：门槛为 0，非零档差直接可辨识；零档差仍不可辨识
    assert hpp.judge(3.0, hpp.mdd(0.0), hpp.mdd(0.0)) == hpp.READABLE
    assert hpp.judge(0.0, hpp.mdd(0.0), hpp.mdd(0.0)) == hpp.UNREADABLE


def test_single_phase_case_is_not_estimable():
    assert hpp.sd_from_span(5.0, 1) is None
    assert hpp.sd_from_span(5.0, None) is None
    assert hpp.sd_ci90(5.0, 1) is None
    # 单点档参与的任何配对都判不可判，而不是当成 sd=0
    assert hpp.judge(9.0, None, None) == hpp.UNKNOWN


# ---------------------------------------------------------------- 门槛与判词

def test_se_and_mdd_forms():
    assert hpp.se_single(3.0, 4.0) == pytest.approx(5.0)
    assert hpp.se_average(3.0, 4.0, 9, 16) == pytest.approx((1.0 + 1.0) ** 0.5)
    assert hpp.mdd(hpp.se_single(3.0, 4.0)) == pytest.approx(1.96 * 5.0)


def test_judge_three_states_order():
    m_single, m_avg = 20.0, 8.0
    assert hpp.judge(25.0, m_single, m_avg) == hpp.READABLE   # 过单相位门槛
    assert hpp.judge(-25.0, m_single, m_avg) == hpp.READABLE  # 方向不影响可辨识
    assert hpp.judge(12.0, m_single, m_avg) == hpp.MARGINAL   # 只过 iid 下界
    assert hpp.judge(3.0, m_single, m_avg) == hpp.UNREADABLE
    assert hpp.judge(0.0, 20.0, 8.0) == hpp.UNREADABLE


def test_n_needed_grows_as_delta_shrinks():
    assert hpp.n_needed(7.68, 6.89, 3.87) == 28
    assert hpp.n_needed(7.68, 6.89, 1.0) > 100
    assert hpp.n_needed(7.68, 6.89, 0.0) is None


# ---------------------------------------------------------------- 输入与结构

def _doc(windows=("reference", "under_test")):
    sweep, meta_windows = {}, {}
    for w, days in zip(windows, (349, 242)):
        tiers = [
            {"every_days": 5, "phases": 5, "net16": {"mean": -0.1326, "min": -0.2328, "max": -0.0543, "span": 0.1786},
             "net_rt": {"mean": -0.1158, "min": -0.2164, "max": -0.0374, "span": 0.1790},
             "phase_avg_alpha16": -0.1326, "phase_avg_t16": -2.147},
            {"every_days": 10, "phases": 10, "net16": {"mean": -0.0939, "min": -0.2005, "max": 0.0115, "span": 0.2120},
             "net_rt": {"mean": -0.0840, "min": -0.1907, "max": 0.0216, "span": 0.2123},
             "phase_avg_alpha16": -0.0939, "phase_avg_t16": -1.57},
        ]
        sweep[w] = tiers
        meta_windows[w] = {"window": ["2025-07-01", "2026-12-04"], "n_codes": 300, "n_days": days}
    return {"meta": {"tiers": [5, 10], "windows": meta_windows, "run_at": "2026-12-07T10:20:19+08:00"},
            "sweep": sweep}


def test_load_input_rejects_missing_and_broken(tmp_path):
    with pytest.raises(hpp.InputError):
        hpp.load_input(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text('{"meta": {"windows": {}}, "sweep": {}}', encoding="utf-8")
    with pytest.raises(hpp.InputError):
        hpp.load_input(bad)
    broken = tmp_path / "broken.json"
    d = _doc()
    del d["sweep"]["reference"][0]["net16"]["span"]
    broken.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(hpp.InputError):
        hpp.load_input(broken)


def test_analyse_pair_counts_and_stats():
    res = hpp.analyse(_doc(), "net16")
    ref = res["windows"]["reference"]
    assert len(ref["tiers"]) == 2 and len(ref["adjacent"]) == 1 and len(ref["all_pairs"]) == 1
    p = ref["adjacent"][0]
    assert p["delta_pp"] == pytest.approx(3.87, abs=0.001)
    assert p["sd_from_pp"] == pytest.approx(7.68, abs=0.01)
    assert p["mdd_single_pp"] == pytest.approx(20.22, abs=0.05)
    assert p["verdict"] == hpp.UNREADABLE
    # TS 旁证：|α/t| 推出的 SE → 两档独立门槛
    assert p["mdd_ts_pp"] == pytest.approx(16.84, abs=0.1)


def test_single_phase_tier_poisons_pairs():
    d = _doc()
    d["sweep"]["reference"][1]["phases"] = 1
    res = hpp.analyse(d, "net16")
    p = res["windows"]["reference"]["adjacent"][0]
    assert p["sd_to_pp"] is None and p["mdd_single_pp"] is None
    assert p["verdict"] == hpp.UNKNOWN


def _res(ref_pairs, test_pairs):
    return {"windows": {
        "reference": {"all_pairs": ref_pairs, "adjacent": [], "tiers": [], "label": "ref", "n_days": 349},
        "under_test": {"all_pairs": test_pairs, "adjacent": [], "tiers": [], "label": "test", "n_days": 242},
    }}


def test_combine_requires_both_windows_and_same_sign():
    ref = [{"pair": "N=5→10", "delta_pp": 11.31, "mdd_single_pp": 5.0, "verdict": hpp.READABLE}]
    # 两窗都过线且同号 → 可辨识
    rows = hpp.combine(_res(ref, [
        {"pair": "N=5→10", "delta_pp": 6.0, "mdd_single_pp": 5.0, "verdict": hpp.READABLE}]))
    assert rows[0]["combined"] == hpp.READABLE and rows[0]["cross_window_sign_agree"] is True
    # 一窗过线另一窗没判 → 边缘（窗口性质）
    rows = hpp.combine(_res(ref, [
        {"pair": "N=5→10", "delta_pp": 1.0, "mdd_single_pp": 5.0, "verdict": hpp.UNREADABLE}]))
    assert rows[0]["combined"] == hpp.MARGINAL
    # 两窗都过线但方向相反 → 不能叫可辨识
    rows = hpp.combine(_res(ref, [
        {"pair": "N=5→10", "delta_pp": -7.0, "mdd_single_pp": 5.0, "verdict": hpp.READABLE}]))
    assert rows[0]["combined"] == hpp.MARGINAL
    # 独立窗缺这对 → 不可判
    rows = hpp.combine(_res(ref, []))
    assert rows[0]["combined"] == hpp.UNKNOWN


# ---------------------------------------------------------------- 端到端

def test_cli_no_report_rc0(tmp_path, capsys):
    p = tmp_path / "in.json"
    p.write_text(json.dumps(_doc()), encoding="utf-8")
    rc = hpp.main(["--input", str(p), "--no-report"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "sd=" in out and "不可辨识" in out


def test_cli_missing_input_rc2(tmp_path, capsys):
    rc = hpp.main(["--input", str(tmp_path / "nope.json"), "--no-report"])
    assert rc == 2
    assert "INPUT_ERROR" in capsys.readouterr().err


def test_report_render_has_required_sections():
    d = _doc()
    res16 = hpp.analyse(d, "net16")
    res_rt = hpp.analyse(d, "net_rt")
    text = hpp.render_report(res16, res_rt, d, hpp.combine(res16))
    for needle in ("## 1.", "## 3.", "## 4.", "## 6.", "n_needed", "不可辨识"):
        assert needle in text


@pytest.mark.skipif(not (ROOT / "reports" / "holding_period_ab_2026.json").exists(), reason="缺 q-408 落盘")
def test_self_check_passes_on_real_input():
    doc = hpp.load_input(ROOT / "reports" / "holding_period_ab_2026.json")
    assert hpp.self_check(doc) == []
