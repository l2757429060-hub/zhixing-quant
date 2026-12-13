"""慢因子半衰期分析的纯函数测试：截面排名、IC、半衰期上界语义、闸门、报告不崩。

不吃真实数据（`data/` 缺失也要过），用 30~40 个代码的合成面板，
守的是口径本身：排名只在截面够数的日子出现、IC 用 Spearman、ρ 全程不破 0.5 时记 capped。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import slow_factor_halflife as sf
from research import slow_factor_report as sr

pytestmark = pytest.mark.filterwarnings("ignore:invalid value encountered in divide")


def panel(n_dates: int = 40, n_codes: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    codes = [f"{i:06d}" for i in range(n_codes)]
    rows = []
    for i, code in enumerate(codes):
        for j, day in enumerate(dates):
            rows.append({"date": day, "code": code, "close": 10.0 + i, "turnover": 1.0,
                         "market_cap": 1e9 * (i + 1) * (1 + 0.01 * j),
                         "lowvol60": -0.01 * i, "smallcap": float(i), "lowturn20": float(-i),
                         "longrev": float(i) * 0.5})
    return pd.DataFrame(rows)


def test_rank_wide_pct_and_min_cross():
    p = panel(n_dates=3, n_codes=6)
    p = p[p["date"] == p["date"].iloc[0]].copy()          # 单日 6 只
    wide = sf.rank_wide(p, "smallcap", min_cross=3)
    assert wide.shape == (1, 6)
    assert wide.iloc[0].notna().all()
    assert float(wide.iloc[0].max()) == pytest.approx(1.0)
    # 截面不足 min_cross 的日子整行 NaN，不许偷偷用少样本排名
    assert sf.rank_wide(p, "smallcap", min_cross=10).iloc[0].isna().all()


def test_composite_is_mean_of_ranks():
    p = panel(n_dates=2, n_codes=30)
    c = sf.composite_from(p, ["smallcap", "lowturn20"])
    a = sf.rank_wide(p, "smallcap")
    b = sf.rank_wide(p, "lowturn20")
    assert c.equals((a + b) / 2)


def test_ic_and_top_matches_rank_correlation():
    p = panel(n_dates=2, n_codes=40)
    frame = sf.rank_wide(p, "smallcap")                           # 截面百分位
    fwd = frame * 0.01                                            # 前瞻收益与分数完全同序
    out = sf.ic_and_top(frame, fwd)
    assert out["ic_mean"] == pytest.approx(1.0)
    expect = float(frame.iloc[0].nlargest(sf.ov.TOP_N).mean()) * 0.01
    assert out["top_fwd_mean"] == pytest.approx(expect, abs=1e-5)   # 输出保留 5 位小数
    assert out["ic_pos_share"] == 1.0


def test_measure_marks_capped_when_rho_never_breaks_half():
    p = panel(n_dates=40, n_codes=30)
    static = sf.composite_from(p, ["smallcap"])                  # 分数不随时间变 → ρ≡1
    fwd = sf.forward_returns(p, 5)
    m = sf.measure("static", static, fwd)
    assert m["half_life_capped"] is True
    assert m["half_life_days"] is None
    assert sr._hl(m) == f"≥{sf.HL_MAX}"


def test_gate_pass_and_fail():
    good = {"profile": {str(h): {"mean": v, "rho": sf.BASE_RHO[h]}
                        for h, v in sf.BASE_RETENTION.items()}, "half_life_days": 3.6}
    assert sf.gate(good)["ok"] is True
    bad = {"profile": {str(h): {"mean": v, "rho": sf.BASE_RHO[h]}
                       for h, v in sf.BASE_RETENTION.items()}, "half_life_days": 3.6}
    bad["profile"]["1"]["mean"] = 0.30                            # 偏离 0.25 > 0.05
    out = sf.gate(bad)
    assert out["ok"] is False and "retention@1" in out["fails"][0]


def test_singles_payload_corr_is_symmetric():
    p = panel(n_dates=10, n_codes=30)
    fwd = sf.forward_returns(p, 3)
    sg = sf.singles_payload(p, fwd)
    for a in sf.SLOW:
        for b in sf.SLOW:
            assert sg["corr"][a][b] == pytest.approx(sg["corr"][b][a], abs=1e-9)
        assert sg["corr"][a][a] == pytest.approx(1.0)


def test_render_smoke_has_tables_and_no_nan_text():
    p = panel(n_dates=30, n_codes=30)
    fwd = sf.forward_returns(p, 3)
    base = sf.composite_from(p, ["smallcap"])
    slow = sf.composite_from(p, sf.SLOW)
    vs = [sf.measure(n, f, fwd) for n, f in (
        ("baseline8", base), ("slow4", slow), ("blend_5050", (base + slow) / 2),
        ("baseline8_ema10", base), ("slow4_ema10", slow))]
    payload = {"meta": {"run_at": "t", "window": ["a", "b"], "n_dates": 30, "n_codes": 30,
                        "top_n": 30, "fwd_h": 3},
               "gate": {"ok": True, "fails": []}, "variants": vs,
               "singles": sf.singles_payload(p, fwd)}
    md = sr.render(payload)
    assert "## 结论" in md and "| 变体 |" in md
    assert "None" not in md and "NaN" not in md          # 占位符统一走「—」，不漏 Python 字面量


# ---- q-449：单路 / 高 IC 子集 / 与 b-051 对账 -------------------------------------

def _ic(ic_means: dict[str, float]) -> dict[str, dict[str, object]]:
    return {c: {"ic_mean": ic_means[c]} for c in sf.SLOW}


def test_select_high_ic_threshold_then_orthogonal_greedy():
    """门槛先筛 IC，正交臂再按 IC 降序贪心避开重样；两臂成员必须能分开。"""
    ic = _ic({"lowvol60": 0.089, "smallcap": 0.050, "lowturn20": 0.114, "longrev": 0.067})
    corr = {a: {b: (1.0 if a == b else 0.0) for b in sf.SLOW} for a in sf.SLOW}
    for a, b, v in (("lowvol60", "lowturn20", 0.66), ("lowvol60", "longrev", 0.53),
                    ("lowturn20", "longrev", 0.39), ("lowturn20", "smallcap", -0.14),
                    ("longrev", "smallcap", 0.18), ("lowvol60", "smallcap", 0.08)):
        corr[a][b] = corr[b][a] = v
    out = sf.select_high_ic(ic, corr, threshold=0.08, orth_max=0.5)
    assert out["members"] == ["lowturn20", "lowvol60"]            # IC ≥0.08 的两路
    assert out["orth_members"] == ["lowturn20", "longrev", "smallcap"]  # 低波与低换手 0.66 被跳过
    assert out["ic_by_factor"]["lowturn20"] == 0.114
    # 门槛抬高到没人过 → members 空，正交臂照旧工作（两臂不能一起消失）
    strict = sf.select_high_ic(ic, corr, threshold=0.20, orth_max=0.5)
    assert strict["members"] == [] and strict["orth_members"] == out["orth_members"]


def test_b051_check_pass_and_fail():
    """复现 b-051 的对账闸：全对上 = ok，任一项偏出容差 = FAIL 并指名。"""
    def frame(ret: float = 0.0, rho_shift: float = 0.0) -> dict[str, object]:
        return {"profile": {str(h): {"mean": v + ret, "rho": sf.B051["rho"][h] + rho_shift}
                            for h, v in sf.B051["retention"].items()},
                "half_life_days": sf.B051["half_life_days"],
                "monthly_turnover": sf.B051["monthly_turnover"],
                "ic_mean": sf.B051["ic_mean"]}
    assert sf.b051_check(frame())["ok"] is True
    out = sf.b051_check(frame(ret=0.05))
    assert out["ok"] is False and out["fails"] and "retention@1" in out["fails"][0]
    assert sf.b051_check(frame(rho_shift=0.2))["fails"]              # ρ 偏 0.2 > 0.03
    assert sf.b051_check({**frame(), "half_life_days": 70.0})["ok"] is False   # 差 11.9 日 > 2


def test_render_smoke_with_high_ic_arms():
    """带新两臂的 payload 也要渲染成功：多两张表、结论多两条，且不漏 None/NaN。"""
    p = panel(n_dates=30, n_codes=30)
    fwd = sf.forward_returns(p, 3)
    base = sf.composite_from(p, ["smallcap"])
    slow = sf.composite_from(p, sf.SLOW)
    hi = (sf.rank_wide(p, "lowturn20") + sf.rank_wide(p, "lowvol60")) / 2
    vs = [sf.measure(n, f, fwd) for n, f in (
        ("baseline8", base), ("slow4", slow), ("blend_5050", (base + slow) / 2),
        ("baseline8_ema10", base), ("slow4_ema10", slow),
        ("single_smallcap", sf.rank_wide(p, "smallcap")),
        ("single_lowturn20", sf.rank_wide(p, "lowturn20")),
        ("slowHighIC", hi), ("slowHighIC_orth", slow))]
    payload = {"meta": {"run_at": "t", "window": ["a", "b"], "n_dates": 30, "n_codes": 30,
                        "top_n": 30, "fwd_h": 3},
               "gate": {"ok": True, "fails": []}, "variants": vs,
               "high_ic": {"threshold": 0.08, "orth_max_corr": 0.5,
                           "members": ["lowturn20", "lowvol60"],
                           "orth_members": ["lowturn20", "longrev", "smallcap"],
                           "ic_by_factor": {"lowturn20": 0.114}},
               "b051_check": {"ok": True, "fails": [], "ref": "b-051"},
               "singles": sf.singles_payload(p, fwd)}
    md = sr.render(payload)
    assert "## 高 IC 子集 vs b-051 四路等权" in md and "## 单路慢因子各自的名单寿命" in md
    assert "slowHighIC" in md and "与 b-051" in md
    assert "None" not in md and "NaN" not in md
