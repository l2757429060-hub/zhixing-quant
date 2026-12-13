"""tests/test_mde_wait.py — MDE 与等待时间（q-156）

守四件事：
1. t 与波动按 ddof=1 算，且能复现锚点报告里的 t（口径同源，不是另算一套）；
2. MDE / 月数两条路径的公式各自正确（用可手算的合成序列钉死），IR 路径能用 alpha_power 的
   required_months 反证；
3. n<3 判 INSUFFICIENT：两条记录也能算出「显著」的那种假数字不许出现；
4. 不宣布盈利：结果与报告里 promotion_allowed 恒为 false。

只读 tmp 锚点，不碰真实报告（别的 tick 会重跑 alpha_power）。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mde_wait_under_test", ROOT / "research" / "mde_wait.py")
mw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mw)


def _anchor(tmp_path: Path, monthly: list[float], **over) -> Path:
    payload = {"meta": {"run_at": "2026-12-06T15:34:17+08:00"},
               "alpha": {"t_stat": 0.3, "info_ratio": 0.26, "alpha_annual": 0.03},
               "power": {"required_months": 1396, "z_alpha": 1.959964, "z_power": 0.841621},
               "monthly": [{"month": f"m{i}", "excess": v} for i, v in enumerate(monthly)]}
    payload.update(over)
    path = tmp_path / "alpha.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _main(argv):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = mw.main(argv)
    text = buf.getvalue().strip()
    return code, text


def test_stats_match_hand_computation():
    """均值/标准差/ t 手算核对：序列 [0.01, -0.01, 0.02] → mean 0.006667、std 0.015275、t 0.7559。"""
    st = mw.stats([0.01, -0.01, 0.02])
    assert st["state"] == "OK" and st["n"] == 3
    assert abs(st["mean"] - 0.00666667) < 1e-6
    assert abs(st["std"] - 0.01527525) < 1e-6
    assert abs(st["t"] - 0.00666667 / 0.01527525 * (3 ** 0.5)) < 1e-6


def test_insufficient_when_less_than_three_months(tmp_path):
    """两条记录不给结论（rc=2），也不许算 t。"""
    code, text = _main(["--anchor", str(_anchor(tmp_path, [0.01, 0.02])), "--json"])
    assert code == 2
    assert "INSUFFICIENT" in text


def test_mde_formula_is_za_plus_zb_over_sqrt_n():
    """MDE = (z_a+z_b)·σ/√n：n=17、σ 已知时手算可核。"""
    st = {"n": 17, "state": "OK", "mean": 0.0027, "std": 0.0363, "t": 0.3,
          "annual_mean": 0.032, "sharpe_like": 0.26}
    block = mw.mde(st, 17)
    expected = (1.959964 + 0.841621) * 0.0363 / (17 ** 0.5)
    assert abs(block["monthly"] - expected) < 1e-12
    assert abs(block["annual"] - expected * 12) < 1e-12


def test_months_to_t_and_ir_paths_agree_on_anchor():
    """真锚点口径（σ=3.63%、μ=0.27%/月、IR 0.26）：波动路径 ≈ IR 路径，且能复现 1396。"""
    st = {"n": 17, "state": "OK", "mean": 0.002725, "std": 0.036339, "t": 0.309,
          "annual_mean": 0.0327, "sharpe_like": 0.26}
    vol_t = mw.months_to_t(st, 1.959964, 0.0)
    vol_pow = mw.months_to_t(st, 1.959964, 0.841621)
    ir_pow = mw.months_by_ir(0.26, 1.959964, 0.841621)
    assert 650 < vol_t < 720, vol_t
    assert 1350 < vol_pow < 1450, vol_pow
    assert abs(vol_pow - ir_pow) < 20, (vol_pow, ir_pow)
    assert abs(ir_pow - 1396) < 6


def test_evaluate_end_to_end_reproduces_reported_months(tmp_path):
    """走 main --json：复现 required_months → rc=0，且 promotion_allowed=false。"""
    monthly = [0.01, -0.01] * 8 + [0.02]  # 17 条，均值 0.00118、波动适中
    code, text = _main(["--anchor", str(_anchor(tmp_path, monthly)), "--json"])
    out = json.loads(text.splitlines()[-1])
    assert code == 0, out
    assert out["promotion_allowed"] is False
    assert out["reproduce_reported"]["ok"] is True
    assert out["wait_range"]["fast"] < out["wait_range"]["slow"]


def test_evaluate_flags_when_anchor_months_mismatch(tmp_path):
    """锚点写的 required_months 与公式算不出来的一致 → rc=3，不许照常出数。"""
    monthly = [0.01, -0.01] * 8 + [0.02]
    path = _anchor(tmp_path, monthly)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["power"]["required_months"] = 300
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    code, text = _main(["--anchor", str(path), "--json"])
    out = json.loads(text.splitlines()[-1])
    assert code == 3
    assert out["reproduce_reported"]["ok"] is False
    assert "复现不上" in out["reason"]


def test_report_marks_promotion_allowed_false(tmp_path):
    """报告必须写 promotion_allowed=false，并写明样本内/滚动更新。"""
    monthly = [0.01, -0.01] * 8 + [0.02]
    report = tmp_path / "r.md"
    code, text = _main(["--anchor", str(_anchor(tmp_path, monthly)), "--write",
                        "--report", str(report)])
    assert code == 0
    body = report.read_text(encoding="utf-8")
    assert "promotion_allowed=false" in body
    assert "样本内" in body and "滚动" in body
