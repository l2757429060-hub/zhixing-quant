"""q-746 tests：cost_grid N30 非线性逐格残差审计。

离线夹具覆盖：精确线性格（跨度应当只剩分母）、缺键跳过、单格退化、
同成本异成分标记、真实文件端到端与 rc。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import cost_grid_nonlinearity as m

ROOT = Path(__file__).resolve().parent.parent


def _row(cost, excess, slip=0, stamp=0, impact=0, bench=0.05, net=None):
    """造一行最小可用格：四字段齐全。"""
    return {"turnover_cost_bp": cost, "excess_annual": excess,
            "annual_net": excess + bench if net is None else net,
            "bench_annual": bench,
            "slippage_bp": slip, "stamp_duty_bp": stamp, "impact_bp": impact}


def _linear_rows(base=3.0, costs=(8.0, 13.0, 18.0, 23.0), gross=0.10, slope=0.002):
    rows = [_row(base, gross)]
    for c in costs:
        rows.append(_row(c, gross - slope * (c - base)))
    return rows


# ---------- 拟合 ----------

def test_fit_exact_line_gives_zero_residuals():
    a, b, res = m.fit([1.0, 2.0, 3.0], [5.0, 7.0, 9.0])
    assert a == pytest.approx(3.0) and b == pytest.approx(2.0)
    assert all(abs(x) < 1e-12 for x in res)


def test_fit_degrades_on_single_point_or_constant_x():
    assert m.fit([5.0], [3.0]) == (3.0, 0.0, [0.0])
    a, b, res = m.fit([5.0, 5.0], [1.0, 3.0])
    assert b == 0.0 and res == [0.0, 0.0] and a == pytest.approx(2.0)


# ---------- 精确线性格：跨度只剩分母 ----------

def test_exact_linear_grid_has_zero_net_span():
    rows = _linear_rows()
    res = m.analyse(rows)
    # 线性成本下，按净成本口径 k 就该是常数
    assert res["k_net"]["span_pct"] == pytest.approx(0.0, abs=1e-9)
    # 原口径（分母 c）的跨度是纯分母伪影，可解析预测
    base = 3.0
    ks = [0.002 * (c - base) / c for c in (8.0, 13.0, 18.0, 23.0)]
    expect = (max(ks) - min(ks)) / (sum(ks) / len(ks)) * 100
    assert res["k_raw"]["span_pct"] == pytest.approx(expect, rel=1e-9)
    assert res["resid"]["max_abs_pp"] == pytest.approx(0.0, abs=1e-9)
    assert res["k_linear"]["span_pct"] == pytest.approx(res["k_raw"]["span_pct"], rel=1e-9)


# ---------- 缺键跳过 ----------

def test_rows_missing_required_keys_are_skipped_not_imputed(tmp_path):
    doc = {"rows": [_row(3.0, 0.10),
                    {"turnover_cost_bp": 8.0, "annual_net": 0.08},          # 缺 excess/bench
                    _row(13.0, 0.08)], "meta": {}}
    path = tmp_path / "grid.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    _doc, rows, skipped = m.load_rows(str(path))
    assert len(rows) == 2 and len(skipped) == 1
    assert skipped[0]["missing"] == ["excess_annual", "bench_annual"]
    # 跳过之后仍然能算，不静默补值
    res = m.analyse(rows)
    assert res["n_cells"] == 1


def test_empty_or_broken_file_is_audit_error(tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text('{"rows": []}', encoding="utf-8")
    with pytest.raises(m.AuditError):
        m.load_rows(str(empty))
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(m.AuditError):
        m.load_rows(str(broken))


# ---------- 单格退化 ----------

def test_single_cell_degrades_without_crash():
    rows = [_row(3.0, 0.10), _row(8.0, 0.09)]
    res = m.analyse(rows)
    assert res["n_cells"] == 1
    assert res["k_raw"]["span_pct"] is None          # 一格没有跨度
    assert res["k_net"]["span_pct"] is None
    assert res["resid"]["max_abs_pp"] == pytest.approx(0.0, abs=1e-12)
    bad = m.check_expect(res, None, None)
    assert any("DEGRADED" in x for x in bad)


# ---------- 同成本异成分 ----------

def test_same_cost_split_is_flagged(tmp_path):
    rows = [_row(3.0, 0.10),
            _row(8.0, 0.083, slip=5), _row(8.0, 0.084, stamp=10),   # 同成本差 0.1pp
            _row(13.0, 0.071)]
    res = m.analyse(rows)
    assert any("SAME_COST_SPLIT" in f for f in res["flags"])
    # 真实文件的 0.04pp 在容差内，不应报
    rows2 = [_row(3.0, 0.10), _row(8.0, 0.0837, slip=5), _row(8.0, 0.0841, stamp=10),
             _row(13.0, 0.071)]
    assert not any("SAME_COST_SPLIT" in f for f in m.analyse(rows2)["flags"])


# ---------- 真实文件端到端 ----------

@pytest.mark.skipif(not (ROOT / m.GRID_PATH).exists(), reason="cost_grid 落盘文件不存在")
def test_real_grid_reproduces_q731_flags():
    _doc, rows, skipped = m.load_rows(str(ROOT / m.GRID_PATH))
    res = m.analyse(rows)
    assert res["n_rows"] == 30 and res["n_cells"] == 29          # 最便宜格退出矩阵
    assert res["k_raw"]["span_pct"] == pytest.approx(34.75, abs=m.TOL_SPAN)
    assert res["resid"]["max_abs_pp"] == pytest.approx(0.11, abs=m.TOL_RESID)
    assert res["resid"]["top"][0]["cost_bp"] == 48.0              # 残差最大在最高成本角
    assert res["k_net"]["span_pct"] < 6.0                          # 换分母后跨度塌缩
    assert res["base"]["cost_bp"] == 3.0


@pytest.mark.skipif(not (ROOT / m.TOPN_PATH).exists(), reason="topn_cost_grid 落盘文件不存在")
def test_cross_check_topn_grid_is_linear_by_construction():
    cross = m.cross_check_topn(str(ROOT / m.TOPN_PATH))
    assert cross["n_cells"] == 30
    assert cross["span_pct"] == pytest.approx(0.0, abs=0.05)
    assert cross["max_abs_resid_pp"] == pytest.approx(0.0, abs=0.01)


# ---------- rc ----------

def test_main_rc0_when_expectations_match(capsys):
    rc = m.main(["prog", "--expect-span", "34.75", "--expect-resid", "0.11"])
    out = capsys.readouterr().out
    assert rc == 0 and "FLAGS 0" in out


def test_main_rc1_when_expectation_mismatch(capsys):
    rc = m.main(["prog", "--expect-span", "10.0"])
    assert rc == 1 and "SPAN_MISMATCH" in capsys.readouterr().out


def test_main_rc2_on_missing_file(tmp_path, capsys):
    rc = m.main(["prog", "--grid", str(tmp_path / "nope.json"), "--topn", ""])
    assert rc == 2 and "ERROR" in capsys.readouterr().out
