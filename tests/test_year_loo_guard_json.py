"""tests/test_year_loo_guard_json.py — q-741 逐年护栏 --json-out 机器可读输出。

验收口径：
1. ``--json-out``（默认 ``reports/year_loo_guard_2026.json``）落 ok/rc/检查计数/失败明细/max_pp_drift；
2. 与 md **由同一次 audit 生成**（同一次 ``main()`` 里 json 的检查数 == md 印的检查数，md 指回 json 文件名）；
3. 覆盖 PASS / FAIL / 结构问题 / 输入错误不落盘 / 干跑不落盘 / 可重复（除时间戳外逐字节同）。

只用 ``audit()`` + ``Audit.chk`` 构造假结果，不依赖真实回测数字；真实对账只做「json 与 md 同源」一条。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import year_loo_guard as g  # noqa: E402


INPUTS = {"yearly_json": "a.json", "loo_json": "b.json",
          "yearly_md": "a.md", "loo_md": "b.md"}


def _result(checks, issues=(), ok=None):
    """按 audit() 的返回形状造一个结果；checks = [(label, expected, got, tol, unit)]。"""
    a = g.Audit()
    for label, expected, got, tol, unit in checks:
        a.chk("year", label, expected, got, tol, unit)
    for it in issues:
        a.issue(it)
    return {"ok": a.ok() if ok is None else ok, "audit": a, "year_rows": [],
            "months_by_year": {}, "total_months": 0,
            "primary_years": (), "appendix_years": ()}


# ---------------------------------------------------------------- PASS 形状
def test_json_pass_shape_has_counts_and_rc0():
    r = _result([("A 算术差", 11.0, 11.0, 0.01, "pp"),
                 ("B 成本拖累", 1.6, 1.6, 0.001, "pp"),
                 ("C 滚动窗符号", 1, 1, None, "sign")])
    rep = g.build_json_report(r, INPUTS)
    assert rep["ok"] is True and rep["rc"] == 0
    assert rep["schema"] == g.JSON_SCHEMA
    assert rep["checks"] == {"total": 3, "pass": 3, "fail": 0,
                             "by_group": {"year": {"total": 3, "pass": 3, "fail": 0}}}
    assert rep["failures"] == [] and rep["issues"] == []
    assert rep["max_pp_drift"] == pytest.approx(0.0)
    assert rep["drift_line_pp"] == pytest.approx(g.DRIFT_PP)
    assert rep["inputs"] == INPUTS
    # 机器可读字段必须能直接 json.dumps（无自定义对象漏进去）
    assert json.loads(json.dumps(rep, ensure_ascii=False))["rc"] == 0


# ---------------------------------------------------------------- FAIL 明细
def test_json_fail_carries_detail_and_max_drift():
    r = _result([("A md 漂移", 12.34, 12.37, 0.01, "pp"),
                 ("B t 值", 2.5, 2.501, 0.005, "t"),
                 ("C 月数", 59, 59, None, "count")])
    rep = g.build_json_report(r, INPUTS)
    assert rep["ok"] is False and rep["rc"] == 1
    assert rep["checks"]["fail"] == 1 and rep["checks"]["pass"] == 2
    f = rep["failures"][0]
    assert f["label"] == "A md 漂移"
    assert f["expected"] == pytest.approx(12.34) and f["got"] == pytest.approx(12.37)
    assert f["diff"] == pytest.approx(0.03, abs=1e-9) and f["unit"] == "pp"
    assert f["tol"] == pytest.approx(0.01)
    # max_pp_drift 只统计 pp/% 类，t 的 0.02 不算；失败项最大偏差单独给
    assert rep["max_pp_drift"] == pytest.approx(0.03, abs=1e-9)
    assert rep["max_fail_drift"] == pytest.approx(0.03, abs=1e-9)


def test_json_ignores_non_pp_units_in_max_drift():
    r = _result([("A t", 2.5, 2.9, 0.005, "t"),
                 ("B 日数", 243, 250, None, "days"),
                 ("C 比值", 0.0769, 0.0700, 1e-4, "ratio")])
    rep = g.build_json_report(r, INPUTS)
    assert rep["failures"] and rep["max_pp_drift"] == pytest.approx(0.0)
    assert rep["max_fail_drift"] > 0        # 失败项最大偏差照实报（不分单位）


# ---------------------------------------------------------------- 结构问题
def test_json_structure_issue_fails_even_with_all_checks_pass():
    r = _result([("A", 1.0, 1.0, 0.01, "pp")], issues=["MISSING_YEAR:2024:loo.md"])
    rep = g.build_json_report(r, INPUTS)
    assert rep["ok"] is False and rep["rc"] == 1
    assert rep["checks"]["fail"] == 0
    assert rep["issues"] == ["MISSING_YEAR:2024:loo.md"]


# ---------------------------------------------------------------- 与 md 同源
def test_json_and_md_come_from_same_run(tmp_path):
    md_out = tmp_path / "guard.md"
    js_out = tmp_path / "guard.json"
    rc = g.main(["--out", str(md_out), "--json-out", str(js_out)])
    assert rc in (0, 1)
    md = md_out.read_text(encoding="utf-8")
    rep = json.loads(js_out.read_text(encoding="utf-8"))

    n_md = int(re.search(r"检查 \*\*(\d+)\*\* 项", md).group(1))
    assert rep["checks"]["total"] == n_md                 # 同一次 audit：条数一致
    assert rep["ok"] == (rc == 0) and rep["rc"] == rc
    assert f"PASS **{rep['checks']['pass']}**" in md or "PASS **0**" in md
    assert js_out.name in md                              # md 指回机器可读文件
    assert set(rep["checks"]["by_group"])                 # 分组计数非空
    assert sum(v["total"] for v in rep["checks"]["by_group"].values()) == n_md


# ---------------------------------------------------------------- 干跑 / 输入错误
def test_dry_run_writes_neither_md_nor_json(tmp_path):
    md_out, js_out = tmp_path / "d.md", tmp_path / "d.json"
    rc = g.main(["--dry-run", "--out", str(md_out), "--json-out", str(js_out)])
    assert rc in (0, 1)
    assert not md_out.exists() and not js_out.exists()


def test_input_error_rc2_and_no_json_written(tmp_path):
    js_out, md_out = tmp_path / "e.json", tmp_path / "e.md"
    rc = g.main(["--yearly-json", str(tmp_path / "nope.json"),
                 "--json-out", str(js_out), "--out", str(md_out)])
    assert rc == 2
    assert not js_out.exists() and not md_out.exists()   # 读不到输入不留半截 json


# ---------------------------------------------------------------- 默认路径 / 可重复
def test_default_json_out_is_reports_year_loo_guard_2026():
    assert g.DEFAULT_JSON_OUT.parent.name == "reports"
    assert g.DEFAULT_JSON_OUT.name == "year_loo_guard_2026.json"
    # 默认 md 与默认 json 同一目录、同一前缀，便于按 run 对读
    assert g.DEFAULT_OUT.parent == g.DEFAULT_JSON_OUT.parent
    assert g.DEFAULT_OUT.stem == "year_loo_guard_2026"


def test_json_build_is_deterministic_except_timestamp():
    r = _result([("A", 1.0, 1.005, 0.01, "pp")])
    a = g.build_json_report(r, INPUTS, generated_at="2026-12-08T00:00:00+08:00")
    b = g.build_json_report(r, INPUTS, generated_at="2026-12-08T00:00:00+08:00")
    assert a == b
    c = g.build_json_report(r, INPUTS)
    c.pop("generated_at")
    a.pop("generated_at")
    assert a == c


def test_write_json_report_is_utf8_and_stable(tmp_path):
    p = tmp_path / "x.json"
    g.write_json_report(p, {"ok": True, "检查": "通过", "rc": 0})
    raw = p.read_text(encoding="utf-8")
    assert "检查" in raw and "\\u" not in raw             # 中文不转义
    assert json.loads(raw)["rc"] == 0
