"""tests/test_sizing_exposure_cap.py — q-729 逐日敞口上限探针的口径钉子

钉住六件事（任何一条松了，「65.13% 上限」就会变成一句没验过的口号）：
1. **上限算术**：1 - 0.9^10 = 65.1322%，且与逐仓 10%×0.9^(k-1) 求和一致；
2. **敞口公式**：exposure=(nav-cash)/nav；nav≤0、cash>nav 直接报错，不夹逼掩盖坏数据；
3. **分位数**：线性插值，与 numpy linear 同口径；摘要的 max/p99/均/min 可复算；
4. **越界归因**：现金没动 + 净值涨 → mtm_only；现金减少 → 给成本口径上界并判是否 ≤ 上限；
5. **真 dump 只读**：跑完 dump 的 sha256/size/mtime_ns 一个都不变，且进程里没 import
   `backtest.engine`（不重跑引擎），读数与 q-387 报告的均值 48.67/80.13 对得上；
6. **坏输入**：dump 缺失 / 结构不对 → rc=2，不静默当「敞口 0 正常」。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "sizing_exposure_cap_probe.py"
DUMP = ROOT / "data" / "logs" / "q387_b020_engine.json"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load(SCRIPT, "sizing_exposure_cap_probe_under_test")


def _bars(rows: list[tuple[float, float]]) -> list[dict]:
    """按 (cash, nav) 造连续日 bar，日期从 2026-01-01 起递增 7 天。"""
    out = []
    for i, (cash, nav) in enumerate(rows):
        out.append({
            "date": f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}",
            "nav": float(nav),
            "cash": float(cash),
            "exposure": mod.exposure_pct(nav, cash),
        })
    return out


def _write_dump(path: Path, cash: list[tuple[float, float]], nav: list[tuple[float, float]],
                rows: list[dict] | None = None) -> Path:
    dates = [f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(len(cash))]
    dump = {
        "at": "2026-12-08T02:00:00",
        "meta": {"start": dates[0], "end": dates[-1], "days": len(dates)},
        "navs": {
            "cash": [{"date": f"{d} 00:00:00", "nav": n, "cash": c} for d, (c, n) in zip(dates, cash)],
            "nav": [{"date": f"{d} 00:00:00", "nav": n, "cash": c} for d, (c, n) in zip(dates, nav)],
        },
        "rows": rows or [],
    }
    path.write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------- 1. 上限算术
def test_single_day_cap_equals_geometric_sum():
    cap = mod.single_day_build_cap(10, 0.10)
    assert abs(cap - 65.132156) < 1e-6, cap
    # 逐仓求和与闭式解一致：Σ 0.1×0.9^(k-1)，k=1..10
    total = sum(0.10 * (0.9 ** (k - 1)) for k in range(1, 11))
    assert abs(total * 100 - cap) < 1e-9


def test_cap_param_guards():
    for bad in [(0, 0.1), (10, 0.0), (10, 1.0), (10, 1.2)]:
        try:
            mod.single_day_build_cap(*bad)
        except ValueError:
            continue
        raise AssertionError(f"非法参数没报错：{bad}")


# ---------------------------------------------------------------- 2. 敞口公式
def test_exposure_formula_and_guards():
    assert abs(mod.exposure_pct(1_000_000, 500_000) - 50.0) < 1e-12
    assert abs(mod.exposure_pct(1_000_000, 0) - 100.0) < 1e-12
    assert abs(mod.exposure_pct(1_000_000, 1_000_000)) < 1e-12
    for args in [(-1, 0), (0, 0), (1_000_000, 1_000_001)]:
        try:
            mod.exposure_pct(*args)
        except ValueError:
            continue
        raise AssertionError(f"坏数据没报错：{args}")


# ---------------------------------------------------------------- 3. 分位数
def test_quantile_linear_interpolation():
    vals = [0, 10, 20, 30]
    assert abs(mod.quantile(vals, 0.5) - 15.0) < 1e-12
    assert abs(mod.quantile(vals, 0.0) - 0.0) < 1e-12
    assert abs(mod.quantile(vals, 1.0) - 30.0) < 1e-12
    assert abs(mod.quantile(vals, 0.99) - 29.7) < 1e-9
    assert abs(mod.quantile([5], 0.99) - 5.0) < 1e-12


def test_summarize_counts_and_bounds():
    vals = [0.0] * 5 + [50.0] * 90 + [66.0] * 4 + [100.0]
    s = mod.summarize(vals)
    assert s["days"] == 100
    assert s["max_pct"] == 100.0
    assert s["min_pct"] == 0.0
    assert s["days_ge_cap"] == 5          # 66×4 + 100×1
    assert s["days_ge_99"] == 1
    assert s["days_ge_60"] == 5
    assert abs(s["mean_pct"] - sum(vals) / len(vals)) < 1e-6


# ---------------------------------------------------------------- 4. 越界归因
def test_mtm_only_when_cash_unchanged():
    bars = _bars([(1_000_000, 1_000_000), (100_000, 250_000), (100_000, 300_000)])
    # 第二根：现金 1e6→1e5（建仓 90%），不算 mtm；第三根：现金没动、nav 涨 → mtm_only
    rows = mod.attribute_exceedances([bars[1], bars[2]], cap_pct=65.1322)
    assert len(rows) == 1
    assert rows[0]["kind"] == "mtm_only"
    assert rows[0]["cash_delta"] == 0.0
    assert rows[0]["excess_pp"] > 0


def test_deploy_bound_classification():
    # 建仓日：前一日 nav=1e6、现金 6.5e5；买入后现金 3e5、收盘 nav=1.1e6
    # 成本上界 = (1e6-3e5)/1e6 = 70% > 65.13 → bound_under_cap=False（真越界）
    bars = _bars([(650_000, 1_000_000), (300_000, 1_100_000)])
    row = mod.attribute_exceedances(bars, cap_pct=65.1322)[0]
    assert row["kind"] == "deploy"
    assert abs(row["cost_basis_bound_pct"] - 70.0) < 0.01
    assert row["bound_under_cap"] is False
    # 同一买法但只买到成本 64%：现金 3.6e5、收盘 nav 1.05e6 → 收盘敞口 65.7%（越界），成本上界 64% ≤ 上限
    bars2 = _bars([(650_000, 1_000_000), (360_000, 1_050_000)])
    row2 = mod.attribute_exceedances(bars2, cap_pct=65.1322)[0]
    assert abs(row2["cost_basis_bound_pct"] - 64.0) < 0.01
    assert row2["bound_under_cap"] is True


def test_build_payload_flags_unattributed_exceedance(tmp_path):
    # 1000 天：现金臂前 999 天敞口 50%，最后一天现金骤降到 10% → 敞口 90% 且成本上界 90%
    flat = [(500_000, 1_000_000)] * 999
    cash = flat + [(100_000, 1_000_000)]
    nav = [(500_000, 1_000_000)] * 1000
    p = _write_dump(tmp_path / "bad.json", cash, nav)
    payload, checks = mod.build_payload(p)
    assert payload["ok"] is False
    assert payload["cap_exceedances"]["all_attributed"] is False
    failed = {c["name"] for c in checks if not c["ok"]}
    assert "cash_exceedances_attributed" in failed
    assert "nav_touches_100" in failed


# ---------------------------------------------------------------- 5. 真 dump 只读
def _digest(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def test_real_dump_read_only_and_numbers(capsys):
    if not DUMP.exists():
        import pytest
        pytest.skip(f"五年 dump 不在：{DUMP}")
    before = (DUMP.stat().st_size, DUMP.stat().st_mtime_ns, _digest(DUMP))
    rc = mod.main(["--dump", str(DUMP)])
    payload = json.loads(capsys.readouterr().out)
    after = (DUMP.stat().st_size, DUMP.stat().st_mtime_ns, _digest(DUMP))

    assert rc == 0, payload["checks"]
    assert before == after, "探针动了 dump"
    assert payload["arms"]["cash"]["days"] == 1213
    assert payload["arms"]["cash"]["days"] == payload["arms"]["nav"]["days"]
    assert abs(payload["arms"]["cash"]["max_pct"] - 65.8126) < 1e-4
    assert payload["arms"]["cash"]["p99_pct"] <= 65.1322
    assert payload["arms"]["cash"]["days_ge_cap"] == 6
    assert abs(payload["arms"]["nav"]["max_pct"] - 99.998061) < 1e-5
    assert payload["arms"]["nav"]["days_ge_99"] == 177
    assert payload["cap_exceedances"]["count"] == 6
    assert payload["cap_exceedances"]["all_attributed"] is True
    assert abs(payload["arms"]["cash"]["mean_pct"] - 48.67) <= 0.01
    assert abs(payload["arms"]["nav"]["mean_pct"] - 80.13) <= 0.01
    names = [c["name"] for c in payload["checks"]]
    assert names == ["aligned_days", "exposure_in_range", "cash_p99_under_cap",
                     "cash_exceedances_attributed", "nav_touches_100",
                     "mean_matches_q387_report", "dump_read_only"]
    assert all(c["ok"] for c in payload["checks"])


def test_probe_does_not_import_engine():
    if not DUMP.exists():
        import pytest
        pytest.skip(f"五年 dump 不在：{DUMP}")
    code = (
        "import runpy, sys\n"
        f"sys.argv = ['probe', '--dump', r'{DUMP}']\n"
        "rc = 0\n"
        "try:\n"
        f"    runpy.run_path(r'{SCRIPT}', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    rc = exc.code\n"
        "print('ENGINE' if 'backtest.engine' in sys.modules else 'CLEAN', rc)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("CLEAN 0"), proc.stdout[-200:]


# ---------------------------------------------------------------- 6. 坏输入
def test_missing_dump_rc2(tmp_path):
    assert mod.main(["--dump", str(tmp_path / "nope.json")]) == 2


def test_bad_structure_rc2(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"navs": {"cash": [{"date": "2026-01-01", "nav": 1.0}]}}', encoding="utf-8")
    assert mod.main(["--dump", str(p)]) == 2
