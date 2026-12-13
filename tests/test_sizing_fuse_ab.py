"""research/sizing_fuse_ab.py 的采样、指标与归因计算（q-387）。

只测纯计算与采样，不跑真实回测——真实回测的证据在
`reports/sizing_full_ab_2026.md`（脚本头写了重跑命令）。
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "research_sizing_fuse_ab", ROOT / "research" / "sizing_fuse_ab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SA = _load()


# ── 采样 ───────────────────────────────────────────────────────────────────
def test_sample_codes_is_deterministic_and_covers_four_boards():
    a = SA.sample_codes(40, seed=42)
    b = SA.sample_codes(40, seed=42)
    assert a == b and len(a) == 40 and len(set(a)) == 40
    prefixes = {c[:2] for c in a}
    assert prefixes == {"00", "30", "60", "68"}
    for p in prefixes:
        assert sum(1 for c in a if c[:2] == p) == 10


def test_sample_codes_other_seed_differs():
    assert SA.sample_codes(40, seed=42) != SA.sample_codes(40, seed=7)


def test_production_codes_is_full_board_universe():
    codes = SA.production_codes(300)
    assert len(codes) == 300 and len(set(codes)) == 300
    assert all(len(c) == 6 and c.isdigit() for c in codes)
    assert len({c[:2] for c in codes}) >= 4  # 00/30/60/68 四板都在


# ── 指标 ───────────────────────────────────────────────────────────────────
def _fake_engine(navs, trades):
    return SimpleNamespace(
        daily_nav=navs,
        initial_cash=navs[0]["nav"] if navs else 1_000_000,
        closed_trades=trades,
        frozen_days=0,
        cooldown_count=0,
        risk_frozen=False,
        frozen_at=None,
    )


def test_metrics_turnover_and_weight_distribution():
    navs = [
        {"date": "2024-01-02", "nav": 1_000_000, "cash": 500_000},
        {"date": "2024-01-03", "nav": 1_010_000, "cash": 505_000},
        {"date": "2024-01-04", "nav": 1_020_000, "cash": 510_000},
    ]
    trades = [SimpleNamespace(entry_date="2024-01-03", entry_cost=100_000.0,
                              pnl_amount=5_000.0)]
    got = SA.metrics(_fake_engine(navs, trades))

    assert got["total_return_pct"] == pytest.approx(2.0)
    # 双边换手 = (买入 100000 + 卖出 105000) / 日均净值 1010000
    assert got["turnover_sum"] == pytest.approx(205_000 / 1_010_000, abs=5e-5)
    # 单票权重 = 建仓成本 / 建仓当日净值
    assert got["avg_weight_pct"] == pytest.approx(100_000 / 1_010_000 * 100, abs=0.01)
    assert got["weight_p50_pct"] == got["avg_weight_pct"]
    assert got["trades"] == 1 and got["days"] == 3


def test_metrics_empty_nav_returns_error():
    assert SA.metrics(_fake_engine([], [])) == {"error": "no nav"}


# ── 归因 ───────────────────────────────────────────────────────────────────
def _series(exposure: float, unit_ret: float, days: int):
    navs = []
    nav = 1_000_000.0
    for i in range(days):
        nav *= 1 + exposure * unit_ret
        navs.append({"date": f"2024-01-{(i + 1):02d}", "nav": nav,
                     "cash": nav * (1 - exposure)})
    return navs


def test_attribution_pure_exposure_gap():
    """同一单位敞口收益、只有敞口不同 → 全部记在敞口贡献，选股贡献≈0。"""
    cash = _series(0.6, 0.001, 10)
    nav = _series(1.0, 0.001, 10)
    got = SA.attribution(cash, nav)

    assert got["days"] == 10
    assert got["identity_gap"] == pytest.approx(0.0, abs=1e-12)
    assert got["exposure_pct"] > 0.3
    assert abs(got["selection_pct"]) < 1e-6
    assert got["diff_cum_pct"] == pytest.approx(got["nav_cum_pct"] - got["cash_cum_pct"], abs=0.02)


def test_attribution_pure_selection_gap():
    """敞口相同、单位敞口收益不同 → 全部记在选股贡献。"""
    cash = _series(0.8, 0.0010, 8)
    nav = _series(0.8, 0.0020, 8)
    got = SA.attribution(cash, nav)

    assert got["identity_gap"] == pytest.approx(0.0, abs=1e-12)
    assert got["selection_pct"] > 0.2
    assert abs(got["exposure_pct"]) < 1e-6


def test_attribution_identity_holds_on_mixed_series():
    """敞口与单位收益都变时，两项相加仍等于两口径累计日收益差（严格恒等）。"""
    cash = _series(0.65, 0.0021, 12)
    nav = _series(0.99, 0.0013, 12)
    got = SA.attribution(cash, nav)

    assert got["identity_gap"] == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(got["exposure_pct"]) and math.isfinite(got["selection_pct"])


def test_attribution_zero_exposure_day_is_ignored_in_unit_return():
    """空仓日（敞口 <2%）不拿 r/e 放大噪声：净值不动时两项都必须是 0。"""
    cash = [{"date": "2024-01-02", "nav": 1_000_000, "cash": 1_000_000},
            {"date": "2024-01-03", "nav": 1_000_000, "cash": 1_000_000}]
    nav = [{"date": "2024-01-02", "nav": 1_000_000, "cash": 1_000_000},
           {"date": "2024-01-03", "nav": 1_000_000, "cash": 1_000_000}]
    got = SA.attribution(cash, nav)
    assert got["exposure_pct"] == 0 and got["selection_pct"] == 0
    assert got["identity_gap"] == pytest.approx(0.0, abs=1e-12)


def test_attribution_multiplicative_terms_reconcile():
    """三项倍数必须望远镜相消：m_expo·m_sele == 净值倍数；敞口+选股+交互 == 相对差，残差 0。

    这是 2026-12-08 单年预演暴露的问题：线性两项在累计口径下不可加（残差 6.53/14.3pp），
    改成倍数顺序分解后残差必须恒为 0，否则报告就是「说不清的账」。
    """
    cash = _series(0.62, 0.0015, 15)
    nav = _series(1.0, 0.0009, 15)
    got = SA.attribution(cash, nav)

    assert got["exposure_mult"] * got["selection_mult"] == pytest.approx(got["wealth_ratio"], rel=1e-5)
    assert got["exposure_pct"] + got["selection_pct"] + got["interaction_pct"] \
        == pytest.approx(got["rel_diff_pct"], abs=0.05)
    assert got["residual_pct"] == pytest.approx(0.0, abs=1e-6)
    # 相对差换算回绝对差：R_n − R_c = 相对差 × (1 + R_c)，两个口径的数字必须对得上
    assert got["diff_cum_pct"] == pytest.approx(
        got["rel_diff_pct"] * (1 + got["cash_cum_pct"] / 100), abs=0.05)


def test_attribution_identical_arms_are_zero():
    """两臂逐日净值完全一致时，敞口/选股/交互/相对差全是 0，净值倍数 1。"""
    same = _series(0.8, 0.002, 6)
    got = SA.attribution(same, same)

    assert got["wealth_ratio"] == 1.0
    for key in ("exposure_pct", "selection_pct", "interaction_pct", "rel_diff_pct", "residual_pct"):
        assert got[key] == pytest.approx(0.0, abs=1e-9)


# ── 单口径 dump 合并 ─────────────────────────────────────────────────────────
def _dump(navs, rows, meta):
    return {"meta": meta, "rows": rows, "navs": navs}


def _row(sizing):
    return {"sizing": sizing, "fuse": "permanent", "cooldown_days": 0,
            "final_nav": 1_000_000, "total_return_pct": 0.0, "annual_pct": 0.0,
            "max_dd_pct": 0.0, "avg_exposure_pct": 0.0, "end_exposure_pct": 0.0,
            "avg_weight_pct": 0.0, "weight_p10_pct": 0.0, "weight_p50_pct": 0.0,
            "weight_p90_pct": 0.0, "max_weight_pct": 0.0, "turnover_sum": 0.0,
            "turnover_annual": 0.0, "trades": 0, "frozen_days": 0, "cooldown_count": 0}


def test_merge_dumps_rejects_mismatched_window(tmp_path):
    meta_c = {"start": "2021-12-06", "end": "2026-12-04", "codes": 300, "universe": "production",
              "strategies": 8}
    meta_n = dict(meta_c, start="2022-01-04")
    (tmp_path / "c.json").write_text(__import__("json").dumps(
        _dump({"cash": _series(0.6, 0.001, 3)}, [_row("cash")], meta_c)), encoding="utf-8")
    (tmp_path / "n.json").write_text(__import__("json").dumps(
        _dump({"nav": _series(1.0, 0.001, 3)}, [_row("nav")], meta_n)), encoding="utf-8")
    rc = SA.merge_dumps(str(tmp_path / "c.json"), str(tmp_path / "n.json"))
    assert rc == 2  # 窗口不同就不许合并，哪怕数值能算


def test_merge_dumps_combines_rows_and_attribution(tmp_path):
    import json
    meta = {"start": "2021-12-06", "end": "2026-12-04", "codes": 300, "universe": "production",
            "strategies": 8}
    (tmp_path / "c.json").write_text(json.dumps(
        _dump({"cash": _series(0.6, 0.001, 8)}, [_row("cash")], meta)), encoding="utf-8")
    (tmp_path / "n.json").write_text(json.dumps(
        _dump({"nav": _series(1.0, 0.001, 8)}, [_row("nav")], meta)), encoding="utf-8")
    out = tmp_path / "merged.md"
    rc = SA.merge_dumps(str(tmp_path / "c.json"), str(tmp_path / "n.json"), out=str(out))
    assert rc == 0
    raw = out.read_text(encoding="utf-8")
    payload = json.loads('{\n "at"' + raw.split('{\n "at"', 1)[1])
    assert [r["sizing"] for r in payload["rows"]] == ["cash", "nav"]
    assert payload["meta"]["attribution"]["identity_gap"] == pytest.approx(0.0, abs=1e-12)
    assert payload["meta"]["attribution"]["exposure_pct"] > 0.2


def test_merge_same_both_arms_dump_twice_dedupes_rows(tmp_path):
    """五年双臂单进程只写一个 dump（cash/nav 都在里面），`--merge X X` 是正式口径那条路：
    表格必须只有两行而不是四行，归因照算、残差 0。"""
    import json
    meta = {"start": "2021-12-06", "end": "2026-12-04", "codes": 300, "universe": "production",
            "strategies": 2}
    both = {"meta": meta, "rows": [_row("cash"), _row("nav")],
            "navs": {"cash": _series(0.6, 0.001, 6), "nav": _series(1.0, 0.001, 6)}}
    p = tmp_path / "b020.json"
    p.write_text(json.dumps(both), encoding="utf-8")
    out = tmp_path / "m.md"

    rc = SA.merge_dumps(str(p), str(p), out=str(out))

    assert rc == 0
    raw = out.read_text(encoding="utf-8")
    payload = json.loads('{\n "at"' + raw.split('{\n "at"', 1)[1])
    assert [r["sizing"] for r in payload["rows"]] == ["cash", "nav"]
    assert payload["meta"]["attribution"]["residual_pct"] == pytest.approx(0.0, abs=1e-6)


def test_merge_rejects_inconsistent_duplicate_rows(tmp_path):
    """同一配置在两次 dump 里读数不同 → 不是同一跑，拒绝合并（不许悄悄取其一）。"""
    import json
    meta = {"start": "2021-12-06", "end": "2026-12-04", "codes": 300, "universe": "production",
            "strategies": 2}
    row_a = dict(_row("cash"), final_nav=1_000_000.0)
    row_b = dict(_row("cash"), final_nav=900_000.0)
    (tmp_path / "c.json").write_text(json.dumps(
        {"meta": meta, "rows": [row_a], "navs": {"cash": _series(0.6, 0.001, 4)}}), encoding="utf-8")
    (tmp_path / "n.json").write_text(json.dumps(
        {"meta": meta, "rows": [row_b], "navs": {"nav": _series(1.0, 0.001, 4)}}), encoding="utf-8")

    assert SA.merge_dumps(str(tmp_path / "c.json"), str(tmp_path / "n.json")) == 2


# ── 渲染 ───────────────────────────────────────────────────────────────────
def test_render_prints_turnover_and_attribution():
    rows = [{
        "sizing": "cash", "fuse": "permanent", "cooldown_days": 0,
        "final_nav": 1_000_000, "total_return_pct": 2.0, "annual_pct": 1.0,
        "max_dd_pct": -3.0, "avg_exposure_pct": 65.0, "end_exposure_pct": 60.0,
        "avg_weight_pct": 9.9, "weight_p10_pct": 8.1, "weight_p50_pct": 9.8,
        "weight_p90_pct": 10.0, "max_weight_pct": 10.0, "turnover_sum": 12.5,
        "turnover_annual": 2.5, "trades": 10, "frozen_days": 0, "cooldown_count": 0,
    }]
    meta = {"start": "2021-12-01", "end": "2026-12-04", "codes": 300,
            "universe": "production", "days": 1200, "strategies": 1,
            "attribution": {"days": 1200, "cash_cum_pct": 10.0, "nav_cum_pct": 15.0,
                            "diff_cum_pct": 5.0, "exposure_pct": 3.0,
                            "selection_pct": 2.0, "residual_pct": 0.0,
                            "identity_gap": 0.0}}
    text = SA.render(rows, meta)
    assert "双边换手" in text and "12.5" in text
    assert "差异归因" in text and "敞口贡献 3.0pp" in text and "选股/权重贡献 2.0pp" in text

# ── 切片化信号通路（b-554 准备件）────────────────────────────────────────────
def _synth_indicators(n_rows=80, n_codes=3, start="2020-01-01"):
    import numpy as np
    import pandas as pd
    frames = {}
    for i in range(n_codes):
        code = str(600000 + i)
        dates = pd.bdate_range(start, periods=n_rows)
        frames[code] = pd.DataFrame({
            "date": dates,
            "open": np.arange(n_rows, dtype=float) + 100.0 + i,
            "close": np.arange(n_rows, dtype=float) + 100.5 + i,
            "volume": np.arange(n_rows, dtype=float) + 1000.0,
        })
    return frames


class _SpyStrategy:
    """返回 df.iloc[0] 与行数；可选破坏性改写，用来检验切片副本不会回写原表。"""

    def __init__(self, mutate=False):
        self.mutate = mutate
        self.seen = []

    def select_stocks(self, df, code):
        self.seen.append((code, len(df), str(df.index[0]), float(df["close"].iloc[0])))
        if self.mutate:
            df.loc[:, "close"] = -1.0
        if float(df["close"].iloc[0]) < 0:
            return []
        return [{"entry": float(df["open"].iloc[0]), "reasons": ["spy"]}]


def _ns(frames, dates_cache=None):
    """最小假引擎：绑上引擎真实的准备段方法（_indicator_dates/_signal_frame/_as_datetime64），
    这样「fast_get_signals 与引擎 _get_signals 逐条等价」比对的是现网实现，而不是旧快照。"""
    from types import MethodType, SimpleNamespace
    from backtest.engine import BacktestEngine
    ns = SimpleNamespace(indicators=frames, _ind_dates={})
    for name in ("_indicator_dates", "_signal_frame", "_as_datetime64"):
        raw = BacktestEngine.__dict__[name]
        if isinstance(raw, staticmethod):  # _as_datetime64 是静态方法，不能绑 self
            setattr(ns, name, raw.__func__)
        else:
            setattr(ns, name, MethodType(raw, ns))
    if dates_cache is not None:
        ns._ab_signal_dates = dates_cache
    return ns


def test_fast_signals_matches_engine_exactly():
    import pandas as pd
    from backtest.engine import BacktestEngine
    frames = _synth_indicators()
    ns = _ns(frames)
    strat = _SpyStrategy()
    bdays = pd.bdate_range("2020-01-01", periods=80)
    # 含「不足 60 根 / 恰好 60 根 / 末日 / 非交易日（周六）」四类边界
    for today in (bdays[0], bdays[59], bdays[60], bdays[-1], "2020-05-09"):
        slow = BacktestEngine._get_signals(ns, strat, today)
        fast = SA.fast_get_signals(ns, strat, today)
        assert slow == fast, f"today={today} 信号不一致"
    assert SA.fast_get_signals(ns, _SpyStrategy(), bdays[58]) == []


def test_fast_signals_does_not_leak_mutations_into_indicators():
    import pandas as pd
    frames = _synth_indicators(n_rows=70)
    ns = _ns(frames)
    strat = _SpyStrategy(mutate=True)
    today = pd.bdate_range("2020-01-01", periods=70)[-1]
    first = SA.fast_get_signals(ns, strat, today)
    second = SA.fast_get_signals(ns, strat, today)
    assert first == second == []
    assert float(frames["600000"]["close"].iloc[0]) > 0


def test_fast_signals_caches_date_arrays():
    import pandas as pd
    frames = _synth_indicators(n_rows=70)
    ns = _ns(frames, dates_cache=None)
    today = pd.bdate_range("2020-01-01", periods=70)[-1]
    SA.fast_get_signals(ns, _SpyStrategy(), today)
    cache = ns._ab_signal_dates
    assert set(cache) == set(frames)
    assert cache["600000"].dtype.name == "datetime64[ns]"
    SA.fast_get_signals(ns, _SpyStrategy(), today)
    assert ns._ab_signal_dates is cache


def test_install_fast_signals_only_binds_instance():
    import pandas as pd
    from backtest.engine import BacktestEngine
    frames = _synth_indicators(n_rows=70)
    ns = _ns(frames)
    SA.install_fast_signals(ns)
    today = pd.bdate_range("2020-01-01", periods=70)[-1]
    got = ns._get_signals(_SpyStrategy(), today)
    assert isinstance(got, list) and len(got) == len(frames)
    # 类上的原方法没被换掉：生产默认行为不受影响
    assert BacktestEngine._get_signals is not SA.fast_get_signals
    assert BacktestEngine._get_signals.__name__ == "_get_signals"


# ── 增量落盘（q-387：全池单臂 40 分钟以上，被 tick 杀掉不能白跑） ────────────────
def _meta_for_dump():
    return {"start": "2021-12-06", "end": "2026-12-04", "codes": 300,
            "universe": "production", "grid": "b020", "days": 0, "strategies": 2,
            "attribution": None, "strategy_names": ["BowlReboundStrategy", "BrickChartStrategy"],
            "fuse_override": "research"}


def test_dump_state_writes_partial_after_first_arm(tmp_path):
    """只跑完 cash 就落盘时：文件可读、只含 cash 臂、不硬算归因、不留 .tmp 残骸。"""
    import json
    path = tmp_path / "d.json"
    SA.dump_state(str(path), _meta_for_dump(), [_row("cash")],
                  {"cash": _series(0.6, 0.001, 8)})
    got = json.loads(path.read_text(encoding="utf-8"))
    assert list(got["navs"]) == ["cash"]
    assert len(got["navs"]["cash"]) == 8
    assert got["meta"]["attribution"] is None
    assert [r["sizing"] for r in got["rows"]] == ["cash"]
    assert not (tmp_path / "d.json.tmp").exists()


def test_dump_state_adds_attribution_when_both_arms_present(tmp_path):
    import json
    path = tmp_path / "d.json"
    SA.dump_state(str(path), _meta_for_dump(), [_row("cash")],
                  {"cash": _series(0.6, 0.001, 8)})
    SA.dump_state(str(path), _meta_for_dump(), [_row("cash"), _row("nav")],
                  {"cash": _series(0.6, 0.001, 8), "nav": _series(1.0, 0.001, 8)})
    got = json.loads(path.read_text(encoding="utf-8"))
    assert sorted(got["navs"]) == ["cash", "nav"]
    attr = got["meta"]["attribution"]
    assert attr["identity_gap"] == pytest.approx(0.0, abs=1e-12)
    assert attr["exposure_pct"] > 0.2


def test_merge_accepts_incremental_partial_dumps(tmp_path):
    """cash 臂的增量 dump 与另一进程的 nav 单口径 dump 能拼成完整对照。"""
    import json
    meta = _meta_for_dump()
    cash_path, nav_path = tmp_path / "cash.json", tmp_path / "nav.json"
    # 模拟：第一次跑只出 cash 就被杀；第二次跑 --grid nav 补 nav
    SA.dump_state(str(cash_path), meta, [_row("cash")], {"cash": _series(0.6, 0.001, 8)})
    SA.dump_state(str(nav_path), meta, [_row("nav")], {"nav": _series(1.0, 0.001, 8)})
    out = tmp_path / "merged.md"
    assert SA.merge_dumps(str(cash_path), str(nav_path), out=str(out)) == 0
    raw = out.read_text(encoding="utf-8")
    payload = json.loads('{\n "at"' + raw.split('{\n "at"', 1)[1])
    assert [r["sizing"] for r in payload["rows"]] == ["cash", "nav"]
    assert payload["meta"]["attribution"]["identity_gap"] == pytest.approx(0.0, abs=1e-12)


# ── 分年切片归因（q-728）──────────────────────────────────────────────────────
def _navs_from_points(points):
    """[(日期, 当日收益, 当日敞口)] → daily_nav；首日收益被 _daily_series 当 0（无前值）。"""
    nav = 1_000_000.0
    out = []
    for date, ret, expo in points:
        nav *= 1 + ret
        out.append({"date": date, "nav": nav, "cash": nav * (1 - expo)})
    return out


def test_year_attr_counts_cross_year_boundary_day_once():
    """12-29 属 2023、01-02 属 2024：跨年那一天的收益必须落在后一年，
    且年段首日收益不能被 `prev_nav=None` 吃掉（这正是先切原始行会犯的错）。"""
    pts = [("2023-12-28", 0.0, 0.5), ("2023-12-29", 0.01, 0.5),
           ("2024-01-02", 0.05, 0.5), ("2024-01-03", -0.02, 0.5)]
    cash = _navs_from_points(pts)
    nav = _navs_from_points([(d, r, 0.9) for d, r, _e in pts])
    ya = SA.year_attribution(cash, nav)

    by_year = {r["year"]: r for r in ya["years"]}
    assert sorted(by_year) == ["2023", "2024"]
    assert by_year["2023"]["days"] == 2          # 首日收益记 0（无前值）但仍算 1 天
    assert by_year["2024"]["days"] == 2
    assert by_year["2024"]["cash_cum_pct"] == pytest.approx(
        (1.05 * 0.98 - 1) * 100, abs=0.01)       # 01-02 的 +5% 必须在 2024 里
    # 逐年连乘回全窗口：切片不能漏掉跨年那天
    assert ya["chain_gap_pct"] == pytest.approx(0.0, abs=1e-6)


def test_year_attr_identity_residual_zero_every_year():
    """每年三项相加严格等于该年相对差，残差 0；单年相对差与两臂年收益对得上。"""
    cash_pts, nav_pts = [], []
    for y, rets in (("2022", (0.004, -0.006, 0.002)), ("2023", (-0.005, 0.003, -0.004))):
        for i, r in enumerate(rets):
            d = f"{y}-02-{i + 1:02d}"
            cash_pts.append((d, r, 0.45))
            nav_pts.append((d, r * 1.1, 0.85))
    ya = SA.year_attribution(_navs_from_points(cash_pts), _navs_from_points(nav_pts))

    assert [r["year"] for r in ya["years"]] == ["2022", "2023"]
    for r in ya["years"]:
        assert r["residual_pct"] == pytest.approx(0.0, abs=1e-6)
        assert r["exposure_pct"] + r["selection_pct"] + r["interaction_pct"] \
            == pytest.approx(r["rel_diff_pct"], abs=0.02)
        assert r["rel_diff_pct"] == pytest.approx(
            (1 + r["nav_cum_pct"] / 100) / (1 + r["cash_cum_pct"] / 100) * 100 - 100, abs=0.05)


def test_year_attr_missing_year_is_flagged_not_filled():
    """只有一臂有某年数据时，不硬凑一行：单列到 missing_years，该年不进归因表。"""
    cash = _navs_from_points([("2024-01-02", 0.0, 0.5), ("2024-01-03", 0.02, 0.5)])
    nav = _navs_from_points([("2023-12-28", 0.0, 0.9), ("2023-12-29", 0.01, 0.9),
                             ("2024-01-02", 0.0, 0.9), ("2024-01-03", 0.03, 0.9)])
    ya = SA.year_attribution(cash, nav)

    assert [r["year"] for r in ya["years"]] == ["2024"]
    assert ya["missing_years"] == [{"year": "2023", "only": "nav"}]
    assert ya["years"][0]["days"] == 2


def test_year_attr_flags_partial_first_and_last_year():
    """窗口从 2021-12 起、到 2026-12 止：首末两年不是完整自然年，必须标出来，
    免得把 21 个交易日的 2021 当成「全年」。"""
    cash = _navs_from_points([("2021-12-06", 0.0, 0.5), ("2021-12-07", 0.01, 0.5),
                              ("2026-12-03", 0.0, 0.5), ("2026-12-04", -0.01, 0.5)])
    nav = _navs_from_points([("2021-12-06", 0.0, 0.8), ("2021-12-07", 0.02, 0.8),
                             ("2026-12-03", 0.0, 0.8), ("2026-12-04", -0.02, 0.8)])
    ya = SA.year_attribution(cash, nav)

    flagged = {p["year"]: p for p in ya["partial_years"]}
    assert set(flagged) == {"2021", "2026"}
    assert flagged["2021"]["note"].startswith("窗口首年")
    assert flagged["2026"]["note"].startswith("窗口末年")


def test_year_attr_identical_arms_all_zero():
    same = _navs_from_points([("2022-02-01", 0.0, 0.6), ("2022-02-02", 0.01, 0.6),
                              ("2023-02-01", 0.0, 0.6), ("2023-02-02", -0.01, 0.6)])
    ya = SA.year_attribution(same, same)
    for r in ya["years"]:
        for key in ("exposure_pct", "selection_pct", "interaction_pct", "rel_diff_pct"):
            assert r[key] == pytest.approx(0.0, abs=1e-9)
    assert ya["chain_gap_pct"] == pytest.approx(0.0, abs=1e-9)


def test_render_years_prints_residual_and_flags_missing():
    ya = SA.year_attribution(
        _navs_from_points([("2024-01-02", 0.0, 0.5), ("2024-01-03", 0.02, 0.5)]),
        _navs_from_points([("2023-12-28", 0.0, 0.9), ("2023-12-29", 0.01, 0.9),
                           ("2024-01-02", 0.0, 0.9), ("2024-01-03", 0.03, 0.9)]))
    text = SA.render_years(ya)
    assert "| 年 | 交易日 |" in text and "2024" in text
    assert "缺年" in text and "2023" in text
    assert "逐年净值倍数连乘" in text


def test_year_attr_dump_reads_combined_dump(tmp_path):
    """`--year-attr` 这条路：只读 dump，不实例化引擎、不加载行情。"""
    import json
    both = {"meta": {"start": "2021-12-06", "end": "2026-12-04"},
            "rows": [_row("cash"), _row("nav")],
            "navs": {"cash": _navs_from_points([("2024-07-01", 0.0, 0.5),
                                                ("2024-07-02", 0.01, 0.5)]),
                     "nav": _navs_from_points([("2024-07-01", 0.0, 0.9),
                                               ("2024-07-02", 0.02, 0.9)])}}
    p = tmp_path / "both.json"
    p.write_text(json.dumps(both), encoding="utf-8")

    assert SA.year_attr_dump(str(p)) == 0
    assert SA.year_attr_dump(str(p), out=str(tmp_path / "y.md")) == 0
    assert "2024" in (tmp_path / "y.md").read_text(encoding="utf-8")
    # 缺一臂时拒绝出数（不许把空序列当 0 收益）
    p2 = tmp_path / "partial.json"
    p2.write_text(json.dumps({"navs": {"cash": both["navs"]["cash"]}}), encoding="utf-8")
    assert SA.year_attr_dump(str(p2)) == 2



# ── q-735：逐月归因 ────────────────────────────────────────────────────────
def _month_points(year="2025", months=12):
    """12 个月各两个交易日；两臂同信号、敞口不同，收益按比例放大。"""
    cash_pts, nav_pts = [], []
    for i in range(1, months + 1):
        r = ((i * 7) % 9 - 4) / 100.0          # -0.04 ~ +0.04 交替
        for day, mult in (("03", 1.0), ("20", 0.5)):
            d = f"{year}-{i:02d}-{day}"
            cash_pts.append((d, r * mult, 0.45))
            nav_pts.append((d, r * mult * 1.5, 0.85))
    return cash_pts, nav_pts


def test_month_attr_chain_equals_year_and_residual_zero():
    """月切片必须严格拼回年：12 个月倍数连乘 = 年倍数（gap 0），
    且每个月三项相加 = 该月相对差、残差 0（q-735 验收第一条）。"""
    cash_pts, nav_pts = _month_points()
    cash, nav = _navs_from_points(cash_pts), _navs_from_points(nav_pts)
    ma = SA.month_attribution(cash, nav, year="2025")

    assert [r["month"] for r in ma["months"]] == [f"2025-{i:02d}" for i in range(1, 13)]
    assert all(r["days"] == 2 for r in ma["months"])
    assert ma["missing_months"] == []
    assert ma["chain_gap_pct"] == pytest.approx(0.0, abs=1e-3)
    for r in ma["months"]:
        assert r["residual_pct"] == pytest.approx(0.0, abs=1e-6)
        assert r["exposure_pct"] + r["selection_pct"] + r["interaction_pct"] \
            == pytest.approx(r["rel_diff_pct"], abs=0.02)
        assert r["rel_diff_pct"] == pytest.approx(
            (1 + r["nav_cum_pct"] / 100) / (1 + r["cash_cum_pct"] / 100) * 100 - 100, abs=0.05)
    # 年度读数与 year_attribution 同一段日期上一致（两套切片不许各说各话）
    ya = SA.year_attribution(cash, nav)
    y25 = [r for r in ya["years"] if r["year"] == "2025"][0]
    assert ma["year_rel_diff_pct"] == pytest.approx(y25["rel_diff_pct"], abs=0.01)
    assert ma["year_wealth_ratio"] == pytest.approx(y25["wealth_ratio"], abs=1e-6)
    # 月 pp 算术和与年 pp 之间要有复利缝的显式登记（不许假装可加）
    assert ma["compounding_gap_pp"] == pytest.approx(
        ma["sum_rel_diff_pct"] - ma["year_rel_diff_pct"], abs=0.01)


def test_month_attr_keeps_month_boundary_day_return():
    """月段第一天收益由上一月末净值算出，不能被 prev_nav=None 当 0 吃掉。"""
    pts = [("2025-01-30", 0.0, 0.5), ("2025-01-31", 0.01, 0.5),
           ("2025-02-03", 0.05, 0.5)]
    ma = SA.month_attribution(_navs_from_points(pts),
                              _navs_from_points([(d, r, 0.9) for d, r, _e in pts]),
                              year="2025")
    by = {r["month"]: r for r in ma["months"]}
    assert by["2025-01"]["days"] == 2
    assert by["2025-01"]["cash_cum_pct"] == pytest.approx(1.0, abs=0.01)
    assert by["2025-02"]["days"] == 1
    assert by["2025-02"]["cash_cum_pct"] == pytest.approx(5.0, abs=0.01)  # 跨月那 5% 落在 2 月
    assert ma["chain_gap_pct"] == pytest.approx(0.0, abs=1e-3)


def test_month_attr_missing_month_is_flagged_not_filled():
    """单臂缺整月：不硬凑一行，单列 missing_months，其余月份照算。"""
    cash_pts, nav_pts = _month_points()
    nav_pts = [p for p in nav_pts if not p[0].startswith("2025-03")]
    ma = SA.month_attribution(_navs_from_points(cash_pts), _navs_from_points(nav_pts),
                              year="2025")

    assert len(ma["months"]) == 11
    assert {"month": "2025-03", "only": "cash"} in ma["missing_months"]
    assert all(r["month"] != "2025-03" for r in ma["months"])


def test_month_attr_year_filter_excludes_other_years():
    """`--month-year` 只切该年；空年号时按 YYYY-MM 键切开，跨年同名月不混。"""
    cash_pts, nav_pts = _month_points("2024", months=2)
    c2, n2 = _month_points("2025", months=2)
    cash = _navs_from_points(cash_pts + c2)
    nav = _navs_from_points(nav_pts + n2)

    only25 = SA.month_attribution(cash, nav, year="2025")
    assert [r["month"] for r in only25["months"]] == ["2025-01", "2025-02"]
    every = SA.month_attribution(cash, nav)
    assert [r["month"] for r in every["months"]] == \
        ["2024-01", "2024-02", "2025-01", "2025-02"]
    assert every["scope"] == "all"


def test_month_attr_tail_giveback_share_of_year():
    """年末月为负、全年为正时登记回吐 pp 与占全年比例（q-735 验收第三条）。"""
    cash_pts, nav_pts = [], []
    for i in range(1, 12):                      # 1-11 月小幅正收益
        d = f"2025-{i:02d}-10"
        cash_pts.append((d, 0.02, 0.45))
        nav_pts.append((d, 0.03, 0.85))
    cash_pts += [("2025-12-10", 0.0, 0.45), ("2025-12-15", -0.04, 0.45)]
    nav_pts += [("2025-12-10", 0.0, 0.85), ("2025-12-15", -0.07, 0.85)]
    ma = SA.month_attribution(_navs_from_points(cash_pts), _navs_from_points(nav_pts),
                              year="2025")

    t = ma["tail_giveback"]
    assert t["month"] == "2025-12"
    assert t["rel_diff_pct"] < 0
    assert t["giveback_pp"] == pytest.approx(-t["rel_diff_pct"], abs=0.01)
    assert t["share_of_year_pct"] == pytest.approx(
        t["giveback_pp"] / ma["year_rel_diff_pct"] * 100, abs=0.2)
    assert 0 < t["share_of_year_pct"] < 100
    assert ma["best_month"]["month"] != "2025-12"
    assert ma["worst_month"]["month"] == "2025-12"


def test_month_attr_identical_arms_all_zero():
    """两臂同值时每月全 0，且没有「回吐」这种叙事（结构上不该出现）。"""
    pts = _month_points()[0]
    navs = _navs_from_points(pts)
    ma = SA.month_attribution(navs, list(navs), year="2025")

    for r in ma["months"]:
        for k in ("rel_diff_pct", "exposure_pct", "selection_pct", "interaction_pct"):
            assert r[k] == pytest.approx(0.0, abs=0.01)
    assert "tail_giveback" not in ma
    assert ma["chain_gap_pct"] == pytest.approx(0.0, abs=1e-3)


def test_render_months_prints_chain_gap_and_giveback():
    cash_pts, nav_pts = [], []
    for i in range(1, 12):
        d = f"2025-{i:02d}-10"
        cash_pts.append((d, 0.02, 0.45)); nav_pts.append((d, 0.03, 0.85))
    cash_pts += [("2025-12-15", -0.04, 0.45)]
    nav_pts += [("2025-12-15", -0.07, 0.85)]
    ma = SA.month_attribution(_navs_from_points(cash_pts), _navs_from_points(nav_pts),
                              year="2025")
    text = SA.render_months(ma)

    assert "| 2025-12 |" in text
    assert "残差" in text and "敞口倍数" in text
    assert "月倍数连乘" in text and "复利缝" in text
    assert "占全年" in text


def test_month_attr_dump_reads_combined_dump(tmp_path):
    """`--month-attr` 只读 dump：正常 dump rc 0 并落 Markdown；缺臂/空年份拒绝出数。"""
    import json
    cash = _navs_from_points(_month_points()[0])
    nav = _navs_from_points(_month_points()[1])
    both = {"meta": {"start": "2025-01-03", "end": "2025-12-20"},
            "rows": [_row("cash"), _row("nav")],
            "navs": {"cash": cash, "nav": nav}}
    p = tmp_path / "both.json"
    p.write_text(json.dumps(both), encoding="utf-8")

    out = tmp_path / "m.md"
    assert SA.month_attr_dump(str(p), year="2025", out=str(out)) == 0
    assert "2025-12" in out.read_text(encoding="utf-8")
    assert SA.month_attr_dump(str(p)) == 0            # 不给年份也能出（全月份）
    assert SA.month_attr_dump(str(p), year="2019") == 2   # 没这段数据，拒绝出空表

    p2 = tmp_path / "partial.json"
    p2.write_text(json.dumps({"navs": {"cash": cash}}), encoding="utf-8")
    assert SA.month_attr_dump(str(p2)) == 2
