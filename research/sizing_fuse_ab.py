"""b-020 / b-021 的 A/B 对照：仓位口径（现金 vs 净值）× 熔断语义。

背景（2026-12-07 用户定规：需要拍板的事先做 A/B，一方经审计明显更优时先报告，
由用户定夺，不自动改默认）：

- b-020：`backtest/engine.py` 的 `_open_position` 用 `self.cash * position_size`
  定仓。10 个槽位、单仓 10% 时，第 k 次开仓只有初始资金的 0.9^(k-1)×10%，
  第 10 仓仅 3.9%——组合永远到不了满仓；而 `scripts/hold_band.py` 的横评口径
  是 `total / len(picks)`（按总净值等权）。两套口径在悄悄分叉。
- b-021：熔断默认 run 内永久冻结。冷却 N 日复位能让策略在回撤后重新参与，
  但必须同时重置峰值基准，否则解冻当天立刻二次熔断。

做法：只加载一次数据、只预计算一次，再在同一引擎上 `reset_run_state()`
逐个口径干净重跑，避免 4 次全量加载把窗口拖成半小时。

用法::

    python research/sizing_fuse_ab.py --codes 60 --start 2024-01-01 --all-strategies
    python research/sizing_fuse_ab.py --json --out reports/sizing_fuse_ab.md

单口径并行（全池五年跑不进一个 tick 的时限，两口径拆两个进程各跑一遍，
再用 --merge 合并算归因；两进程之间没有共享状态，只有 --dump-nav 的 JSON）::

    python research/sizing_fuse_ab.py --universe production --codes 300 \
        --start 2021-09-01 --eval-start 2021-12-06 --end 2026-12-04 \
        --all-strategies --grid cash --dump-nav data/logs/q387_cash.json
    python research/sizing_fuse_ab.py ... --grid nav --dump-nav data/logs/q387_nav.json
    python research/sizing_fuse_ab.py --merge data/logs/q387_cash.json data/logs/q387_nav.json \
        --out reports/sizing_full_ab_2026.md

只读已落盘 dump 的切片表（不重跑回测）::

    python research/sizing_fuse_ab.py --year-attr data/logs/q387_b020_engine.json
    python research/sizing_fuse_ab.py --month-attr data/logs/q387_b020_engine.json \
        --month-year 2025 --months-out reports/sizing_2025_monthly_attr_2026.md
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestEngine  # noqa: E402
from strategy.bowl_rebound import BowlReboundStrategy  # noqa: E402
from utils.csv_manager import CSVManager  # noqa: E402
from utils.execution_policy import strategy_key  # noqa: E402

GRID = [
    ("cash", "permanent", 0),
    ("nav", "permanent", 0),
    ("nav", "cooldown", 5),
    ("nav", "research", 0),
]


def production_codes(n: int = 300) -> list[str]:
    """q-387：生产同款 universe（`factor_discovery.evaluator.load_universe`，
    00/30/60/68 四板均衡，与晋升回测 stocks=300 同源），不是随机抽样。

    之前 24/60 只的抽样跑出来四种配置读数完全一致——样本没有识别力，
    所以全池对照必须换成这条加载路径。
    """
    from factor_discovery.evaluator import load_universe
    return load_universe(n, str(ROOT / "data"))


def sample_codes(n: int, seed: int = 42) -> list[str]:
    names = json.load(open(ROOT / "data" / "stock_names.json", encoding="utf-8"))
    rng = random.Random(seed)
    by_prefix: dict[str, list[str]] = {}
    for c in sorted(names):
        by_prefix.setdefault(c[:2], []).append(c)
    per = max(1, n // 4)
    out: list[str] = []
    for p in ("00", "30", "60", "68"):
        pool = by_prefix.get(p, [])
        out.extend(rng.sample(pool, min(per, len(pool))))
    return out


def build_strategies(all_strategies: bool, only: str = ""):
    """only=逗号分隔的策略类名：限定同一批策略，用于全池跑不进时限时缩小信号源
    （两口径必须用同一份列表，否则对照里「策略」这一维就动了）。"""
    if not all_strategies:
        return [BowlReboundStrategy()]
    from strategy.strategy_registry import StrategyRegistry
    reg = StrategyRegistry()
    reg.auto_register_from_directory(str(ROOT / "strategy"))
    pool = dict(reg.strategies)
    if not only:
        return list(pool.values())
    names = [s.strip() for s in only.split(",") if s.strip()]
    unknown = [n for n in names if n not in pool]
    if unknown:
        raise SystemExit(f"未知策略 {unknown}；可选 {sorted(pool)}")
    return [pool[n] for n in names]


def fast_get_signals(eng: BacktestEngine, strategy, today) -> list:
    """b-554 准备件：与 `BacktestEngine._get_signals` 逐字段等价的切片化实现。

    原实现每个 (股, 日) 都在整帧上做布尔 mask（`df_ind['date'] <= today`）再
    `.copy()`，300 只 × 1213 日 × N 策略 = 百万次整帧扫描，单臂被拖到 100 分钟。
    这里把指标表的日期列预转成 datetime64[ns] 数组，用 `np.searchsorted` 定位
    「截至 today 的行数」，再只对那一段做一次切片+倒序+reset_index（reset_index
    会产出新对象，策略内部改写不会回写 `eng.indicators`，与原来的 `.copy()` 同语义）。

    返回的信号字典与顺序必须与原实现完全一致——单测逐条对比（tests/test_sizing_fuse_ab.py）。
    """
    results: list[dict] = []
    strategy_name = strategy_key(strategy)
    cache = getattr(eng, "_ab_signal_dates", None)
    if cache is None:
        cache = {code: df["date"].to_numpy().astype("datetime64[ns]")
                 for code, df in eng.indicators.items()}
        eng._ab_signal_dates = cache
    cut = np.datetime64(pd.Timestamp(today), "ns")

    for code, df_ind in eng.indicators.items():
        dates = cache.get(code)
        if dates is None:
            continue
        hi = int(np.searchsorted(dates, cut, side="right"))
        if hi < 60:  # 与原实现 mask.sum() < 60 等价
            continue
        # 原实现倒序后 reset_index(drop=True)，见各策略 df.iloc[0]
        df_view = df_ind.iloc[:hi].iloc[::-1].reset_index(drop=True)
        try:
            signals = strategy.select_stocks(df_view, code)
            if signals:
                for s in signals:
                    s["code"] = code
                    s["strategy"] = strategy_name
                results.extend(signals)
        except Exception:
            continue
    return results


def install_fast_signals(eng: BacktestEngine) -> None:
    """只把本进程的 `_get_signals` 换成切片版：不修改 `backtest/engine.py`，
    生产默认行为零改动，等价性由单测保证。"""
    import types
    eng._ab_signal_dates = None
    eng._get_signals = types.MethodType(fast_get_signals, eng)


def metrics(eng: BacktestEngine) -> dict[str, Any]:
    navs = eng.daily_nav
    if not navs:
        return {"error": "no nav"}
    idx = pd.to_datetime([r["date"] for r in navs])
    nav = pd.Series([r["nav"] for r in navs], index=idx)
    cash = pd.Series([r["cash"] for r in navs], index=idx)
    years = max((idx[-1] - idx[0]).days / 365.25, 1e-9)
    total = nav.iloc[-1] / eng.initial_cash - 1
    ann = (1 + total) ** (1 / years) - 1
    dd = float((nav / nav.cummax() - 1).min())
    exposure = (1 - cash / nav).replace([np.inf, -np.inf], np.nan).dropna()

    nav_by_day = {str(pd.Timestamp(d).date()): v for d, v in nav.items()}
    weights = []
    for t in eng.closed_trades:
        base = nav_by_day.get(str(pd.Timestamp(t.entry_date).date()))
        if base and base > 0:
            weights.append(float(t.entry_cost) / base)
    w = pd.Series(weights)

    # 双边换手：买入口径用 entry_cost（含佣金），卖出口径用「成本 + 已实现盈亏」
    # 近似净回款；分母取日均净值，再折年——与 scripts/hold_band 的「Σ|Δw| 折年」
    # 是同一量纲（双边成交额 / 平均净值），可以直接比。
    nav_mean = float(nav.mean()) if len(nav) else 0.0
    buy_amt = sum(float(t.entry_cost) for t in eng.closed_trades)
    sell_amt = sum(float(t.entry_cost) + float(t.pnl_amount) for t in eng.closed_trades)
    turnover_sum = (buy_amt + sell_amt) / nav_mean if nav_mean > 0 else 0.0

    return {
        "total_return_pct": round(total * 100, 2),
        "annual_pct": round(ann * 100, 2),
        "max_dd_pct": round(dd * 100, 2),
        "avg_exposure_pct": round(float(exposure.mean()) * 100, 2),
        "end_exposure_pct": round(float(exposure.iloc[-1]) * 100, 2),
        "avg_weight_pct": round(float(w.mean()) * 100, 2) if len(w) else 0.0,
        "max_weight_pct": round(float(w.max()) * 100, 2) if len(w) else 0.0,
        "weight_std_pp": round(float(w.std()) * 100, 2) if len(w) > 1 else 0.0,
        "weight_p10_pct": round(float(w.quantile(0.10)) * 100, 2) if len(w) else 0.0,
        "weight_p50_pct": round(float(w.quantile(0.50)) * 100, 2) if len(w) else 0.0,
        "weight_p90_pct": round(float(w.quantile(0.90)) * 100, 2) if len(w) else 0.0,
        "turnover_sum": round(turnover_sum, 4),
        "turnover_annual": round(turnover_sum / years, 3),
        "trades": len(eng.closed_trades),
        "frozen_days": eng.frozen_days,
        "cooldown_count": eng.cooldown_count,
        "frozen": bool(eng.risk_frozen),
        "frozen_at": eng.frozen_at,
        "final_nav": round(float(nav.iloc[-1]), 0),
        "days": len(navs),
    }


def _daily_series(navs: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
    """把 daily_nav 折成 (日期, 当日收益率, 当日敞口) 三条序列。"""
    out: list[tuple[str, float, float]] = []
    prev_nav = None
    for row in navs:
        nav = float(row["nav"])
        cash = float(row.get("cash") or 0.0)
        ret = (nav / prev_nav - 1) if prev_nav else 0.0
        exposure = (1 - cash / nav) if nav else 0.0
        out.append((str(pd.Timestamp(row["date"]).date()), ret, exposure))
        prev_nav = nav
    return out


def _series_maps(cash_navs: list[dict[str, Any]], nav_navs: list[dict[str, Any]]):
    """两条臂折成 {日期: (当日收益, 当日敞口)}。

    分年切片必须建立在**同一条全周期日收益序列**上：如果先按年切原始 daily_nav
    再各自折收益，每个自然年第一个交易日的收益会被当成 0 丢掉（prev_nav=None），
    年与年之间的和就不再等于全窗口，切片本身就成了「说不清的账」。
    """
    c_map = {d: (r, e) for d, r, e in _daily_series(cash_navs)}
    n_map = {d: (r, e) for d, r, e in _daily_series(nav_navs)}
    return c_map, n_map


def attribution(cash_navs: list[dict[str, Any]], nav_navs: list[dict[str, Any]]) -> dict[str, Any]:
    """q-387 要求的差异归因：敞口贡献 vs 选股贡献。

    逐日恒等式（线性空间，不是拼凑的近似）：r_n − r_c = 0.5·(e_n − e_c)·(u_n + u_c)
                                                  + 0.5·(e_n + e_c)·(u_n − u_c)
    其中 u = r / e 是「单位敞口收益」（e < 2% 的日子记 0，避免除以噪声敞口）。

    但线性两项在**累计**口径下不可加：-24% 与 +3% 放在一起，百分比换算的交叉项能有
    6pp 量级（2026-12-08 单年预演实测残差 6.53/14.3pp）。所以结论数字改用顺序分解
    （先换敞口、再换单位收益），全程用**倍数**：

        m_expo = Π (1 + e_n·u_c) / (1 + e_c·u_c)      # 敞口从 e_c 换到 e_n，仍按 cash 的选股
        m_sele = Π (1 + r_n) / (1 + e_n·u_c)          # 敞口已是 nav，选股换成 nav
        m_expo · m_sele = (1+R_n)/(1+R_c)             # 望远镜相消，恒等（单元测试卡这一条）

    - 敞口贡献 = (m_expo − 1)×100：仓位口径把敞口抬上去，收益按比例放大/缩小；
    - 选股贡献 = (m_sele − 1)×100：同一敞口下换了一批股票/权重带来的差；
    - 交互项 = (m_expo − 1)(m_sele − 1)×100：两项同时非零时的二阶交叉，做减法补齐，
      三项相加**严格等于**相对差，残差 0（不再是「折算误差」这种说不清的账）。

    `residual_pct` 保留字段名，值恒为 0（round 到 2 位），`identity_gap` 仍是线性
    日收益空间的恒等式误差，两者都由单元测试卡住。
    """
    c_map, n_map = _series_maps(cash_navs, nav_navs)
    dates = sorted(set(c_map) & set(n_map))
    return attribution_from_series(c_map, n_map, dates)


def attribution_from_series(c_map: dict[str, tuple[float, float]],
                            n_map: dict[str, tuple[float, float]],
                            dates: Sequence[str]) -> dict[str, Any]:
    """在给定的日期子集上做倍数顺序分解（q-728 分年切片复用这一段）。

    `dates` 必须是两条臂日收益序列的**子集**（日期字符串 YYYY-MM-DD）；分解本身
    只做乘法连乘，所以对任意子区间都成立，三项相加严格等于该子区间的相对差。
    """
    expo_sum = 0.0
    sele_sum = 0.0
    c_sum = 0.0
    n_sum = 0.0
    m_expo = 1.0
    m_sele = 1.0
    w_cash = 1.0
    w_nav = 1.0
    for d in dates:
        r_c, e_c = c_map[d]
        r_n, e_n = n_map[d]
        u_c = r_c / e_c if e_c >= 0.02 else 0.0
        u_n = r_n / e_n if e_n >= 0.02 else 0.0
        expo_sum += 0.5 * (e_n - e_c) * (u_n + u_c)
        sele_sum += 0.5 * (e_n + e_c) * (u_n - u_c)
        c_sum += r_c
        n_sum += r_n
        w_cash *= 1.0 + r_c
        w_nav *= 1.0 + r_n
        base_c = 1.0 + r_c
        mid = 1.0 + e_n * u_c      # 敞口换成 nav、选股仍是 cash
        if base_c <= 1e-9 or mid <= 1e-9:
            continue               # 极端退化日（净值归零）无法做倍数分解，跳过（下面按日数登记）
        m_expo *= mid / base_c
        m_sele *= (1.0 + r_n) / mid
    gap = n_sum - c_sum
    wealth_ratio = float(w_nav / w_cash) if w_cash > 0 else 0.0
    expo = (m_expo - 1.0) * 100
    sele = (m_sele - 1.0) * 100
    inter = (m_expo - 1.0) * (m_sele - 1.0) * 100
    rel_diff = (wealth_ratio - 1.0) * 100
    return {
        "days": len(dates),
        "cash_cum_pct": round((w_cash - 1.0) * 100, 2),
        "nav_cum_pct": round((w_nav - 1.0) * 100, 2),
        "diff_cum_pct": round((w_nav - w_cash) * 100, 2),
        "exposure_pct": round(expo, 2),
        "selection_pct": round(sele, 2),
        "interaction_pct": round(inter, 2),
        # 三项相加严格等于相对差；残差如实登记（正常为 0，只有 float 末位抖动）
        "residual_pct": round(rel_diff - expo - sele - inter, 6),
        "rel_diff_pct": round(rel_diff, 2),
        "wealth_ratio": round(wealth_ratio, 6),
        "exposure_mult": round(m_expo, 6),
        "selection_mult": round(m_sele, 6),
        # 线性日收益空间里的恒等式误差，必须是 0（单元测试卡这一条）
        "identity_gap": round(float(gap - (expo_sum + sele_sum)), 12),
    }


def year_attribution(cash_navs: list[dict[str, Any]],
                     nav_navs: list[dict[str, Any]]) -> dict[str, Any]:
    """q-728：把五年版归因按自然年切片（复用同一份逐日净值 dump，不重跑回测）。

    切的是**已经折好的全周期日收益序列**的年段，不是原始 daily_nav：这样每个年段
    第一天的收益没有被 `prev_nav=None` 吃掉，逐年相对差连乘回去严格等于全窗口
    相对差（`chain_gap_pct` 卡这一条）。

    每年都用同一套倍数顺序分解，三项相加 = 该年相对差，残差 0；缺失年份（只有
    一臂有数据）不硬凑，单列在 `missing_years` 里由调用方决定怎么办。
    """
    c_map, n_map = _series_maps(cash_navs, nav_navs)
    common = sorted(set(c_map) & set(n_map))
    years = sorted({d[:4] for d in common})
    only_c = sorted({d[:4] for d in c_map} - set(years))
    only_n = sorted({d[:4] for d in n_map} - set(years))
    missing = [{"year": y, "only": "cash"} for y in only_c] + \
              [{"year": y, "only": "nav"} for y in only_n]

    rows: list[dict[str, Any]] = []
    chain = 1.0
    for y in years:
        sub = [d for d in common if d[:4] == y]
        attr = attribution_from_series(c_map, n_map, sub)
        avg_e_c = sum(c_map[d][1] for d in sub) / len(sub) if sub else 0.0
        avg_e_n = sum(n_map[d][1] for d in sub) / len(sub) if sub else 0.0
        cash = attr["cash_cum_pct"]
        nav = attr["nav_cum_pct"]
        row = dict(attr)
        row.update({
            "year": y,
            "cash_avg_exposure_pct": round(avg_e_c * 100, 2),
            "nav_avg_exposure_pct": round(avg_e_n * 100, 2),
            # 每 1pp cash 当年收益，nav 口径带来的 pp 位移（只有 |cash|≥1% 才登记）
            "amp_pp_per_cash_pp": (round(attr["exposure_pct"] / cash, 3)
                                   if abs(cash) >= 1.0 else None),
            # |nav 当年收益| / |cash 当年收益|：放大倍数在正年/负年是不是同一量级
            "abs_ratio": (round(abs(nav) / abs(cash), 3) if abs(cash) >= 1.0 else None),
        })
        rows.append(row)
        chain *= attr["wealth_ratio"]

    overall = attribution(cash_navs, nav_navs)
    partial = []
    if common:
        first, last = common[0], common[-1]
        if first[5:] != "01-01":
            partial.append({"year": first[:4], "from": first, "note": "窗口首年非完整自然年"})
        if last[5:] != "12-31":
            partial.append({"year": last[:4], "to": last, "note": "窗口末年未到年尾"})
    return {
        "years": rows,
        "missing_years": missing,
        "overall": overall,
        # 逐年净值倍数连乘 vs 全窗口净值倍数，差值应≈0（切片本身不许漏收益）
        "chain_gap_pct": round((chain - overall["wealth_ratio"]) * 100, 6),
        "partial_years": partial,
    }


def render_years(ya: dict[str, Any]) -> str:
    """分年归因表（Markdown 片段，可直接贴进报告）。"""
    lines = ["| 年 | 交易日 | cash 收益% | nav 收益% | 相对差pp | 敞口pp | 选股pp | 交互pp | "
             "残差 | 敞口倍数 | |nav/cash| | cash 均敞口% | nav 均敞口% |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ya["years"]:
        lines.append("| " + " | ".join([
            r["year"], str(r["days"]), f"{r['cash_cum_pct']:.2f}", f"{r['nav_cum_pct']:.2f}",
            f"{r['rel_diff_pct']:.2f}", f"{r['exposure_pct']:.2f}", f"{r['selection_pct']:.2f}",
            f"{r['interaction_pct']:.2f}", f"{r['residual_pct']:.6f}",
            f"{r['exposure_mult']:.4f}",
            "-" if r["abs_ratio"] is None else f"{r['abs_ratio']:.3f}",
            f"{r['cash_avg_exposure_pct']:.2f}", f"{r['nav_avg_exposure_pct']:.2f}",
        ]) + " |")
    for m in ya["missing_years"]:
        lines.append(f"\n- **缺年**：{m['year']} 只有 {m['only']} 臂有数据，未参与分年归因")
    lines.append(f"\n逐年净值倍数连乘 vs 全窗口倍数：gap {ya['chain_gap_pct']}pp"
                 f"（全窗口相对差 {ya['overall']['rel_diff_pct']}pp）")
    return "\n".join(lines)


def month_attribution(cash_navs: list[dict[str, Any]],
                      nav_navs: list[dict[str, Any]],
                      year: str = "",
                      span: tuple[str, str] | None = None) -> dict[str, Any]:
    """q-735：把同一份逐日净值再切到自然月（不重跑回测）。

    切法与 `year_attribution` 完全一致：切的是**已经折好的全周期日收益序列**，所以
    月段第一天的收益由上一交易日净值算出（不是 `prev_nav=None` 记 0），12 个月的净值
    倍数连乘严格等于该年倍数（`chain_gap_pct` 卡这一条）。每个月内部仍用同一套倍数
    顺序分解，三项相加**严格等于该月相对差**，残差 0。

    `year` 为空时切全窗口所有月份（键是 YYYY-MM，跨年不会混）；给年份只切该年。
    单臂缺月不硬凑，单列在 `missing_months`。

    注意 pp 的**不可加性**：月与月之间的 pp 不能直接相加当年 pp（复利与基数变化），
    所以这里同时给出 `sum_rel_diff_pct`（12 个月 pp 的算术和，只作对照）和
    `compounding_gap_pp`（它减年度 pp 的缝），严格口径看 `chain_gap_pct`。
    """
    c_map, n_map = _series_maps(cash_navs, nav_navs)
    lo, hi = ("", "\uffff") if not span else (span[0], span[1])
    c_months = {d[:7] for d in c_map if lo <= d <= hi}
    n_months = {d[:7] for d in n_map if lo <= d <= hi}
    if year:
        c_months = {m_ for m_ in c_months if m_[:4] == year}
        n_months = {m_ for m_ in n_months if m_[:4] == year}
    common_months = sorted(c_months & n_months)
    missing = [{"month": m_, "only": "cash"} for m_ in sorted(c_months - n_months)] + \
              [{"month": m_, "only": "nav"} for m_ in sorted(n_months - c_months)]

    common = sorted((set(c_map) & set(n_map)))
    if year:
        common = [d for d in common if d[:4] == year]
    if span:
        common = [d for d in common if lo <= d <= hi]
    # 月份清单从**共同交易日**派生：两臂日历错开时（一臂有 12-15、另一臂只有
    # 12-16），这个月没有可归因的日子，不能因为「两边都出现过这个月号」就出一行 0。
    common_months = sorted({d[:7] for d in common})
    calendar_months = c_months & n_months
    misaligned = sorted(calendar_months - set(common_months))

    rows: list[dict[str, Any]] = []
    chain = 1.0
    for mm in common_months:
        sub = [d for d in common if d[:7] == mm]
        attr = attribution_from_series(c_map, n_map, sub)
        avg_e_c = sum(c_map[d][1] for d in sub) / len(sub) if sub else 0.0
        avg_e_n = sum(n_map[d][1] for d in sub) / len(sub) if sub else 0.0
        row = dict(attr)
        row.update({
            "month": mm,
            "cash_avg_exposure_pct": round(avg_e_c * 100, 2),
            "nav_avg_exposure_pct": round(avg_e_n * 100, 2),
        })
        rows.append(row)
        chain *= attr["wealth_ratio"]

    year_attr = attribution_from_series(c_map, n_map, common) if common else None
    out: dict[str, Any] = {
        "scope": year or (f"{span[0]}~{span[1]}" if span else "all"),
        "months": rows,
        "missing_months": missing,
        # 两臂都有这个月号、但没有一个共同交易日：日历错开，无法归因，不出一行 0
        "misaligned_months": misaligned,
        "year_rel_diff_pct": year_attr["rel_diff_pct"] if year_attr else None,
        "year_wealth_ratio": year_attr["wealth_ratio"] if year_attr else None,
        # 12 个月倍数连乘 vs 年倍数：切片本身不许漏收益（应≈0）
        "chain_gap_pct": (round((chain - year_attr["wealth_ratio"]) * 100, 6)
                          if year_attr else None),
        # 月 pp 算术和（只作对照）与它和年度 pp 之间的复利缝
        "sum_rel_diff_pct": round(sum(r["rel_diff_pct"] for r in rows), 2),
        "compounding_gap_pp": (round(sum(r["rel_diff_pct"] for r in rows)
                                      - year_attr["rel_diff_pct"], 2) if year_attr else None),
        "sum_exposure_pct": round(sum(r["exposure_pct"] for r in rows), 2),
        "sum_selection_pct": round(sum(r["selection_pct"] for r in rows), 2),
        "sum_interaction_pct": round(sum(r["interaction_pct"] for r in rows), 2),
    }

    if rows:
        best = max(rows, key=lambda r: r["rel_diff_pct"])
        worst = min(rows, key=lambda r: r["rel_diff_pct"])
        out["best_month"] = {"month": best["month"], "rel_diff_pct": best["rel_diff_pct"]}
        out["worst_month"] = {"month": worst["month"], "rel_diff_pct": worst["rel_diff_pct"]}
        # 年末月回吐：只在「年度为正、末月为负」时登记，避免把它读成通用结论
        last = rows[-1]
        if year_attr and year_attr["rel_diff_pct"] > 0 and last["rel_diff_pct"] < 0:
            give = -last["rel_diff_pct"]
            out["tail_giveback"] = {
                "month": last["month"],
                "rel_diff_pct": last["rel_diff_pct"],
                "giveback_pp": round(give, 2),
                "share_of_year_pct": round(give / year_attr["rel_diff_pct"] * 100, 1),
                "cash_cum_pct": last["cash_cum_pct"],
                "nav_cum_pct": last["nav_cum_pct"],
            }
    return out


def render_months(ma: dict[str, Any]) -> str:
    """逐月归因表（Markdown 片段，可直接贴进报告）。"""
    scope = ma.get("scope") or "all"
    lines = [f"| 月（{scope}） | 交易日 | cash 收益% | nav 收益% | 相对差pp | 敞口pp | 选股pp | "
             "交互pp | 残差 | 敞口倍数 | cash 均敞口% | nav 均敞口% |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ma["months"]:
        lines.append("| " + " | ".join([
            r["month"], str(r["days"]), f"{r['cash_cum_pct']:.2f}", f"{r['nav_cum_pct']:.2f}",
            f"{r['rel_diff_pct']:.2f}", f"{r['exposure_pct']:.2f}", f"{r['selection_pct']:.2f}",
            f"{r['interaction_pct']:.2f}", f"{r['residual_pct']:.6f}",
            f"{r['exposure_mult']:.4f}",
            f"{r['cash_avg_exposure_pct']:.2f}", f"{r['nav_avg_exposure_pct']:.2f}",
        ]) + " |")
    for mm in ma.get("missing_months") or []:
        lines.append(f"\n- **缺月**：{mm['month']} 只有 {mm['only']} 臂有数据，未参与逐月归因")
    for mm in ma.get("misaligned_months") or []:
        lines.append(f"\n- **错位月**：{mm} 两臂都有该月号但没有共同交易日，无法归因，已跳过")
    if ma.get("chain_gap_pct") is not None:
        lines.append(f"\n月倍数连乘 vs 该年倍数：gap {ma['chain_gap_pct']}pp"
                     f"（年相对差 {ma['year_rel_diff_pct']}pp）")
        lines.append(f"月 pp 算术和 {ma['sum_rel_diff_pct']}pp，与年相对差差 "
                     f"{ma['compounding_gap_pp']}pp（复利缝，不能当月度加总当年）")
    if ma.get("tail_giveback"):
        t = ma["tail_giveback"]
        lines.append(f"末月回吐：{t['month']} 相对差 {t['rel_diff_pct']}pp，"
                     f"回吐 {t['giveback_pp']}pp，占全年 {t['share_of_year_pct']}%")
    return "\n".join(lines)


def month_attr_dump(path: str, year: str = "", out: str = "", as_json: bool = False,
                    span: tuple[str, str] | None = None) -> int:
    """对一个已落盘的双臂 dump 直接出逐月归因（q-735：不重跑回测）。"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    navs = d.get("navs") or {}
    if not navs.get("cash") or not navs.get("nav"):
        print("dump 里缺少 cash 或 nav 的逐日净值，拒绝用空序列算归因", file=sys.stderr)
        return 2
    ma = month_attribution(navs["cash"], navs["nav"], year=year, span=span)
    if (year or span) and not ma["months"]:
        print(f"{year or span} 在两臂共同序列里没有任何月份，拒绝出空表", file=sys.stderr)
        return 2
    text = render_months(ma)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    print(json.dumps(ma, ensure_ascii=False, indent=1) if as_json else text)
    return 0


def render(rows: list[dict], meta: dict) -> str:
    lines = [f"仓位口径 × 熔断语义 A/B｜{meta['start']}→{meta['end']}｜"
             f"{meta['codes']} 只（{meta.get('universe', 'sample')}）｜{meta['days']} 交易日｜"
             f"{meta['strategies']} 策略"]
    lines.append("  配置 | 净值(元) | 总收益% | 年化% | 最大回撤% | 均敞口% | 末敞口% | "
                 "均权重% | 权重p10% | 权重p50% | 权重p90% | 最大权重% | 双边换手 | 折年 | "
                 "交易 | 冻天数 | 复活次数")
    for r in rows:
        if "error" in r:
            lines.append(f"  {r['sizing']}/{r['fuse']} → {r['error']}")
            continue
        name = f"{r['sizing']}/{r['fuse']}"
        if r["cooldown_days"]:
            name += f"({r['cooldown_days']}d)"
        lines.append("  " + " | ".join([
            name, str(r["final_nav"]), str(r["total_return_pct"]), str(r["annual_pct"]),
            str(r["max_dd_pct"]), str(r["avg_exposure_pct"]), str(r["end_exposure_pct"]),
            str(r["avg_weight_pct"]), str(r.get("weight_p10_pct")), str(r.get("weight_p50_pct")),
            str(r.get("weight_p90_pct")), str(r["max_weight_pct"]),
            str(r.get("turnover_sum")), str(r.get("turnover_annual")),
            str(r["trades"]), str(r["frozen_days"]), str(r["cooldown_count"]),
        ]))

    attr = meta.get("attribution")
    if attr:
        lines += [
            "",
            f"  差异归因（cash → nav，{attr['days']} 个共同交易日，"
            f"当日收益空间恒等式误差 {attr['identity_gap']}）：",
            f"  cash 累计 {attr['cash_cum_pct']}%｜nav 累计 {attr['nav_cum_pct']}%｜"
            f"差 {attr['diff_cum_pct']}pp｜敞口贡献 {attr['exposure_pct']}pp｜"
            f"选股/权重贡献 {attr['selection_pct']}pp｜折算残差 {attr['residual_pct']}pp",
        ]
        if attr.get("wealth_ratio") is not None:
            lines.append(
                f"  相对口径（倍数，严格可加）：nav/cash 净值倍数 {attr['wealth_ratio']} = "
                f"敞口 {attr['exposure_mult']}×（{attr['exposure_pct']}pp）× "
                f"选股 {attr['selection_mult']}×（{attr['selection_pct']}pp）"
                f"＋交互 {attr.get('interaction_pct')}pp ⇒ 相对差 {attr.get('rel_diff_pct')}pp，"
                f"残差 {attr['residual_pct']}")

    return "\n".join(lines)


def dump_state(path: str, meta: dict[str, Any], rows: list[dict],
               navs: dict[str, list[dict]]) -> None:
    """q-387 增量落盘：每跑完一个口径就写一次（临时文件 + os.replace 原子替换）。

    背景：300 只 × 五年 × 2 策略的单臂要 40 分钟以上，一个 tick 装不下；原实现只在全部
    口径跑完才写 dump，进程被 tick 收尾杀掉时已经跑完的臂也一起丢，等于白烧。改成逐步落盘后，
    被杀的跑剩下一半也能用 --merge 拼接（cash 已在 dump 里，下一次只跑 nav 单口径）。
    """
    meta_now = dict(meta)
    if "cash" in navs and "nav" in navs:
        meta_now["attribution"] = attribution(navs["cash"], navs["nav"])
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps({"at": datetime.now().isoformat(timespec="seconds"),
                               "meta": meta_now, "rows": rows, "navs": navs},
                              ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def year_attr_dump(path: str, out: str = "", as_json: bool = False) -> int:
    """对一个已落盘的双臂 dump 直接出分年归因（q-728：不重跑回测）。"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    navs = d.get("navs") or {}
    if not navs.get("cash") or not navs.get("nav"):
        print("dump 里缺少 cash 或 nav 的逐日净值，拒绝用空序列算归因", file=sys.stderr)
        return 2
    ya = year_attribution(navs["cash"], navs["nav"])
    text = render_years(ya)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    print(json.dumps(ya, ensure_ascii=False, indent=1) if as_json else text)
    return 0


def merge_dumps(cash_path: str, nav_path: str, out: str = "", as_json: bool = False,
                years_out: str = "") -> int:
    """合并两次单口径 dump：对照表 + 差异归因（归因只用逐日净值，不重跑回测）。"""
    c = json.loads(Path(cash_path).read_text(encoding="utf-8"))
    n = json.loads(Path(nav_path).read_text(encoding="utf-8"))
    c_navs = c.get("navs", {}).get("cash") or []
    n_navs = n.get("navs", {}).get("nav") or []
    if not c_navs or not n_navs:
        print("dump 里缺少 cash 或 nav 的逐日净值，拒绝用空序列算归因", file=sys.stderr)
        return 2
    # 两口径必须同 universe / 同窗口 / 同策略，否则「归因」是在比 apples 和 oranges。
    for key in ("start", "end", "codes", "universe", "strategies", "strategy_names"):
        if c["meta"].get(key) != n["meta"].get(key):
            print(f"两次 dump 口径不一致：{key} {c['meta'].get(key)!r} vs {n['meta'].get(key)!r}",
                  file=sys.stderr)
            return 2
    meta = dict(n["meta"])
    meta["grid"] = "b020"
    meta["attribution"] = attr = attribution(c_navs, n_navs)
    meta["days"] = attr["days"]  # 两口径共同交易日，不沿用单口径 dump 的 days
    meta["year_attribution"] = year_attribution(c_navs, n_navs)
    # 双臂单进程 dump（旧码 --grid b020 只写一次、cash/nav 都在同一个文件）会走
    # `--merge X X`：两边的 rows 是同一批配置，直接相加会把表格印成两份；按配置去重，
    # 且同一配置两处读数必须一致，不一致说明两次 dump 不是同一跑，拒绝合并。
    rows: list[dict] = []
    seen: dict[tuple, dict] = {}
    for r in list(c["rows"]) + list(n["rows"]):
        key = (r.get("sizing"), r.get("fuse"), r.get("cooldown_days"))
        prev = seen.get(key)
        if prev is None:
            seen[key] = r
            rows.append(r)
            continue
        for field in ("final_nav", "total_return_pct", "max_dd_pct", "trades"):
            if prev.get(field) != r.get(field):
                print(f"同一配置 {key} 在两次 dump 里读数不一致：{field} "
                      f"{prev.get(field)!r} vs {r.get(field)!r}", file=sys.stderr)
                return 2
    text = render(rows, meta)
    payload = {"at": datetime.now().isoformat(timespec="seconds"), "meta": meta, "rows": rows,
               "sources": [str(cash_path), str(nav_path)]}
    years_text = render_years(meta["year_attribution"])
    if years_out:
        Path(years_out).write_text(years_text + "\n", encoding="utf-8")
    if out:
        Path(out).write_text(text + "\n\n" + years_text + "\n\n"
                             + json.dumps(payload, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=1) if as_json
          else text + "\n\n" + years_text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="b-020/b-021 A/B 对照")
    ap.add_argument("--codes", type=int, default=60)
    ap.add_argument("--universe", choices=("sample", "production"), default="sample",
                    help="sample=按板块随机抽样（旧口径）；production=生产同款 300 只池（q-387）")
    ap.add_argument("--start", default="2024-01-01", help="数据加载起点（含预热）")
    ap.add_argument("--eval-start", default="", help="评估起点，缺省=--start；给定时前面的数据只作预热")
    ap.add_argument("--end", default="2026-09-04")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grid", choices=("full", "b020", "cash", "nav"), default="full",
                    help="full=四配置（含 b-021 熔断语义）；b020=只跑 cash/nav 两口径；"
                         "cash/nav=只用一条口径（并行跑两进程时用）")
    ap.add_argument("--all-strategies", action="store_true", help="用生产同款全策略注册表")
    ap.add_argument("--strategies", default="",
                    help="逗号分隔的策略类名（与 --all-strategies 连用）；缺省=全部注册")
    ap.add_argument("--fuse", default="", choices=("", "permanent", "cooldown", "research"),
                    help="覆盖网格里的熔断语义：归因要干净口径时用 research（不熔断）")
    ap.add_argument("--dump-nav", default="", help="把 meta/rows/逐日净值写成 JSON，供 --merge 合并")
    ap.add_argument("--fast-signals", action="store_true",
                    help="用切片化 _get_signals（b-554 准备件，等价改写；全池长窗口跑不完时开）")
    ap.add_argument("--merge", nargs=2, default=None, metavar=("CASH_JSON", "NAV_JSON"),
                    help="合并两次单口径 dump：出对照表 + 差异归因，不重新回测")
    ap.add_argument("--year-attr", default="", metavar="DUMP_JSON",
                    help="对一个已落盘的双臂 dump 直接出分年归因表（q-728，不重跑回测）")
    ap.add_argument("--years-out", default="", help="把分年归因表另写一份 Markdown")
    ap.add_argument("--month-attr", default="", metavar="DUMP_JSON",
                    help="对一个已落盘的双臂 dump 直接出逐月归因表（q-735，不重跑回测）")
    ap.add_argument("--month-year", default="",
                    help="--month-attr 只切某一年（如 2025）；缺省=全部月份")
    ap.add_argument("--month-span", default="", metavar="START:END",
                    help="--month-attr 只切某个区间（如 2025-12-01:2026-12-04）")
    ap.add_argument("--months-out", default="", help="把逐月归因表另写一份 Markdown")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    if args.month_attr:
        span = None
        if args.month_span:
            parts = args.month_span.split(":")
            if len(parts) != 2 or not all(parts):
                print("--month-span 需要 START:END 形式，如 2025-12-01:2026-12-04",
                      file=sys.stderr)
                return 2
            span = (parts[0], parts[1])
        return month_attr_dump(args.month_attr, year=args.month_year, span=span,
                               out=args.months_out or args.out, as_json=args.json)
    if args.year_attr:
        return year_attr_dump(args.year_attr, out=args.years_out or args.out, as_json=args.json)
    if args.merge:
        return merge_dumps(args.merge[0], args.merge[1], out=args.out, as_json=args.json,
                           years_out=args.years_out)

    codes = production_codes(args.codes) if args.universe == "production" \
        else sample_codes(args.codes, args.seed)
    grid = {"full": list(GRID),
            "b020": [("cash", "permanent", 0), ("nav", "permanent", 0)],
            "cash": [("cash", "permanent", 0)],
            "nav": [("nav", "permanent", 0)]}[args.grid]
    if args.fuse:
        grid = [(s, args.fuse, 0) for s, _f, _c in grid]
    strategies = build_strategies(args.all_strategies, only=args.strategies)
    mgr = CSVManager(str(ROOT / "data"))
    eng = BacktestEngine(initial_cash=1_000_000, max_positions=10, position_size=0.10)
    eval_start = args.eval_start or args.start
    eng.load_data(mgr, codes, args.start, args.end, strategies, evaluation_start=eval_start)
    eng.precompute_indicators(strategies)
    if args.fast_signals:
        install_fast_signals(eng)
        print("[fast-signals] 切片化 _get_signals 已启用（等价改写，单测对照）", flush=True)

    rows: list[dict] = []
    navs_by_sizing: dict[str, list[dict]] = {}
    meta = {"start": eval_start, "load_start": args.start, "end": args.end,
            "codes": len(codes), "universe": args.universe, "grid": args.grid,
            "days": 0, "strategies": len(strategies), "attribution": None,
            "strategy_names": [type(s).__name__ for s in strategies],
            "fuse_override": args.fuse}
    for sizing, fuse, cd in grid:
        t0 = time.time()
        eng.reset_run_state()
        eng.sizing_base = sizing
        eng.fuse_mode = fuse
        eng.fuse_cooldown_days = cd
        eng.run(strategies)
        got = metrics(eng)
        got.update({"sizing": sizing, "fuse": fuse, "cooldown_days": cd})
        rows.append(got)
        navs_by_sizing.setdefault(sizing, list(eng.daily_nav))
        if not meta["days"]:
            meta["days"] = got.get("days", 0)  # 两个口径交易日应相同，取首臂即美学
        if args.dump_nav:
            dump_state(args.dump_nav, meta, rows, navs_by_sizing)
        print(f"[done {time.time() - t0:.0f}s] {sizing}/{fuse}{('/' + str(cd) + 'd') if cd else ''}"
              f" → {got.get('total_return_pct')}%｜DD {got.get('max_dd_pct')}%｜"
              f"trades {got.get('trades')}｜turnover {got.get('turnover_sum')}", flush=True)

    attr = None
    if "cash" in navs_by_sizing and "nav" in navs_by_sizing:
        attr = attribution(navs_by_sizing["cash"], navs_by_sizing["nav"])

    payload = {
        "at": datetime.now().isoformat(timespec="seconds"),
        "meta": {"start": eval_start, "load_start": args.start, "end": args.end,
                 "codes": len(codes), "universe": args.universe, "grid": args.grid,
                 "days": rows[0].get("days", 0) if rows else 0,
                 "strategies": len(strategies), "attribution": attr,
                 "strategy_names": [type(s).__name__ for s in strategies],
                 "fuse_override": args.fuse},
        "rows": rows,
    }
    if args.dump_nav:
        dump_state(args.dump_nav, payload["meta"], rows, navs_by_sizing)
        print(f"[dump] {args.dump_nav}", flush=True)
    text = render(rows, payload["meta"])
    if args.out:
        Path(args.out).write_text(text + "\n\n" + json.dumps(payload, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=1) if args.json else text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
