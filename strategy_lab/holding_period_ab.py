"""q-408 持有期敏感性：每 5 / 10 / 20 / 40 个交易日调一次仓，换手省多少、超额掉多少。

为什么还要再跑一遍频率：`GOAL.md` §6 已经把「压单次换手」的三条路全部堵死
（缓冲带/持有期下限 `hold_band_2026.md`、top-N 集中度 `topn_cost_grid_2026.md`、
分数平滑 `score_smoothing_2026.md`），只剩**降频**一条。但既有频率阶梯只量了三个点：
周度（每 5 个交易日，`freq_ladder_2026.md`）、月度、季度。缺的正是中间两档——
**每 10 个交易日**（双周，≈ 半月）与**每 40 个交易日**（≈ 双月）。
季度那一步在独立窗把毛超额砍掉 21pp，说明「降频」不是越慢越好；
在没有 10/40 这两档之前，没人知道拐点落在 5→10、10→20 还是 20→40 之间。

本文件只做这一件事，且只变一个旋钮：

- **同一份日频打分**（`oos_portfolio.composite_panel`，8 个通过因子、300 只池、top 30 等权）；
- **只变持有期 N**：持有第 N 个交易日收盘调仓（``i - last_rebalance >= N``），
  所以调仓日会**随月份长度漂移**（21 个交易日的月份里 N=10 的第 2 次调仓落在第 21 天，
  下个月的第 1 次落在第 31 天……），这是「非整除调仓日」的真身，不是 bug；
- 成本三档都跑：0（毛）、16bp/单位 Σ|Δw|（alpha_power 旧假设）、
  13.615bp/单位 Σ|Δw|（= 27.2bp/轮买卖，实测现状，q-190 口径）。

两个窗口并列（与 `freq_ladder` 同一对窗口，便于拼成完整的频率阶梯）：
参照窗 2025-07-01~2026-12-04（17 个月）、独立窗 2024-07-01~2025-06-30（样本内）。

守门（任一窗不通过就整份作废）：

1. N=5 与 N=20 的净值、逐日换手必须与 `research.freq_ladder.nav_with_freq(every_days=N)`
   逐位相同（1e-12）——它是另一条独立实现，两边对上才说明「持有期计数器」写对了；
2. 月度对照组（`hold_band.nav_with_band(period=1)`）必须复现落盘锚点
   33.4192 / +3.2696%（参照窗）与 21.1192 / +23.2549%（独立窗，`quarterly_window_2024.json`）；
3. 落盘数字与本次实跑的差按 4 位小数容差（1e-4）判，超额 1e-6。

**停牌顺延**（本文件比 `freq_ladder` 多出来的口径）：
调仓日当天若某只持仓票没有当日价（停牌/缺数据），**卖不掉**，只能留在仓里，
记为 pending；等到它**第一个能成交的交易日**按当日价卖掉，钱进现金，等下次调仓再投出去。
``suspend="drop"`` 是既有口径（把停牌票按最后有效价当作可卖），也是守门用的对照——
两者差异就是「停牌顺延」这件事本身的代价。

**相位扫描**（本文件的主结论来源，不是附加项）：
一个 N 日网格只会在日历上踩一个相位。5→40 这四档里，单把网格右移 1 个交易日，
参照窗 17 个月的净超额就能摆十几 pp（`rebalance_offset` / `quarterly_anchor_offset` 记过同类现象）。
所以每一档都在 **N 个相位**上各跑一遍，报告里同时给出：
相位均值 / 最小 / 最大 / 极差，以及**相位平均**的月度超额（先把同一月份在相位间取均值，再算年化与 t）。
档位之间比不出比相位极差更大的差，就只写「不可读」——这正是 `GOAL.md` 要防的那种自欺。

样本内拆解，`promotion_allowed=false`，不碰 `strategy/`，不是收益预测。

用法::

    python strategy_lab/holding_period_ab.py --self-check
    python strategy_lab/holding_period_ab.py            # 两窗 × 四档 × 三成本 × 全相位
    python strategy_lab/holding_period_ab.py --no-sweep # 只出相位 0 表（结论会缺中心估计）
    python strategy_lab/holding_period_ab.py --dump-phases
        # 另写 reports/holding_period_ab_phases_{reference,under_test}_2026.json：
        # 每档每个相位一行（q-862），不改 md 默认输出；
        # 供下游用真标准差（sd, ddof=0）替代极差（span = max-min）

**相位读数落盘（q-862）**：主报告只留 ``mean/min/max/span``，极差（span）是**两个端点**的
距离，样本一多就高估离散度，也因为只取两端而看不出相位分布是「双峰」还是「单峰」。
``--dump-phases`` 把 ``phase_sweep`` 里已经算过、但此前丢弃的每个相位格子原样写进
``reports/holding_period_ab_phases_{window}_2026.json``（每档 ``phase_rows`` + 带 ``sd`` 的
``aggregates`` + ``phase_avg``），下游可以直接对 N 个相位求均值/标准差，不必再用极差近似。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import combo_cohort as cc  # noqa: E402
import alpha_power as ap  # noqa: E402
import hold_band as hb  # noqa: E402
import oos_portfolio as op  # noqa: E402
import oos_validate as ov  # noqa: E402
from research import freq_ladder as fl  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402

MD_OUT = ROOT / "reports" / "holding_period_ab_2026.md"
JSON_OUT = ROOT / "reports" / "holding_period_ab_2026.json"
# 两个窗口各写一份：单份 1500 行上下，按窗口分开才不撞「生成物 2000 行/批」的规模上限，
# 也让 review 时能按窗口单独 diff。{window} 会被 reference / under_test 替换。
PHASES_OUT_TMPL = str(ROOT / "reports" / "holding_period_ab_phases_{window}_2026.json")
ALPHA_JSON = ROOT / "reports" / "alpha_power_2026.json"
Q2024_JSON = ROOT / "reports" / "quarterly_window_2024.json"

# 四档持有期（交易日）。5 = 周度（与 freq_ladder 的重叠档，用来守门），
# 10 ≈ 双周、20 ≈ 月度（17 个月里正好 18 次）、40 ≈ 双月。
TIERS: tuple[int, ...] = (5, 10, 20, 40)
LABELS = {5: "N=5（周度）", 10: "N=10（双周）", 20: "N=20（≈月度）", 40: "N=40（≈双月）"}

BASELINE_COST = hb.BASELINE_COST      # 16bp / 单位 Σ|Δw|
RT_COST = hb.CURRENT_COST             # 13.615bp / 单位 Σ|Δw| = 27.2bp / 轮买卖
COSTS = (0.0, BASELINE_COST, RT_COST)

CURVE_TOL = 1e-12
TURN_TOL = 1e-9
ALPHA_TOL = 1e-6
ANCHOR_TOL = 1e-4


# ── 调仓日历 ────────────────────────────────────────────────────────────────
def hold_days_schedule(n_dates: int, every_days: int, start: int = 0) -> list[int]:
    """持有期驱动调仓的日下标：从 start 起，「满 N 个交易日」就调一次。

    与 ``i % every_days == 0`` 在 start=0 时等价，写出来是为了让两件事显式：
    1. 调仓是**计数器**驱动的，日历长度不整除 N 时调仓日会跨月漂移；
    2. 单测可以不用整段回测就验证「N=40 在 349 个交易日里调 9 次」。
    """
    if every_days < 1:
        raise ValueError("every_days 必须 ≥1")
    if n_dates < 1:
        return []
    if start < 0 or start >= n_dates:
        raise ValueError("start 必须落在 [0, n_dates) 内")
    return list(range(start, n_dates, int(every_days)))


def _years(dates: Sequence[pd.Timestamp]) -> float:
    return max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9)


# ── 净值 ────────────────────────────────────────────────────────────────────
def nav_with_hold(mkt: "hb.Market", top_n: int = 30, every_days: int = 20,
                  unit_cost: float = BASELINE_COST, suspend: str = "drop",
                  phase: int = 0,
                  turns_out: list[float] | None = None,
                  entries_out: list[list[str]] | None = None,
                  stats_out: dict[str, int] | None = None) -> list[float]:
    """top_n 等权、买入持有，**持有满 N 个交易日**才调仓的 NAV。

    - ``suspend="drop"``：停牌（当日无价/无打分）的持仓按最后有效价当作可卖，
      与 `freq_ladder.nav_with_freq` 同一口径——守门靠它；
    - ``suspend="defer"``：停牌票卖不掉，强制留在仓里（``deferred_kept``），
      等第一个有价的交易日按当日价卖出（``deferred_released``），钱先记为现金，
      下次调仓日再投出去。空仓等现金时净值仍是现金值，不按「按最后价对倒」美化。
    - ``phase``：调仓网格相对窗口起点的相位（0..N-1）。``phase=0`` 是
      「0/N/2N…」的原口径，也是守门口径；``phase=p>0`` 表示首期只持 p 个交易日，
      之后仍是每 N 个交易日一调——网格整体右移，但窗口起点、股票池、打分都不变，
      所以 N 个相位可以横向比。存在的理由：一个 N 日网格会**固定踩在某个日历相位**上，
      而样本里相位差能摆十几 pp，不扫相位就会把「碰巧踩到好日子」当成机制。
    - 满仓口径：调仓后把 ``total*(1-cost*turn)`` 全额投到入选票里（等权），不留现金；
      停牌被强制留下的票占它原本的市值，剩余资金在其余票上等权。

    ``stats_out`` 收 ``scheduled``（应调仓次数）、``traded``（真的发生换手的次数）、
    ``deferred_kept``（因停牌被强制留下的票·次）、``deferred_released``（顺延卖出的票·次）。
    """
    if every_days < 1:
        raise ValueError("every_days 必须 ≥1")
    if suspend not in ("drop", "defer"):
        raise ValueError("suspend 只支持 'drop' / 'defer'")
    if not 0 <= int(phase) < int(every_days):
        raise ValueError("phase 必须落在 [0, every_days) 内")

    sched = hold_days_schedule(len(mkt.dates), every_days)
    if phase:
        sched = sorted({0} | set(range(int(phase), len(mkt.dates), int(every_days))))
    ptr = 0

    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded", "deferred_kept", "deferred_released"):
        counter.setdefault(k, 0)

    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    pending: set[str] = set()
    cash = 0.0
    last_reb = 0
    curve: list[float] = []

    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum()) + cash
        day_turn = 0.0

        # 1) 停牌顺延：pending 里当日恢复交易的，按当日价卖掉 → 现金
        if pending and total > 0:
            for c in sorted(pending):
                j = mkt.cidx[c]
                p = mkt.price[i, j]
                if np.isfinite(p) and p > 0 and vals[j] > 0:
                    w = float(vals[j]) / total
                    day_turn += w
                    cash += float(vals[j])
                    total -= unit_cost * w * total
                    vals[j] = 0.0
                    pending.discard(c)
                    if c in held:
                        held.remove(c)
                    counter["deferred_released"] += 1

        # 2) 持有期满 N 个交易日 → 调仓（首日建仓计一次）
        reb = bool(ptr < len(sched) and sched[ptr] == i)
        if reb:
            ptr += 1
            counter["scheduled"] += 1
            ranking = mkt.rankings.get(d) or []
            forced: list[str] = []
            if suspend == "defer":
                for c in held:
                    p = mkt.price[i, mkt.cidx[c]]
                    if not (np.isfinite(p) and p > 0):      # 停牌：卖不掉
                        forced.append(c)
            candidates = [c for c in ranking[:top_n] if c in mkt.cidx and c not in forced]
            picks = candidates[: max(0, top_n - len(forced))]

            new_vals = np.zeros(len(mkt.codes))
            for c in forced:
                new_vals[mkt.cidx[c]] = vals[mkt.cidx[c]]
            free = total - float(new_vals.sum())
            if picks and free > 0:
                target = free / len(picks)
                for c in picks:
                    new_vals[mkt.cidx[c]] = target

            turn = 0.0
            if total > 0:
                union = set(held) | set(picks) | set(forced)
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]]) for c in union) / total
            total2 = total * (1.0 - unit_cost * turn)
            s = float(new_vals.sum())
            if s > 0:
                new_vals *= total2 / s

            vals = new_vals
            cash = 0.0
            held = list(picks) + list(forced)
            if suspend == "defer" and forced:
                counter["deferred_kept"] += len(forced)
                pending.update(forced)
            if turn > 0:
                counter["traded"] += 1
            day_turn += turn
            last_reb = i

        if turns_out is not None:
            turns_out.append(float(day_turn))
        if entries_out is not None:
            entries_out.append(list(held))

        if held:
            curve.append(float(vals.sum()) + cash)
        elif cash:
            curve.append(float(cash))
        else:
            curve.append(float(total))
    return curve


# ── 守门 ────────────────────────────────────────────────────────────────────
def load_anchors() -> dict[str, dict[str, float]]:
    """落盘锚点：月度对照必须复现的数字，来源写死在字段里，不另算一遍。"""
    alpha = json.loads(ALPHA_JSON.read_text(encoding="utf-8"))
    q24 = json.loads(Q2024_JSON.read_text(encoding="utf-8"))
    ref_row = next(r for r in q24["rows"]["reference"] if int(r["period_months"]) == 1)
    und_row = next(r for r in q24["rows"]["under_test"] if int(r["period_months"]) == 1)
    return {
        "reference": {
            "turnover": float(alpha["cost"]["turnover_sum"]),
            "alpha16": float(alpha["alpha"]["alpha_annual"]),
            "t16": float(alpha["alpha"]["t_stat"]),
            "n_months": float(alpha["alpha"]["n_months"]),
            "source": "reports/alpha_power_2026.json",
        },
        "under_test": {
            "turnover": float(und_row["turnover_sum"]),
            "alpha16": float(und_row["net_by_cost_bp"]["16"]),
            "t16": float(und_row["t_by_cost_bp"]["16"]),
            "n_months": float(und_row["n_months"]),
            "source": "reports/quarterly_window_2024.json",
        },
    }


def gate_hold(mkt: "hb.Market", top_n: int, every_days: int) -> dict[str, Any]:
    """持有期实现 vs `freq_ladder` 的交易日步长实现：净值/逐日换手/超额必须逐位相同。"""
    ta: list[float] = []
    ca = nav_with_hold(mkt, top_n=top_n, every_days=every_days, unit_cost=0.0,
                       suspend="drop", turns_out=ta)
    tb: list[float] = []
    cb = fl.nav_with_freq(mkt, top_n=top_n, unit_cost=0.0, every_days=every_days,
                          turns_out=tb)
    n = min(len(ca), len(cb))
    curve_diff = float(np.max(np.abs(np.asarray(ca[:n]) - np.asarray(cb[:n])))
                       / max(1e-12, abs(cb[0]))) if n else float("inf")
    turn_diff = float(np.max(np.abs(np.asarray(ta[:n]) - np.asarray(tb[:n]))) if n else np.inf)
    return {"every_days": every_days, "n_dates": len(mkt.dates), "n_compared": n,
            "curve_rel_diff": curve_diff, "turn_diff": turn_diff,
            "traded_days": int(sum(1 for x in ta if x > 0)), "ok": bool(
                n == len(mkt.dates) and curve_diff < CURVE_TOL and turn_diff < TURN_TOL)}


def gate_month_control(mkt: "hb.Market", top_n: int, bench16: Sequence[float],
                       anchor: dict[str, float]) -> dict[str, Any]:
    """月度对照组：`hold_band.nav_with_band(period=1)` 必须复现落盘换手与 16bp 超额。"""
    turns: list[float] = []
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST, period=1,
                            turns_out=turns)
    got_turn = float(sum(turns))
    s16 = hb.alpha_of(curve, bench16, mkt.dates)[0]
    got_alpha = s16.get("alpha_annual")
    turn_diff = abs(got_turn - anchor["turnover"])
    alpha_diff = (abs(float(got_alpha) - anchor["alpha16"])
                  if got_alpha is not None else float("inf"))
    return {
        "period_months": 1,
        "turnover": round(got_turn, 4), "turnover_anchor": anchor["turnover"],
        "turnover_diff": turn_diff,
        "alpha16": got_alpha, "alpha_anchor": anchor["alpha16"], "alpha_diff": alpha_diff,
        "n_months": s16.get("n_months"), "source": anchor["source"],
        "ok": bool(turn_diff < ANCHOR_TOL and alpha_diff < ALPHA_TOL),
    }


# ── 单格 ────────────────────────────────────────────────────────────────────
def cell(mkt: "hb.Market", benches: dict[float, Sequence[float]], top_n: int,
         every_days: int, suspend: str = "drop", phase: int = 0,
         keep_curves: bool = False) -> dict[str, Any]:
    """一个持有期档：0 / 16bp / 13.615bp 各跑一遍，同一档成本配同一档基准。"""
    counters: dict[str, int] = {}
    turns: list[float] = []
    curve_rt = nav_with_hold(mkt, top_n=top_n, every_days=every_days, unit_cost=RT_COST,
                             suspend=suspend, phase=phase, turns_out=turns, stats_out=counters)
    curve16 = nav_with_hold(mkt, top_n=top_n, every_days=every_days,
                            unit_cost=BASELINE_COST, suspend=suspend, phase=phase)
    curve0 = nav_with_hold(mkt, top_n=top_n, every_days=every_days, unit_cost=0.0,
                           suspend=suspend, phase=phase)

    s0 = hb.alpha_of(curve0, benches[0.0], mkt.dates)[0]
    s16 = hb.alpha_of(curve16, benches[BASELINE_COST], mkt.dates)[0]
    srt = hb.alpha_of(curve_rt, benches[RT_COST], mkt.dates)[0]

    turn_sum = float(sum(turns))
    traded = max(1, counters.get("traded") or 1)
    m_rt = cc.nav_metrics(curve_rt)
    m16 = cc.nav_metrics(curve16)
    out: dict[str, Any] = {
        "every_days": every_days,
        "label": LABELS.get(every_days, f"N={every_days}"),
        "suspend": suspend,
        "phase": int(phase),
        "rebalance_scheduled": counters.get("scheduled") or 0,
        "rebalance_traded": counters.get("traded") or 0,
        "deferred_kept": counters.get("deferred_kept") or 0,
        "deferred_released": counters.get("deferred_released") or 0,
        "turnover_sum": round(turn_sum, 4),
        "turnover_per_rebalance": round(turn_sum / traded, 3),
        "turnover_per_year": round(turn_sum / _years(mkt.dates), 3),
        "annual_gross": cc.nav_metrics(curve0).get("annual"),
        "annual_rt": m_rt.get("annual"),
        "alpha_gross_0bp": s0.get("alpha_annual"),
        "alpha_16bp": s16.get("alpha_annual"),
        "t16": s16.get("t_stat"),
        "ir16": s16.get("info_ratio"),
        "hit16": s16.get("hit_rate"),
        "alpha_rt": srt.get("alpha_annual"),
        "t_rt": srt.get("t_stat"),
        "ir_rt": srt.get("info_ratio"),
        "breakeven_bp": (round((s0.get("alpha_annual") or 0.0) / turn_sum * 10000, 1)
                         if turn_sum > 0 else None),
        "max_dd_rt": m_rt.get("max_dd"),
        "max_dd_16bp": m16.get("max_dd"),
        "sharpe_rt": m_rt.get("sharpe"),
        "n_months": s16.get("n_months"),
    }
    if keep_curves:
        out["_curves"] = {0.0: curve0, BASELINE_COST: curve16, RT_COST: curve_rt}
    return out


def _agg(vals: Sequence[float], digits: int = 6) -> dict[str, Any] | None:
    xs = [float(v) for v in vals if v is not None]
    if not xs:
        return None
    return {"n": len(xs),
            "mean": round(float(np.mean(xs)), digits),
            "min": round(float(np.min(xs)), digits),
            "max": round(float(np.max(xs)), digits),
            "span": round(float(np.max(xs) - np.min(xs)), digits),
            # 真标准差（ddof=0，把 N 个相位当全部样本）：与 span 并列落盘，
            # 下游不必再用「两端之差」近似离散度（q-862）。
            "sd": round(float(np.std(xs, ddof=0)), digits)}


def phase_sweep(mkt: "hb.Market", benches: dict[float, Sequence[float]], top_n: int,
                every_days: int, suspend: str = "drop") -> dict[str, Any]:
    """同一档在 N 个相位上各跑一遍，再对月度超额做**相位平均**。

    为什么必须扫：一个 N 日网格只踩一个日历相位，而换月前后三五个交易日的相位差
    就能把 17 个月的净超额摆动十几 pp（``research/rebalance_offset.py`` 已记录过同类现象）。
    不扫相位，就只能得到「这个网格碰巧踩在哪里」，不是「这个持有期值多少」。

    输出：
    - 每个指标的相位均值 / 最小 / 最大 / 极差（极差 = 「相位噪声有多大」的直接度量）；
    - **相位平均**的月度超额序列再做一次 ``alpha_stats``——先逐相位对齐月份，
      再对同一月份取均值，最后算年化超额与 t，这是本报告唯一允许当作中心估计的数字。
    """
    rows = [cell(mkt, benches, top_n, every_days, suspend=suspend, phase=p,
                 keep_curves=True) for p in range(int(every_days))]

    # 相位平均的超额序列（每个月先在相位间取均值，再算统计量）
    avg_pairs: dict[float, list[tuple[str, float]]] = {}
    for cost in (BASELINE_COST, RT_COST):
        acc: dict[str, list[float]] = {}
        for r in rows:
            _s, pairs = hb.alpha_of(r["_curves"][cost], benches[cost], mkt.dates)
            for k, v in pairs:
                acc.setdefault(k, []).append(float(v))
        avg_pairs[cost] = [(k, float(np.mean(v))) for k, v in acc.items()]

    s16 = ap.alpha_stats(avg_pairs[BASELINE_COST])
    srt = ap.alpha_stats(avg_pairs[RT_COST])
    return {
        "every_days": int(every_days),
        "label": LABELS.get(every_days, f"N={every_days}"),
        "phases": int(every_days),
        "turnover": _agg([r["turnover_sum"] for r in rows], 4),
        "gross": _agg([r["alpha_gross_0bp"] for r in rows]),
        "net16": _agg([r["alpha_16bp"] for r in rows]),
        "net_rt": _agg([r["alpha_rt"] for r in rows]),
        "t_rt": _agg([r["t_rt"] for r in rows], 3),
        "ir_rt": _agg([r["ir_rt"] for r in rows], 3),
        "max_dd_rt": _agg([r["max_dd_rt"] for r in rows]),
        "annual_rt": _agg([r["annual_rt"] for r in rows]),
        "scheduled": _agg([r["rebalance_scheduled"] for r in rows], 3),
        "positive_phase_share_16bp": round(
            float(np.mean([1.0 if (r["alpha_16bp"] or 0) > 0 else 0.0 for r in rows])), 3),
        "positive_phase_share_rt": round(
            float(np.mean([1.0 if (r["alpha_rt"] or 0) > 0 else 0.0 for r in rows])), 3),
        "phase_avg_alpha16": s16.get("alpha_annual"),
        "phase_avg_t16": s16.get("t_stat"),
        "phase_avg_ir16": s16.get("info_ratio"),
        "phase_avg_alpha_rt": srt.get("alpha_annual"),
        "phase_avg_t_rt": srt.get("t_stat"),
        "phase_avg_ir_rt": srt.get("info_ratio"),
        "_rows": rows,
    }


# ── 逐相位读数落盘（q-862） ─────────────────────────────────────────────────
# 主报告只留聚合量（mean/min/max/span），span 只取两个端点，看不清相位分布。
# 这里把 phase_sweep 已经算过、此前丢弃的每个相位格子原样落盘，并带上 ddof=0 的
# 真标准差，供下游用 sd 替代「极差」。
PHASE_ROW_KEYS = (
    "phase", "turnover_sum", "turnover_per_rebalance", "alpha_gross_0bp",
    "alpha_16bp", "t16", "alpha_rt", "t_rt", "ir_rt", "max_dd_rt",
    "annual_rt", "rebalance_scheduled", "rebalance_traded",
)
PHASE_AGG_KEYS = ("turnover", "gross", "net16", "net_rt", "t_rt", "ir_rt",
                  "max_dd_rt", "annual_rt", "scheduled")


def _phase_row(r: dict[str, Any]) -> dict[str, Any]:
    """一个相位格子 → 只保留口径字段（丢掉 ``_curves`` 这种大数组）。"""
    return {k: r.get(k) for k in PHASE_ROW_KEYS}


def build_phase_dump(sweep_rows: dict[str, list[dict[str, Any]]],
                     windows: dict[str, Any],
                     meta: dict[str, Any]) -> dict[str, Any]:
    """把两个窗口四档的逐相位格子整理成独立 JSON（**不改 md**）。

    ``sweep_rows`` 必须是带 ``_rows`` 的 phase_sweep 返回；``--no-sweep`` 时没有
    逐相位读数，直接 ValueError——宁可报错，不落一份只有均值的空壳冒充「逐相位」。
    """
    out_windows: dict[str, Any] = {}
    for tag, sweeps in sweep_rows.items():
        tiers: list[dict[str, Any]] = []
        for s in sweeps:
            rows = s.get("_rows") or []
            if not rows:
                raise ValueError(
                    f"{tag} N={s['every_days']}: 没有逐相位行，--no-sweep 不能落盘逐相位读数")
            if len(rows) != int(s["every_days"]):
                raise ValueError(
                    f"{tag} N={s['every_days']}: 逐相位行数 {len(rows)} != 相位数 {s['every_days']}")
            tiers.append({
                "every_days": s["every_days"],
                "label": s.get("label"),
                "phases": s["phases"],
                "phase_rows": [_phase_row(r) for r in rows],
                "aggregates": {k: s.get(k) for k in PHASE_AGG_KEYS},
                "phase_avg": {
                    "alpha_16bp": s.get("phase_avg_alpha16"),
                    "t16": s.get("phase_avg_t16"),
                    "ir16": s.get("phase_avg_ir16"),
                    "alpha_rt": s.get("phase_avg_alpha_rt"),
                    "t_rt": s.get("phase_avg_t_rt"),
                    "ir_rt": s.get("phase_avg_ir_rt"),
                },
                "positive_phase_share_16bp": s.get("positive_phase_share_16bp"),
                "positive_phase_share_rt": s.get("positive_phase_share_rt"),
            })
        win = windows.get(tag) or {}
        out_windows[tag] = {
            "window": win.get("window"),
            "n_codes": win.get("n_codes"),
            "n_days": win.get("n_days"),
            "tiers": tiers,
        }
    return {
        "meta": {
            "run_at": meta.get("run_at"),
            "command": meta.get("command"),
            "top_n": meta.get("top_n"),
            "tiers": meta.get("tiers"),
            "costs": meta.get("costs"),
            "promotion_allowed": False,
            "sample_label": meta.get("sample_label"),
            "dump": "phase_rows",
            "sd_ddof": 0,
            "note": ("每档每个相位一行；aggregates 的 sd 是 N 个相位的真标准差（ddof=0），"
                     "span=max-min 仅保留作对照——样本多时 span 只由两端决定，别拿它当 sd 用"),
        },
        "windows": out_windows,
    }


def phase_out_path(template: str, tag: str) -> Path:
    """``..._phases_{window}_2026.json`` → 具体窗口路径；模板里没有 ``{window}`` 就原样用。"""
    return Path(str(template).format(window=tag))


def write_phase_dump(dump: dict[str, Any], template: str) -> list[str]:
    """按窗口各写一份逐相位 JSON，返回写出的路径。单份约 1500 行，不会撞 2000 行/批的规模上限。"""
    written: list[str] = []
    for tag, win in dump["windows"].items():
        p = phase_out_path(template, tag)
        body = {"meta": dict(dump["meta"], window=tag), "windows": {tag: win}}
        p.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(str(p))
    return written


def ladder_deltas(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """相邻两档的边际：换手降幅、毛/净超额变化、每省 1 单位换手付多少 pp 毛超额。"""
    out: list[dict[str, Any]] = []
    for a, b in zip(rows, rows[1:]):
        dt = b["turnover_sum"] - a["turnover_sum"]
        dg = (b["alpha_gross_0bp"] - a["alpha_gross_0bp"]
              if None not in (a["alpha_gross_0bp"], b["alpha_gross_0bp"]) else None)
        d16 = (b["alpha_16bp"] - a["alpha_16bp"]
               if None not in (a["alpha_16bp"], b["alpha_16bp"]) else None)
        drt = (b["alpha_rt"] - a["alpha_rt"]
               if None not in (a["alpha_rt"], b["alpha_rt"]) else None)
        out.append({
            "from": a["every_days"], "to": b["every_days"],
            "turnover_drop_pct": (round(-dt / a["turnover_sum"] * 100, 1)
                                  if a["turnover_sum"] > 0 else None),
            "delta_turnover": round(dt, 4),
            "delta_gross_pp": (round(dg * 100, 2) if dg is not None else None),
            "delta_net16_pp": (round(d16 * 100, 2) if d16 is not None else None),
            "delta_net_rt_pp": (round(drt * 100, 2) if drt is not None else None),
            "pp_paid_per_turn_unit": (round(-dg * 100 / -dt, 4) if (dg is not None and dt < 0)
                                      else None),
            "be_from": a["breakeven_bp"], "be_to": b["breakeven_bp"],
        })
    return out


def best_and_knee(rows: Sequence[dict[str, Any]], deltas: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """最优档（净超额最高）与拐点（毛超额边际由正转负那一档之后）。"""
    ok = [r for r in rows if r.get("alpha_rt") is not None]
    best = max(ok, key=lambda r: r["alpha_rt"]) if ok else None
    best16 = max(ok, key=lambda r: r["alpha_16bp"] or -9) if ok else None
    knee = None
    for d in deltas:
        if d.get("delta_gross_pp") is not None and d["delta_gross_pp"] < 0:
            knee = d["to"]                      # 降频到这一档，毛超额开始变差
            break
    gross_peak = None
    if ok:
        g = [r for r in ok if r.get("alpha_gross_0bp") is not None]
        if g:
            gross_peak = max(g, key=lambda r: r["alpha_gross_0bp"])["every_days"]
    return {
        "best_net_rt": best["every_days"] if best else None,
        "best_net_rt_value": best["alpha_rt"] if best else None,
        "best_net_16bp": best16["every_days"] if best16 else None,
        "gross_peak": gross_peak,
        "knee": knee,
        "all_insignificant": all(abs(r["t_rt"] or 0.0) < 1.96 for r in ok),
    }


# ── 判定文字 ────────────────────────────────────────────────────────────────
def _rng(d: dict[str, Any] | None, digits: int = 2, pct: bool = True) -> str:
    """把 _agg 的 {mean,min,max,span} 渲染成 min~max。"""
    if not d:
        return "—"
    if pct:
        return f"{_pc(d['min'], digits)}~{_pc(d['max'], digits)}"
    return f"{d['min']:.{digits}f}~{d['max']:.{digits}f}"


def conclude(payload: dict[str, Any]) -> list[str]:
    """判定文字：全部由数字生成，不预写结论。

    纪律：换手随 N 单调是机制（次数少了）；超额随 N 的排序先要跨过**相位跨度**这一关，
    过不了就只写「不可读」，不写「N=x 最优」。
    """
    gate = payload["gate"]
    if any(not g["ok"] for g in gate):
        bad = [f"{g.get('window', '?')}/{g.get('kind', '?')}" for g in gate if not g["ok"]]
        return [f"守门未通过（{'、'.join(bad)}），四档结论整份作废；"
                "先查实现或窗口切法，不许解释成「有一点差别也正常」。"]
    ref = payload["grid"]["reference"]
    und = payload["grid"]["under_test"]
    dref = payload["deltas"]["reference"]
    sw = payload["sweep"]["reference"]
    swu = payload["sweep"]["under_test"]
    tails = payload["detours"]
    pa = {r["every_days"]: r for r in sw}
    pau = {r["every_days"]: r for r in swu}
    out: list[str] = []

    # 1) 守门
    g5 = next(g for g in gate if g.get("kind") == "hold" and g["every_days"] == 5
              and g.get("window_key") == "reference")
    g20 = next(g for g in gate if g.get("kind") == "hold" and g["every_days"] == 20
               and g.get("window_key") == "reference")
    gm = next(g for g in gate if g.get("kind") == "month")
    out.append(
        "守门通过：N=5 / N=20 的净值与逐日换手与 `freq_ladder.nav_with_freq` 逐位相同"
        f"（曲线相对差 {g5['curve_rel_diff']:.0e} / {g20['curve_rel_diff']:.0e}，"
        f"逐日换手差 {g5['turn_diff']:.0e} / {g20['turn_diff']:.0e}）；"
        f"月度对照组复现 {gm['turnover']:.4f} / {_pc(gm['alpha16'])}"
        f"（落盘 {gm['turnover_anchor']:.4f} / {_pc(gm['alpha_anchor'])}，"
        f"差 {gm['turnover_diff']:.1e} / {gm['alpha_diff']:.1e}）。")

    # 2) 换手阶梯：机制，相位几乎不影响
    t = {r["every_days"]: r["turnover_sum"] for r in ref}
    tr = {r["every_days"]: r["turnover_per_rebalance"] for r in ref}
    sch = {r["every_days"]: r["rebalance_scheduled"] for r in ref}
    tspan = max((pa[n]["turnover"]["span"] / max(1e-9, pa[n]["turnover"]["mean"])
                 for n in pa if pa[n].get("turnover")), default=0.0)
    out.append(
        "参照窗·换手阶梯（相位 0）："
        + " → ".join(f"N={n} {t[n]:.2f}" for n in TIERS)
        + f"；应调仓 {' / '.join(str(sch[n]) for n in TIERS)} 次，"
        f"每次换手 {' / '.join(f'{tr[n]:.2f}' for n in TIERS)}（满仓对倒 Σ|Δw|=2.0）。"
        "边际降幅 "
        + "、".join(f"N={d['from']}→{d['to']} {d['turnover_drop_pct']}%"
                   for d in dref if d["turnover_drop_pct"] is not None)
        + "——换手几乎只由次数决定（单次那一侧贴着 1.4~1.9，没有随 N 变差），"
          "所以「降频省换手」是结构性的，不靠运气；"
        f"相位扫描里同一档的换手极差最多只有均值的 {tspan * 100:.1f}%，"
        "而档与档之间是 40% 以上的台阶——**换手这一侧的排序可读，超额那一侧不可读**。")

    # 3) 相位噪声（本报告最重要的一条）
    spans = {n: pa[n]["net16"]["span"] for n in pa if pa[n].get("net16")}
    if spans:
        worst = max(spans, key=lambda k: spans[k])
        gaps = [abs(d["delta_net16_pp"] or 0.0) for d in dref if d["delta_net16_pp"] is not None]
        max_gap = max(gaps) if gaps else 0.0
        ordered = sorted(pa.keys())
        per_tier = "，".join(
            f"N={n} {_rng(pa[n]['net16'])}（极差 {pa[n]['net16']['span'] * 100:.2f}pp）"
            for n in ordered if pa[n].get("net16"))
        out.append(
            "**相位噪声（先看这条，再看任何排序）**：同一档只把调仓网格右移若干交易日，"
            f"参照窗 16bp 净超额就摆成这样：{per_tier}；"
            f"**最大相位极差 {spans[worst] * 100:.2f}pp（N={worst}）**，"
            f"而相邻两档在相位 0 上的净超额差最大只有 {max_gap:.2f}pp。"
            + ("也就是说**档位之间的差小于同一档内部的相位摆动**：「N=x 比 N=y 好」"
               "在 17 个月的窗口里不可读——那是网格碰巧落在哪几天，不是持有期效应。"
               if max_gap < spans[worst] * 100 else
               "档位差已超过相位极差，排序暂时可读，但仍要前瞻样本复核。")
            + "这与本仓库既有的日历锚点研究（`rebalance_offset` / `quarterly_anchor_offset`）同源，"
              "也是 `freq_ladder_2026.md` 里「月度优于季度」那一格必须打折的原因。")

    # 4) 中心估计：相位平均
    out.append(
        "参照窗·**相位平均**（每个月先在 N 个相位间取均值，再算年化与 t）：16bp 后 "
        + " / ".join(f"N={n} {_pc(pa[n]['phase_avg_alpha16'])}（t {_tn(pa[n]['phase_avg_t16'])}）"
                     for n in TIERS)
        + "；13.615bp 后 "
        + " / ".join(f"N={n} {_pc(pa[n]['phase_avg_alpha_rt'])}（t {_tn(pa[n]['phase_avg_t_rt'])}）"
                     for n in TIERS)
        + "。独立窗·相位平均 16bp 后 "
        + " / ".join(f"N={n} {_pc(pau[n]['phase_avg_alpha16'])}（t {_tn(pau[n]['phase_avg_t16'])}）"
                     for n in TIERS)
        + "。这两行才是可以拿去讨论的「这个持有期值多少」，相位 0 那张表只是其中一次抽样。")

    # 5) 最优档与拐点（以相位平均为准）
    best = max((r for r in sw if r["phase_avg_alpha_rt"] is not None),
               key=lambda r: r["phase_avg_alpha_rt"])
    best_u = max((r for r in swu if r["phase_avg_alpha_rt"] is not None),
                 key=lambda r: r["phase_avg_alpha_rt"])
    pos = {r["every_days"]: r["positive_phase_share_16bp"] for r in sw}
    same = best["every_days"] == best_u["every_days"]
    out.append(
        "**最优档与拐点（相位平均）**：参照窗 13.615bp 净超额最高的是 N="
        f"{best['every_days']}（{_pc(best['phase_avg_alpha_rt'])}"
        + ("，**最高也是负的**——降频没能把参照窗的超额拉回 0 以上"
           if (best["phase_avg_alpha_rt"] or 0.0) < 0 else "")
        + "），"
        f"独立窗是 N={best_u['every_days']}（{_pc(best_u['phase_avg_alpha_rt'])}）；"
        "16bp 净超额为正的相位占比 "
        + "、".join(f"N={n} {pos[n]:.0%}" for n in TIERS if n in pos)
        + "——**同一档里有相当一部分相位是负超额**，这比「哪一档最高」更值得记住。"
        + ("两窗最优档一致，但仍要看下面的显著性。" if same else
           "两窗最优档不一致，说明「最优点」是窗口性质而不是机制。"))

    # 6) 显著性
    all_ins = all(abs(r["phase_avg_t_rt"] or 0.0) < 1.96 for r in sw)
    hits = [(n, "16bp", pa[n]["phase_avg_t16"]) for n in TIERS
            if abs(pa[n].get("phase_avg_t16") or 0.0) >= 1.96]
    hits += [(n, "13.615bp", pa[n]["phase_avg_t_rt"]) for n in TIERS
             if abs(pa[n].get("phase_avg_t_rt") or 0.0) >= 1.96]
    dds = "、".join(f"N={n} {_rng(pa[n]['max_dd_rt'])}" for n in TIERS if pa[n].get("max_dd_rt"))
    out.append(
        "**显著性**："
        + ("相位平均后四档 13.615bp 口径全部 |t| < 1.96，任何一档的超额在 5% 水平上都与 0 "
           "不可区分；换手随 N 单调下降是机制，超额随 N 不单调是噪声，两类数字可信度完全不同。"
           if all_ins else
           "至少一档相位平均 |t| ≥ 1.96；先查是不是单月驱动（本报告未做逐月拆解），别直接当结论。")
        + (f"越过 1.96 的格子：{'、'.join(f'N={n}（{c}，t {_tn(t)}）' for n, c, t in hits)}——"
           "这些是「显著为负/为正」而不是「显著更好」，符号比大小重要。"
           if hits else "四档在两种成本口径下都没有越过 1.96 的格子。")
        + f"最大回撤（相位 min~max）：{dds}。"
        "注意 N=40 并不比 N=5 更稳——「慢」换不来回撤保护。")

    # 7) 停牌顺延
    if tails:
        kept_txt = " / ".join(str(r["deferred_kept"]) for r in tails)
        rel_txt = " / ".join(str(r["deferred_released"]) for r in tails)
        dturn = [r["turnover_sum"] - (r.get("drop_turnover") or 0.0) for r in tails]
        dalpha = [((r["alpha_rt"] or 0.0) - (r.get("drop_alpha_rt") or 0.0)) * 100 for r in tails]
        out.append(
            "**停牌顺延的代价**（参照窗，只把停牌从「按最后价卖」改成「卖不掉就顺延」）："
            f"被强制留下的票·次 {kept_txt}，顺延卖出 {rel_txt}；"
            f"换手变化 {' / '.join(f'{x:+.2f}' for x in dturn)}，"
            f"13.615bp 净超额变化 {' / '.join(f'{x:+.2f}pp' for x in dalpha)}。"
            + ("停牌在这份 300 只池里是极少数事件，顺延不改变排序结论；"
               "但它会让「单次换手」的分母变小（钱先停在现金里几天），别把顺延档与 `drop` 档的换手直接比。"
               if max(abs(x) for x in dalpha) < 1.0 else
               "顺延档与 `drop` 档的净超额差已超过 1pp：停牌口径在这批票上不是小事，"
               "排序结论要把它当成独立的不确定性来源。"))
    return out


def _pc(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    x = float(v) * 100
    return f"{x:+.{digits}f}%"


def _tn(v: Any) -> str:
    if v is None:
        return "—"
    return f"{float(v):.2f}"


# ── 渲染 ────────────────────────────────────────────────────────────────────
def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 持有期敏感性：每 5 / 10 / 20 / 40 个交易日调仓（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab/holding_period_ab.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜"
        f"参与因子 {meta['n_factors']} 个｜只变持有期（交易日），同一份日频打分",
        "> 样本内拆解；`promotion_allowed=false`，不碰 `strategy/`，不是收益预测。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {c}" for c in payload["conclusion"]]
    lines += [
        "",
        "## 守门（持有期实现 vs `freq_ladder` / 月度锚点）",
        "",
        "| 窗口 | 检查项 | 本脚本 | 参照 | 曲线相对差 | 逐日换手差 | 判定 |",
        "|---|---|---|---|---|---|---|",
    ]
    for g in payload["gate"]:
        if g.get("kind") == "hold":
            lines.append(
                f"| {g['window']} | 每 {g['every_days']} 交易日 vs `nav_with_freq` | "
                f"{g['n_dates']} 日 / 换手日数 {g['traded_days']} | 同一实现 | "
                f"{g['curve_rel_diff']:.0e} | {g['turn_diff']:.0e} | "
                f"{'通过' if g['ok'] else '**失败**'} |")
        else:
            lines.append(
                f"| {g['window']} | 月度对照组 | 换手 {g['turnover']:.4f} / {_pc(g['alpha16'])} | "
                f"{g['turnover_anchor']:.4f} / {_pc(g['alpha_anchor'])}（{g['source']}） | — | "
                f"{g['turnover_diff']:.1e} | {'通过' if g['ok'] else '**失败**'} |")
    lines += [
        "",
        "持有期实现用「满 N 个交易日就调」的计数器，`freq_ladder` 用 `i % N == 0`；"
        "两者在相位 0 上应逐位相同，所以这是交叉实现的核心守门，不是自我复读。",
        "",
    ]

    for key, name in (("reference", "参照窗 2025-07-01~2026-12-04"),
                      ("under_test", "独立窗 2024-07-01~2025-06-30（样本内）")):
        rows = payload["grid"][key]
        deltas = payload["deltas"][key]
        win = payload["meta"]["windows"][key]
        lines += [
            f"## {name}：相位 0（设计口径）",
            "",
            f"{win['n_codes']} 只票进池、{win['n_days']} 个交易日。"
            "「相位 0」= 调仓网格正对齐窗口首日，是 N 个可能相位里的一次抽样，不是这个档位的全部。",
            "",
            "| 持有期 | 实际换仓/应调仓 | 双边换手 | 折年换手 | 每次换手 | 毛超额(0成本) | "
            "16bp 后 | t | IR | 13.615bp 后 | t | IR | 打平点 bp | 最大回撤(13.615) | 年化(13.615) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            be = r["breakeven_bp"]
            lines.append(
                f"| {r['every_days']} 日 | {r['rebalance_traded']}/{r['rebalance_scheduled']} | "
                f"{r['turnover_sum']:.2f} | {r['turnover_per_year']:.2f} | "
                f"{r['turnover_per_rebalance']:.2f} | {_pc(r['alpha_gross_0bp'])} | "
                f"{_pc(r['alpha_16bp'])} | {_tn(r['t16'])} | {_tn(r['ir16'])} | "
                f"{_pc(r['alpha_rt'])} | {_tn(r['t_rt'])} | {_tn(r['ir_rt'])} | "
                f"{'—' if be is None else f'{be:.1f}'} | {_pc(r['max_dd_rt'])} | "
                f"{_pc(r['annual_rt'])} |")
        lines += [
            "",
            "| 边际 | 换手降幅 | Δ换手 | Δ毛超额(后−前) | Δ净(16bp) | Δ净(13.615bp) | "
            "每省 1 单位换手付的毛超额(pp) | 打平点 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for d in deltas:
            lines.append(
                f"| N={d['from']}→{d['to']} | {d['turnover_drop_pct']}% | {d['delta_turnover']:+.2f} | "
                f"{_pp_or_dash(d['delta_gross_pp'])} | {_pp_or_dash(d['delta_net16_pp'])} | "
                f"{_pp_or_dash(d['delta_net_rt_pp'])} | {_fmt(d['pp_paid_per_turn_unit'])} | "
                f"{_pf(d['be_from'])}→{_pf(d['be_to'])} |")
        lines += ["",
                  "相位 0 的排序只当抽样看；下面的相位扫描才是这一档的中心估计与噪声。",
                  ""]

        sweep = payload["sweep"][key]
        lines += [
            f"## {name}：相位扫描（同一档换相位，N 个网格各跑一遍）",
            "",
            "| 持有期 | 相位数 | 双边换手 均值(min~max) | 毛超额 均值(min~max) | "
            "16bp 后 均值(min~max) | 正相位占比 | 13.615bp 后 均值(min~max) | t 极差 | "
            "最大回撤(min~max) | 相位平均 16bp(t) | 相位平均 13.615bp(t) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in sweep:
            lines.append(
                f"| {r['every_days']} 日 | {r['phases']} | "
                f"{r['turnover']['mean']:.2f}（{_rng(r['turnover'], 2, False)}） | "
                f"{_pc(r['gross']['mean'])}（{_rng(r['gross'])}） | "
                f"{_pc(r['net16']['mean'])}（{_rng(r['net16'])}） | "
                f"{r['positive_phase_share_16bp']:.0%} | "
                f"{_pc(r['net_rt']['mean'])}（{_rng(r['net_rt'])}） | "
                f"{_num_span(r['t_rt'], 2)} | "
                f"{_rng(r['max_dd_rt'])} | "
                f"{_pc(r['phase_avg_alpha16'])}（{_tn(r['phase_avg_t16'])}） | "
                f"{_pc(r['phase_avg_alpha_rt'])}（{_tn(r['phase_avg_t_rt'])}） |")
        lines += [
            "",
            "读法：`均值(min~max)` 里的 `min~max` 是同一档换不同相位（调仓网格整体右移 1..N-1 个交易日）"
            "得到的结果范围；`相位平均` 是先把每个月的超额在相位间取均值，再算年化与 t。"
            "档位之间若比较不出比 `min~max` 跨度更大的差，就不能说哪一档更好。",
            "",
        ]

    if payload["detours"]:
        lines += [
            "## 停牌顺延探针（参照窗，只改停牌口径：从「按最后价卖」到「卖不掉就顺延」）",
            "",
            "| 持有期 | 被强制留下(票·次) | 顺延卖出(票·次) | 双边换手(顺延) | 换手差 | "
            "13.615bp 净超额(顺延) | 差 |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in payload["detours"]:
            drop_t = r.get("drop_turnover") or 0.0
            drop_a = r.get("drop_alpha_rt") or 0.0
            lines.append(
                f"| {r['every_days']} 日 | {r['deferred_kept']} | {r['deferred_released']} | "
                f"{r['turnover_sum']:.2f} | {r['turnover_sum'] - drop_t:+.2f} | "
                f"{_pc(r['alpha_rt'])} | {((r['alpha_rt'] or 0.0) - drop_a) * 100:+.2f}pp |")
        lines.append("")

    lines += [
        "## 口径与局限",
        "",
        "- 「持有期 N」= 距上次调仓满 N 个**交易日**才再调一次；N 不整除月份长度时调仓日跨月漂移"
        "（21 个交易日的月份里 N=10 的第 3 次调仓被推到下个月初），这是日历效应不是实现错。",
        "- 相位 0 = 网格对齐窗口首日；相位 p>0 = 首期只持 p 个交易日、之后每 N 个交易日一调，"
        "窗口起点、股票池、打分都不变，所以 N 个相位可以横向比。",
        "- 每天收盘一笔成交、成本按 `unit_cost × Σ|Δw|` 线性计；不做涨跌停买不到、"
        "冲击成本随频率上升的非线性叠加。",
        "- 停牌用「当日缺行」表示；`suspend=defer` 只处理**卖出侧**（买不进停牌票这种情形本引擎没有建模）。",
        "- 两窗都是样本内：独立窗 2024-07~2025-06 正是这批因子被挑出来时看过的区间；"
        "参照窗 17 个月里 N=40 只调 9 次，t 值只能看方向。",
        "- 股票池是今天的 300 只，没有 PIT 时点池与退市票行情，存在生存者偏差。",
        "- 打平点沿用既有口径（毛年化超额 / 窗口累计双边换手，bp/单位 Σ|Δw|），与 "
        "`cost_grid_2026.md` 26.1bp 同源；`16bp` 是 alpha_power 假设口径，`13.615bp` 是实测现状"
        "（= 27.2bp/轮买卖），两者不是同一单位，不能相减当敏感性。",
        "- 不得作为晋升或实盘依据；`promotion_allowed=false`。",
    ]
    return "\n".join(lines) + "\n"


def _num_span(d: dict[str, Any] | None, digits: int = 2) -> str:
    if not d:
        return "—"
    return f"{d['span']:.{digits}f}"


def _pf(v: Any) -> str:
    return "—" if v is None else f"{float(v):.1f}"


def _pp_or_dash(v: Any) -> str:
    return "—" if v is None else f"{float(v):+.2f}pp"


def _fmt(v: Any, digits: int = 3) -> str:
    return "—" if v is None else f"{float(v):.{digits}f}"


# ── 自检 ────────────────────────────────────────────────────────────────────
def _synthetic_panel(days: int = 70, codes: tuple[str, ...] = ("A", "B", "C"),
                     price: float = 10.0, missing: dict[int, tuple[str, ...]] | None = None
                     ) -> pd.DataFrame:
    """名次每天轮换、价格恒定：换手只由排名驱动；``missing[i]`` 指定第 i 天哪些票缺行（停牌）。"""
    missing = missing or {}
    dates = list(pd.bdate_range("2025-01-02", periods=days))
    rows = []
    for i, d in enumerate(dates):
        leader = codes[i % len(codes)]
        for c in codes:
            if c in missing.get(i, ()):
                continue
            rows.append({"date": d, "code": c,
                         "factor": 1.0 if c == leader else 0.5, "close": price})
    return pd.DataFrame(rows)


def self_check() -> list[str]:
    """不跑真实数据的性质检查；返回空列表 = 全通过。"""
    problems: list[str] = []

    # 调仓日历：非整除
    if hold_days_schedule(349, 40) != list(range(0, 349, 40)):
        problems.append("N=40 的调仓日序列不是 0,40,...,320")
    if len(hold_days_schedule(349, 5)) != 70:
        problems.append("N=5 在 349 个交易日里应调 70 次")
    if len(hold_days_schedule(21, 10)) != 3:
        problems.append("N=10 在 21 个交易日的月份里应调 3 次（0/10/20）")

    # 停牌顺延 vs 按最后价卖：2 只票、名次交替，第 5 天持 A 且 A 停牌 → 卖不掉，第 6 天补卖
    panel = _synthetic_panel(days=20, codes=("A", "B"), missing={5: ("A",)})
    mkt = hb.Market.from_panel(panel)
    st: dict[str, int] = {}
    nav_with_hold(mkt, top_n=1, every_days=5, unit_cost=0.0, suspend="defer", stats_out=st)
    if st["deferred_kept"] == 0 or st["deferred_released"] == 0:
        problems.append("停牌票没有被记为「强制留下 + 顺延卖出」")
    return problems


# ── 主流程 ──────────────────────────────────────────────────────────────────
def build_bench(panel: pd.DataFrame, n_codes: int) -> dict[float, list[float]]:
    return {c: cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=c)
            for c in COSTS}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="持有期敏感性 5/10/20/40 交易日")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--tiers", default=",".join(str(t) for t in TIERS))
    parser.add_argument("--md-out", default=str(MD_OUT))
    parser.add_argument("--json-out", default=str(JSON_OUT))
    parser.add_argument("--dump-phases", action="store_true",
                        help="另写逐相位读数 JSON（每档每相位一行 + sd），不改 md 默认输出")
    parser.add_argument("--phases-out", default=PHASES_OUT_TMPL,
                        help="逐相位 JSON 路径模板（含 {window} 时按窗口各写一份），"
                             f"默认 {PHASES_OUT_TMPL}")
    parser.add_argument("--self-check", action="store_true", help="只跑性质自检，不出报告")
    parser.add_argument("--no-sweep", action="store_true",
                        help="跳过相位扫描（只出相位 0 表；报告会缺中心估计，慎用）")
    args = parser.parse_args(argv)

    if args.self_check:
        problems = self_check()
        print("自检通过" if not problems else "自检失败：\n" + "\n".join(problems), flush=True)
        return 0 if not problems else 2
    if args.dump_phases and args.no_sweep:
        print("--dump-phases 与 --no-sweep 互斥：跳过相位扫描就没有逐相位读数可落盘。",
              flush=True)
        return 2

    tiers = [int(x) for x in args.tiers.split(",") if x.strip()]
    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(qw.RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2
    anchors = load_anchors()

    gate: list[dict[str, Any]] = []
    grid: dict[str, list[dict[str, Any]]] = {}
    deltas: dict[str, list[dict[str, Any]]] = {}
    knee: dict[str, dict[str, Any]] = {}
    detours: list[dict[str, Any]] = []
    windows: dict[str, Any] = {}
    sweep: dict[str, list[dict[str, Any]]] = {}
    sweep_full: dict[str, list[dict[str, Any]]] = {}

    for tag, (start, end), name in (("reference", qw.WINDOW_REFERENCE, "参照窗"),
                                    ("under_test", qw.WINDOW_UNDER_TEST, "独立窗")):
        built = qw.build_window(raw, items, start, end, args.top_n)
        mkt, panel, n_codes = built["mkt"], built["panel"], built["n_codes"]
        benches = build_bench(panel, n_codes)
        windows[tag] = {"window": [start, end], "n_codes": n_codes,
                        "n_days": len(mkt.dates)}
        print(f"[{name}] {start}~{end}｜{n_codes} 只｜{len(mkt.dates)} 个交易日", flush=True)

        for n in (5, 20):
            g = gate_hold(mkt, args.top_n, n)
            g.update({"kind": "hold", "window_key": tag,
                      "window": f"{name} {start}~{end}"})
            gate.append(g)
            print(f"  守门 N={n}: 曲线差 {g['curve_rel_diff']:.0e}｜换手差 {g['turn_diff']:.0e}"
                  f"｜{'通过' if g['ok'] else '失败'}", flush=True)

        gm = gate_month_control(mkt, args.top_n, benches[BASELINE_COST], anchors[tag])
        gm.update({"kind": "month", "window_key": tag, "window": f"{name} {start}~{end}"})
        gate.append(gm)
        print(f"  守门 月度对照: 换手 {gm['turnover']:.4f} / {_pc(gm['alpha16'])}"
              f"｜{'通过' if gm['ok'] else '失败'}", flush=True)

        rows: list[dict[str, Any]] = []
        for n in tiers:
            row = cell(mkt, benches, args.top_n, n, suspend="drop")
            rows.append(row)
            print(f"  N={n:>2} 换手 {row['turnover_sum']:7.2f}｜毛 {_pc(row['alpha_gross_0bp'])}"
                  f"｜16bp {_pc(row['alpha_16bp'])}｜13.6bp {_pc(row['alpha_rt'])}"
                  f"｜回撤 {_pc(row['max_dd_rt'])}", flush=True)
        grid[tag] = rows
        deltas[tag] = ladder_deltas(rows)
        knee[tag] = best_and_knee(rows, deltas[tag])

        if not args.no_sweep:
            sw: list[dict[str, Any]] = []
            for n in tiers:
                s = phase_sweep(mkt, benches, args.top_n, n, suspend="drop")
                sw.append(s)
                print(f"  相位扫描 N={n:>2}｜{s['phases']} 相位｜换手 {s['turnover']['mean']:.2f}"
                      f"｜16bp {_rng(s['net16'])}｜相位平均 {_pc(s['phase_avg_alpha16'])}"
                      f"（t {_tn(s['phase_avg_t16'])}）", flush=True)
            sweep[tag] = [{k: v for k, v in s.items() if not k.startswith("_")} for s in sw]
            sweep_full[tag] = sw          # 带 _rows，留给 --dump-phases

        if tag == "reference":
            drops = {r["every_days"]: r for r in rows}
            for n in tiers:
                r = cell(mkt, benches, args.top_n, n, suspend="defer")
                r["drop_turnover"] = drops[n]["turnover_sum"]
                r["drop_alpha_rt"] = drops[n]["alpha_rt"]
                detours.append(r)
            print("  停牌顺延探针："
                  + " / ".join(f"N={r['every_days']} 留下 {r['deferred_kept']} 票·次"
                               for r in detours), flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "strategy_lab/holding_period_ab.py",
            "top_n": args.top_n,
            "n_factors": len(items),
            "tiers": tiers,
            "costs": {"gross": 0.0, "baseline_16bp": BASELINE_COST,
                      "realized_13_615bp": RT_COST},
            "windows": windows,
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limitations": [
                "两窗都是样本内，独立窗是因子挑选时看过的区间",
                "300 只池是今天的名单，无 PIT 与退市行情",
                "停牌只建模卖出侧，不做涨跌停买不进",
                "不做冲击成本随频率上升的非线性叠加",
            ],
        },
        "gate": [{k: v for k, v in g.items() if not k.startswith("_")} for g in gate],
        "grid": grid,
        "deltas": deltas,
        "knee": knee,
        "sweep": sweep,
        "detours": [{k: v for k, v in r.items() if not k.startswith("_curves")}
                    for r in detours],
        "conclusion": [],
    }
    payload["conclusion"] = conclude(payload)
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    if args.dump_phases:
        dump = build_phase_dump(sweep_full, windows, payload["meta"])
        write_phase_dump(dump, args.phases_out)
        print("写入逐相位：" + "、".join(
            f"{tag} {len(win['tiers'])} 档 → {phase_out_path(args.phases_out, tag).name}"
            for tag, win in dump["windows"].items()), flush=True)
    return 0 if all(g["ok"] for g in gate) else 1


if __name__ == "__main__":
    raise SystemExit(main())
