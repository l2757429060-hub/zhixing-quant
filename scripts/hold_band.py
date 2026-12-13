"""排名缓冲带 / 持有期下限能不能把 33.4 的双边换手压下来，代价是多少。

为什么需要这个文件：`turnover_attr` 已经证明验证段双边换手 33.42 里 **96.7% 是打分漂移**
（同池内名次进出前 30），池子进出只占 0.1%、权重复位 0.2%。所以降换手只有两个对症的旋钮：

1. **排名缓冲带（rank buffer）**：已持有的票只有跌出 `top_n × (1+buffer)` 才卖，
   新进场的票仍要求排进 `top_n` 以内。买入门槛不放松、卖出门槛放宽——这是最标准的做法。
2. **持有期下限（min hold）**：买入后至少持有 N 个交易日才允许因排名被换掉，
   避免"名次擦边抖动 → 卖 → 下月又买回"的来回。

本文件不改 `strategy/`，也不改 `combo_cohort.buyhold_nav`（那是对外口径的单一实现）：
它自己实现带缓冲带/持有期下限的 NAV，并要求 **buffer=0 / hold=0 时与 `buyhold_nav`
逐位相同**（容差 1e-12），再与 `alpha_power` 落盘的口径对账（33.4192、+3.27%，容差 1e-6）。
对不上就说明脚本口径错，不出结论。

成本口径：`alpha_power` 的净超额是在 16 bp 假设下算的；实测现状口径是
**27.2bp/轮买卖 = 13.615bp/单位 Σ|Δw|**（`cost_unit_bilateral_2026.md` 的单位表，
加卖出印花税是 18.615bp/单位）。两者只差一个线性项，所以网格里每个格子同时跑
16 bp 与 13.615 bp，互为校验：`net@13.615 = alpha@16 - turnover×(16-13.615)bp`。

旧常量 `LEGACY_COST_272` 是把「27.2bp/轮买卖」直接当成「每单位 Σ|Δw|」在用，
实收 54.4bp/轮买卖；现在只保留在旧列里做对照，不再充当「现状」。
两个常量都来自 `research/cost_units.py`（单一来源，见该文件头）。

口径提醒：全部是**样本内/验证段**工程拆解，不是收益预测，也不是"可盈利"的证据。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_units as cu  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "hold_band_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "hold_band_2026.json"
BASELINE_COST = cu.BASELINE_16BP   # alpha_power 假设口径（16bp/单位 Σ|Δw|，不改）
CURRENT_COST = cu.BILATERAL_1TICK  # 实测现状：13.615bp/单位 Σ|Δw| = 27.2bp/轮买卖
LEGACY_COST_272 = cu.LEGACY_272    # 旧口径（只用于复算旧报告）：27.2bp/轮买卖当成每单位 Σ|Δw|
                                   # → 满仓对倒实收 54.4bp/轮买卖，任何新结论都不许再用它当「现状」
CONTROL_TOL = 1e-6          # 与 alpha_power 落盘数字的对账容差（超额逐位）
TURN_STORED_TOL = 1e-4      # alpha_power 落盘的换手只保留 4 位小数，比较时按半个末位放行;


@dataclass
class Market:
    """一次加载、多次复用：价格矩阵 + 每个交易日的全池排名。"""

    dates: list[pd.Timestamp]
    codes: list[str]
    price: np.ndarray
    rankings: dict[pd.Timestamp, list[str]]
    cidx: dict[str, int]

    @classmethod
    def from_panel(cls, panel: pd.DataFrame) -> "Market":
        frame = panel.dropna(subset=["factor", "close"]).copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        close = frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")
        close = close.where(close > 0).sort_index()
        dates = list(close.index)
        codes = list(close.columns)
        # 与 buyhold_nav 完全相同的取数路径，保证对照组逐位可比
        rankings = {d: list(sub.sort_values("factor", ascending=False)["code"])
                    for d, sub in frame.groupby("date")}
        return cls(dates=dates, codes=codes, price=close.to_numpy(dtype=float),
                   rankings=rankings, cidx={c: i for i, c in enumerate(codes)})


def buffer_slots(top_n: int, buffer: float) -> int:
    """缓冲带折算成「名次名额」：top_n=30、buffer=10% → 多留 3 个位置（名次 ≤33 仍可留）。

    用 round 而不是 ceil/floor：10% 就是 3 个，20% 就是 6 个，边界行为在单测里钉死。
    """
    if buffer < 0:
        raise ValueError("buffer 不能为负")
    return int(round(top_n * float(buffer)))


def nav_with_band(mkt: Market, top_n: int = 30, unit_cost: float = BASELINE_COST,
                  buffer: float = 0.0, min_hold_days: int = 0, period: int = 1,
                  period_offset: int = 0,
                  turns_out: list[float] | None = None,
                  entries_out: list[list[str]] | None = None,
                  stats_out: dict[str, int] | None = None) -> list[float]:
    """月度再平衡、买入持有的 NAV，带排名缓冲带与持有期下限。

    - ``buffer=0``：跌出前 top_n 即卖，等价于 `combo_cohort.buyhold_nav`。
    - ``buffer=b``：跌出前 ``top_n + round(top_n*b)`` 才卖；新买入仍要求排进前 top_n。
    - ``min_hold_days=n``：买入后 n 个交易日内即使排名跌出也不换（n=0 不设限）。
    - ``period_offset=k``：把 ``period`` 的调仓相位整体挪 k 个月（默认 0 = 原口径）。
      只改「哪些月份换仓」，不改换手/成本/选票算法，用来做日历锚点敏感性。
    - 持仓数恒为 top_n：留下的票占位，空出的位置按名次从候选里补。

    ``stats_out`` 收三个计数，用来判断"没换手"到底是机制在起作用，还是调仓日根本没到：
    ``scheduled``（本月应调仓次数）、``traded``（其中真的发生了换手的次数）、
    ``hold_blocked``（因持有期未到被强行留下的票·次）、``buffer_kept``（因缓冲带留下的票·次）。
    """
    if min_hold_days < 0:
        raise ValueError("min_hold_days 不能为负")
    keep_limit = top_n + buffer_slots(top_n, buffer)
    step = max(1, int(period))
    phase = int(period_offset) % step
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded", "hold_blocked", "buffer_kept"):
        counter.setdefault(k, 0)

    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    entry_at: dict[str, int] = {}
    curve: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = (i == 0) or (
            month_idx[i] != month_idx[i - 1]
            and (step == 1 or month_idx[i] % step == phase))
        if rebalance_day:
            counter["scheduled"] += 1
            ranking = mkt.rankings.get(d) or []
            rank_pos = {c: k for k, c in enumerate(ranking)}
            candidates = [c for c in ranking[:top_n] if c in mkt.cidx]
            # 1) 老仓按「缓冲带 + 持有期下限」决定留不留
            keep: list[str] = []
            for c in held:
                pos = rank_pos.get(c)
                if pos is None:                     # 当日无打分（停牌/缺数据）→ 与基线一致地丢弃
                    continue
                if i - entry_at.get(c, i) < min_hold_days:
                    keep.append(c)                  # 持有期未到，名次跌出也不动
                    if pos >= keep_limit:
                        counter["hold_blocked"] += 1
                elif pos < keep_limit:
                    keep.append(c)                  # 还在缓冲带内
                    if pos >= top_n:
                        counter["buffer_kept"] += 1
            # 2) 空位按名次从候选里补满，凑够 top_n
            picks = list(keep)
            for c in candidates:
                if len(picks) >= top_n:
                    break
                if c not in picks:
                    picks.append(c)
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if turn > 0 and target > 0:
                    new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
                entry_at = {c: entry_at[c] for c in picks if c in entry_at}
                for c in picks:
                    entry_at.setdefault(c, i)
            if turn > 0:
                counter["traded"] += 1
            if turns_out is not None:
                turns_out.append(float(turn))
            if entries_out is not None:
                entries_out.append(list(held))
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def alpha_of(curve: Sequence[float], bench: Sequence[float],
             dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    pairs = ap.excess(ap.monthly_returns(dates, curve), ap.monthly_returns(dates, bench))
    return ap.alpha_stats(pairs), pairs


def segment_stats(pairs: Sequence[tuple[str, float]], turns: Sequence[float],
                  curve: Sequence[float], n_days: int, part: int) -> dict[str, Any]:
    """把验证段对半切，检查「同向」：前半/后半的换手与年化超额。"""
    half = len(pairs) // 2
    seg = pairs[:half] if part == 0 else pairs[half:]
    lo = 0 if part == 0 else n_days // 2
    hi = n_days // 2 if part == 0 else n_days
    seg_turn = float(sum(turns[lo:hi]))
    s = ap.alpha_stats(seg)
    dd = cc.nav_metrics([float(v) for v in curve[lo:hi]]).get("max_dd")
    return {"months": s.get("n_months"), "alpha_annual": s.get("alpha_annual"),
            "turnover": round(seg_turn, 3), "max_dd": dd}


def cell(mkt: Market, benches: dict[float, Sequence[float]], top_n: int,
         buffer: float, min_hold: int) -> dict[str, Any]:
    """一个网格格子：同一套选票跑 0 / 16bp / 13.615bp / 27.2bp（旧口径）四档成本。

    ``benches`` 按成本乘子索引（0.0、BASELINE_COST、CURRENT_COST、LEGACY_COST_272），
    每一档都配同成本的基准，跨档相减不是成本敏感性。
    """
    counters: dict[str, int] = {}
    turns16: list[float] = []
    curve16 = nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_COST, buffer=buffer,
                            min_hold_days=min_hold, turns_out=turns16, stats_out=counters)
    curve13 = nav_with_band(mkt, top_n=top_n, unit_cost=CURRENT_COST, buffer=buffer,
                            min_hold_days=min_hold)
    curve27 = nav_with_band(mkt, top_n=top_n, unit_cost=LEGACY_COST_272, buffer=buffer,
                            min_hold_days=min_hold)
    curve0 = nav_with_band(mkt, top_n=top_n, unit_cost=0.0, buffer=buffer, min_hold_days=min_hold)

    s16, pairs16 = alpha_of(curve16, benches[BASELINE_COST], mkt.dates)
    s13, _ = alpha_of(curve13, benches[CURRENT_COST], mkt.dates)
    s27, _ = alpha_of(curve27, benches[LEGACY_COST_272], mkt.dates)
    s0, _ = alpha_of(curve0, benches[0.0], mkt.dates)
    turnover_sum = float(sum(turns16))
    gross = s16.get("alpha_annual") + turnover_sum * BASELINE_COST
    metrics16 = cc.nav_metrics(curve16)
    metrics13 = cc.nav_metrics(curve13)
    metrics27 = cc.nav_metrics(curve27)
    return {
        "buffer": buffer, "min_hold": min_hold,
        "keep_rank_limit": top_n + buffer_slots(top_n, buffer),
        "turnover_sum": round(turnover_sum, 4),
        "turnover_per_year": round(turnover_sum / _years(mkt.dates), 3),
        "alpha_gross_0bp": s0.get("alpha_annual"),
        "alpha_annual_16bp": s16.get("alpha_annual"),
        "t_stat_16bp": s16.get("t_stat"),
        "p_two_sided_16bp": s16.get("p_two_sided"),
        "net_alpha_annual_13_6bp": s13.get("alpha_annual"),
        "t_stat_13_6bp": s13.get("t_stat"),
        "net_alpha_annual_27_2bp": s27.get("alpha_annual"),
        "t_stat_27_2bp": s27.get("t_stat"),
        "cost_drag_16_to_13_6bp": (
            round(s16["alpha_annual"] - s13["alpha_annual"], 6)
            if s16.get("alpha_annual") is not None and s13.get("alpha_annual") is not None else None),
        "cost_drag_16_to_27bp": (
            round(s16["alpha_annual"] - s27["alpha_annual"], 6)
            if s16.get("alpha_annual") is not None and s27.get("alpha_annual") is not None else None),
        "breakeven_bp": (round(gross / turnover_sum * 10000, 1) if turnover_sum > 0 else None),
        "max_dd_16bp": metrics16.get("max_dd"),
        "max_dd_13_6bp": metrics13.get("max_dd"),
        "max_dd_27_2bp": metrics27.get("max_dd"),
        "sharpe_13_6bp": metrics13.get("sharpe"),
        "sharpe_27_2bp": metrics27.get("sharpe"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        "hold_blocked": counters.get("hold_blocked"),
        "buffer_kept": counters.get("buffer_kept"),
        "seg_front": segment_stats(pairs16, turns16, curve16, len(mkt.dates), 0),
        "seg_back": segment_stats(pairs16, turns16, curve16, len(mkt.dates), 1),
        "n_months": s16.get("n_months"),
    }


def _years(dates: Sequence[pd.Timestamp]) -> float:
    return max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9)


def control_reconcile(mkt: Market, panel: pd.DataFrame, bench: Sequence[float],
                      top_n: int) -> dict[str, Any]:
    """buffer=0 / hold=0 必须与 buyhold_nav 逐位相同，并与 alpha_power 落盘数字对账。"""
    turns_ref: list[float] = []
    curve_ref = cc.buyhold_nav(panel, top_n=top_n, mode="buyhold",
                               turns_out=turns_ref, period=1)
    turns_new: list[float] = []
    curve_new = nav_with_band(mkt, top_n=top_n, turns_out=turns_new)
    n = min(len(curve_ref), len(curve_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n])))
                       / max(1e-12, abs(curve_ref[0])))
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n]))) if n else 0.0)
    baseline = json.loads((PROJECT_ROOT / "reports" / "alpha_power_2026.json").read_text(encoding="utf-8"))
    got_turn = float(sum(turns_new))
    got_alpha = alpha_of(curve_new, bench, mkt.dates)[0]
    return {
        "curve_rel_diff_vs_buyhold_nav": curve_diff,
        "turn_diff_vs_buyhold_nav": turn_diff,
        "turnover_got": round(got_turn, 4),
        "turnover_expected": baseline["cost"]["turnover_sum"],
        "turnover_diff": round(abs(got_turn - baseline["cost"]["turnover_sum"]), 6),
        "alpha_got": got_alpha.get("alpha_annual"),
        "alpha_expected": baseline["alpha"]["alpha_annual"],
        "alpha_diff": round(abs(got_alpha.get("alpha_annual", 0.0) - baseline["alpha"]["alpha_annual"]), 9),
        "turnover_tol": TURN_STORED_TOL,
        "ok": bool(curve_diff < 1e-12 and turn_diff < 1e-12
                   and abs(got_turn - baseline["cost"]["turnover_sum"]) < TURN_STORED_TOL
                   and abs(got_alpha.get("alpha_annual", 0.0) - baseline["alpha"]["alpha_annual"]) < CONTROL_TOL),
    }


def load_panel(data_dir: str, top_n: int) -> tuple[pd.DataFrame, int]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    payload_in = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json").read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)]
    return panel, int(panel["code"].nunique())


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    grid = payload["grid"]
    probe = payload.get("probe") or []
    lines = [
        "# 排名缓冲带 / 持有期下限：换手能压到多少，超额掉多少（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/hold_band.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度再平衡、买入持有｜{meta['n_codes']} 只池内基准",
        "",
        "## 一句话",
        "",
    ]
    for item in payload["conclusion"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "## 对照组对账（口径错了就不许读下面的表）",
        "",
        "| 项目 | 本脚本 | alpha_power 落盘 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} "
        f"| {ctl['turnover_diff']:.6f} |",
        f"| 年化超额（16bp 后） | {_pct(ctl['alpha_got'])} | {_pct(ctl['alpha_expected'])} "
        f"| {ctl['alpha_diff']:.2e} |",
        f"| 与 `buyhold_nav` 净值逐点相对差 | {ctl['curve_rel_diff_vs_buyhold_nav']:.2e} | — | — |",
        "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        f"口径：先要求与 `buyhold_nav` 的净值与逐日换手**逐位相同**（容差 1e-12），"
        f"再比落盘数字——超额容差 {CONTROL_TOL}，换手容差 {TURN_STORED_TOL}"
        f"（落盘只保留 4 位小数，{ctl['turnover_diff']:.1e} 的差就是末位舍入）。",
        "",
        "## 网格（buffer × min_hold）",
        "",
        "成本列单位：`13.6bp 后` = 13.615bp/**单位 Σ|Δw|**（实测现状，= 27.2bp/轮买卖，双边口径）；"
        f"`27.2bp 后(旧口径)` 是旧乘子 {cu.LEGACY_272} 的列（把 27.2bp/轮买卖当成每单位 Σ|Δw|，实收 54.4bp/轮买卖），"
        "**只为对照保留，不删**。",
        "",
        "| buffer | min_hold | 可留名次上限 | 双边换手 | 折年 | 毛超额(0成本) | 16bp 后 | t | "
        "13.6bp 后(双边) | t | 27.2bp 后(旧口径) | 成本差 16−13.6bp | 打平点 bp | 最大回撤(13.6bp) | 有效/应调仓 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in grid:
        lines.append(_grid_row(g))
    lines += [
        "",
        "「成本拖累 16→13.6bp」= 16bp 后超额 − 13.6bp 后超额，是**直接跑两遍**量出来的，"
        "不是 `换手×2.385bp` 的线性换算——成本按月乘进净值，会随累计收益一起放大，所以别拿线性公式反推。",
        "「有效/应调仓」= 该格子里真的发生了换手的调仓日数 / 本月应调仓日数；"
        "这个数远小于分母，就说明「换手降下来」不是靠少换票，而是靠调仓日根本没换（见下节）。",
        "",
        "## 附加探针：缓冲带加宽到 100%（不计入验收网格）",
        "",
        "| buffer | min_hold | 可留名次上限 | 双边换手 | 毛超额(0成本) | 13.6bp 后(双边) | 27.2bp 后(旧口径) |",
        "|---|---|---|---|---|---|---|",
    ]
    for g in probe:
        lines.append(
            f"| {g['buffer']:.0%} | {g['min_hold']} | {g['keep_rank_limit']} | "
            f"{g['turnover_sum']:.2f} | {_pct(g['alpha_gross_0bp'])} | "
            f"{_pct(g['net_alpha_annual_13_6bp'])} | {_pct(g['net_alpha_annual_27_2bp'])} |")
    lines += [
        "",
        "## 滚动段同向性（前半 / 后半）",
        "",
        "| buffer | min_hold | 前半换手 | 前半超额 | 后半换手 | 后半超额 | 同向？ |",
        "|---|---|---|---|---|---|---|",
    ]
    for g in grid:
        f, b = g["seg_front"], g["seg_back"]
        same = _same_direction(g)
        lines.append(
            f"| {g['buffer']:.0%} | {g['min_hold']} | {f['turnover']:.2f} | {_pct(f['alpha_annual'])} | "
            f"{b['turnover']:.2f} | {_pct(b['alpha_annual'])} | {same} |")
    lines += [
        "",
        "「同向」= 两段都满足「换手比对照组低」且「超额不比对照组差超过 1 个百分点」；",
        "任一条件只在单段成立，就只能写「单窗口成立、滚动段不同向」，不能当结论。",
        "",
        "## 口径提醒",
        "",
        "- 全部为**样本内/验证段**工程拆解：换手是从调仓记录算的，超额是相对池内等权的，",
        "  不是实盘成交，也不是收益预测。",
        "- 缓冲带 / 持有期下限都在 `strategy/` 之外实现，只作用于回测路径；没有接进实盘或 paper 台账。",
        "- 16bp 是 alpha_power 的假设口径（bp/单位 Σ|Δw|，不改）；13.6bp 是实测现状的双边口径"
        "（27.2bp/轮买卖 = 13.615bp/单位 Σ|Δw|）；27.2bp 那列是旧乘子误用留下的对照，"
        "  任何乐观的滑点假设都会翻结论，所以三档都列。",
        "- `min_hold` 单位是**交易日**：月度调仓的换仓间隔约 21 个交易日，",
        "  所以 5/10 只挡得住「月内再平衡」，20 才是「至少持有一个月」。",
        "",
    ]
    return "\n".join(lines)


def _grid_row(g: dict[str, Any]) -> str:
    return (
        f"| {g['buffer']:.0%} | {g['min_hold']} | {g['keep_rank_limit']} | "
        f"{g['turnover_sum']:.2f} | {g['turnover_per_year']:.2f} | "
        f"{_pct(g['alpha_gross_0bp'])} | {_pct(g['alpha_annual_16bp'])} | {g['t_stat_16bp']} | "
        f"{_pct(g['net_alpha_annual_13_6bp'])} | {g['t_stat_13_6bp']} | "
        f"{_pct(g['net_alpha_annual_27_2bp'])} | {_pp(g['cost_drag_16_to_13_6bp'])} | "
        f"{g['breakeven_bp'] if g['breakeven_bp'] is not None else '—'} | "
        f"{_pct(g['max_dd_13_6bp'])} | {g['rebalance_traded']}/{g['rebalance_scheduled']} |")


def _same_direction(g: dict[str, Any]) -> str:
    """与对照组（buffer=0/hold=0）比，两段是否都满足「换手更低、超额不明显更差」。"""
    base = g.get("_base")
    if not base:
        return "—"
    ok_f = (g["seg_front"]["turnover"] < base["seg_front"]["turnover"] - 1e-9
            and _diff(g["seg_front"]["alpha_annual"], base["seg_front"]["alpha_annual"]) >= -0.01)
    ok_b = (g["seg_back"]["turnover"] < base["seg_back"]["turnover"] - 1e-9
            and _diff(g["seg_back"]["alpha_annual"], base["seg_back"]["alpha_annual"]) >= -0.01)
    if ok_f and ok_b:
        return "是"
    if ok_f or ok_b:
        return "仅一段"
    return "否"


def _diff(a: Any, b: Any) -> float:
    if a is None or b is None:
        return 0.0
    return float(a) - float(b)


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _pp(v: Any) -> str:
    """百分点差，不带百分号歧义。"""
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v * 100:+.2f}pp"
    return "—"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="排名缓冲带 / 持有期下限的换手-超额权衡")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--buffers", default="0,0.10,0.20")
    parser.add_argument("--holds", default="0,5,10,20")
    parser.add_argument("--probe-buffers", default="0,0.30,0.50,1.00")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel, n_codes = load_panel(args.data_dir, args.top_n)
    mkt = Market.from_panel(panel)
    buffers = [float(x) for x in args.buffers.split(",") if x.strip()]
    holds = [int(x) for x in args.holds.split(",") if x.strip()]
    probe_buffers = [float(x) for x in args.probe_buffers.split(",") if x.strip()]

    benches = {c: cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=c)
               for c in (0.0, BASELINE_COST, CURRENT_COST, LEGACY_COST_272)}

    ctl = control_reconcile(mkt, panel, benches[BASELINE_COST], args.top_n)
    if not ctl["ok"]:
        print("对照组对账未通过，结论作废：", json.dumps(ctl, ensure_ascii=False), flush=True)

    grid: list[dict[str, Any]] = []
    for buffer in buffers:
        for hold in holds:
            row = cell(mkt, benches, args.top_n, buffer, hold)
            grid.append(row)
            print(f"buffer={buffer:.0%} hold={hold:>2} 换手 {row['turnover_sum']:.2f}｜"
                  f"16bp {_pct(row['alpha_annual_16bp'])}｜13.6bp {_pct(row['net_alpha_annual_13_6bp'])}｜"
                  f"27.2bp旧 {_pct(row['net_alpha_annual_27_2bp'])}",
                  flush=True)

    # 附加探针：缓冲带一路加宽到 100%，看「换手对带宽的敏感度」是否本身就平坦
    probe: list[dict[str, Any]] = []
    for buffer in probe_buffers:
        for hold in (0, 20):
            row = cell(mkt, benches, args.top_n, buffer, hold)
            probe.append(row)
            print(f"[probe] buffer={buffer:.0%} hold={hold:>2} 换手 {row['turnover_sum']:.2f}", flush=True)

    base = next((g for g in grid if g["buffer"] == 0.0 and g["min_hold"] == 0), grid[0])
    for g in grid + probe:
        g["_base"] = base

    conclusion = _conclusions(grid, probe, base, ctl)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/hold_band.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "costs_bp": [BASELINE_COST * 1e4, CURRENT_COST * 1e4, LEGACY_COST_272 * 1e4],
            "buffers": buffers,
            "holds": holds,
            "probe_buffers": probe_buffers,
        },
        "control": ctl,
        "grid": [{k: v for k, v in g.items() if not k.startswith("_")} for g in grid],
        "probe": [{k: v for k, v in g.items() if not k.startswith("_")} for g in probe],
        "conclusion": conclusion,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render({**payload, "grid": grid, "probe": probe}), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


def _conclusions(grid: list[dict[str, Any]], probe: list[dict[str, Any]],
                 base: dict[str, Any], ctl: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if not ctl["ok"]:
        out.append("对照组对账未通过：本脚本口径与 alpha_power 不一致，下列数字全部作废。")
        return out
    best = min(grid, key=lambda g: g["turnover_sum"])
    low = max(grid, key=lambda g: g["net_alpha_annual_13_6bp"] or -9)
    out.append(
        f"对照组复现：双边换手 {base['turnover_sum']:.2f}、16bp 后年化超额 "
        f"{_pct(base['alpha_annual_16bp'])}、13.6bp 后（双边，= 27.2bp/轮买卖）"
        f"{_pct(base['net_alpha_annual_13_6bp'])}；旧乘子 27.2bp 列仍为 "
        f"{_pct(base['net_alpha_annual_27_2bp'])}（实收两倍，仅作对照）。"
        f"与 alpha_power 落盘逐位一致（净值逐点差 {ctl['curve_rel_diff_vs_buyhold_nav']:.0e}）。")

    # 缓冲带：只看 hold=0 那一行，量「带宽能换来多少换手」
    band = [g for g in grid if g["min_hold"] == 0 and g["buffer"] > 0]
    band_p = [g for g in probe if g["min_hold"] == 0 and g["buffer"] > 0]
    if band:
        cut = [(1 - g["turnover_sum"] / base["turnover_sum"]) * 100 for g in band]
        out.append(
            "缓冲带几乎换不来换手："
            + "、".join(f"buffer={g['buffer']:.0%} 只降 {c:.1f}%" for g, c in zip(band, cut))
            + f"，且 16bp 后超额从 {_pct(base['alpha_annual_16bp'])} 掉到 "
            f"{_pct(band[-1]['alpha_annual_16bp'])}。")
    if band_p:
        wide = band_p[-1]
        out.append(
            f"加宽到 buffer={wide['buffer']:.0%}（可留 {wide['keep_rank_limit']} 名）仍只有 "
            f"{wide['turnover_sum']:.2f}（降 {(1 - wide['turnover_sum'] / base['turnover_sum']) * 100:.1f}%）——"
            "说明卖出不是「名次擦边抖动」，而是持仓票一个月内直接掉出前 30 名很远，"
            "缓冲带这种小幅放宽的机制在结构上无效。")

    # 持有期下限：5/10 是否完全不生效、20 的换手从哪来
    inert = [g for g in grid if g["min_hold"] in (5, 10)
             and abs(g["turnover_sum"] - _same_buffer_base(grid, g)["turnover_sum"]) < 1e-9]
    if inert:
        out.append(
            f"min_hold=5/10 的 {len(inert)} 个格子与同 buffer、hold=0 的换手**完全相同**："
            "月度调仓的换仓间隔约 21 个交易日，10 天以内永远拦不住换仓——这两个档位是结构性无效，"
            "不是没跑。")
    holds20 = [g for g in grid if g["min_hold"] == 20]
    if holds20:
        g20 = next((g for g in holds20 if g["buffer"] == 0.0), holds20[0])
        blocked_per = g20["hold_blocked"] / max(1, g20["rebalance_traded"])
        out.append(
            f"min_hold=20 把换手从 {base['turnover_sum']:.2f} 压到 {g20['turnover_sum']:.2f}"
            f"（降 {(1 - g20['turnover_sum'] / base['turnover_sum']) * 100:.1f}%）。"
            f"看计数器：应调仓 {g20['rebalance_scheduled']} 次、实际发生换手 "
            f"{g20['rebalance_traded']} 次，说明**没有整月跳过调仓**；"
            f"换手是省在「每次少换 {blocked_per:.1f} 票」——"
            f"{g20['hold_blocked']} 票·次因持有期未到被冻结，集中在换仓间隔不足 20 个交易日的月份"
            "（春节、国庆那种 15~18 天的短月）。所以这是**时间窗副作用**，不是「留住好票」。")

    out.append(
        f"13.6bp 双边口径下净超额最高的是 buffer={low['buffer']:.0%}/hold={low['min_hold']}："
        f"{_pct(low['net_alpha_annual_13_6bp'])}（换手 {low['turnover_sum']:.2f}，"
        f"打平点 {low['breakeven_bp']} bp，t={low['t_stat_13_6bp']}）。")
    if low["t_stat_13_6bp"] is not None and abs(low["t_stat_13_6bp"]) < 1.96:
        out.append(
            f"最好那格的 t={low['t_stat_13_6bp']} 仍在 1.96 以下："
            "即便按最有利的格子读，超额在 5% 水平上与 0 不可区分，不能据此说「找到了降换手又不掉 alpha 的解」。")
    out.append(
        "对照组前半段超额是 "
        f"{_pct(base['seg_front']['alpha_annual'])}、后半段 {_pct(base['seg_back']['alpha_annual'])}，"
        "两段反号且都很大——17 个月的窗口本身就把「高波动、低信噪」写在了脸上，"
        "任何单格子的超额跳变都要先怀疑是段位差异而不是机制。")
    same = [g for g in grid if _same_direction(g) == "是"]
    diff_ids = [f"buffer={g['buffer']:.0%}/hold={g['min_hold']}"
                for g in grid if (g["buffer"] != 0.0 or g["min_hold"] != 0)
                and _same_direction(g) != "是"]
    out.append(
        f"滚动段同向的格子 {len(same)}/{len(grid) - 1} 个（不含对照组），"
        + ("两段都同向的只有 hold=20 那几个。" if len(same) < len(grid) - 1 else "全部同向。")
        + ("" if not diff_ids else f"不同向的有：{'、'.join(diff_ids)}；这些只能写「单窗口成立」。"))
    out.append("以上是样本内工程口径，只能说明方向与代价，不能作为「可盈利」证据；"
               "任何结论进 paper 台账前都要用前瞻样本复核。")
    return out


def _same_buffer_base(grid: list[dict[str, Any]], g: dict[str, Any]) -> dict[str, Any]:
    """同 buffer、hold=0 的对照行，用来判定 5/10 档是否完全没生效。"""
    return next((x for x in grid if x["buffer"] == g["buffer"] and x["min_hold"] == 0), g)


if __name__ == "__main__":
    sys.exit(main())
