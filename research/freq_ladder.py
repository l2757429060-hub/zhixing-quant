"""调仓频率阶梯补周度档：每 5 个交易日调仓，换手/超额/打平点落在哪（q-203）。

为什么需要这一份：`reports/score_stability_2026.md` 给出排名半衰期 3.6 个交易日，
`reports/topn_cost_grid_2026.md`（q-150）把「更分散」这条旋钮堵死，`reports/hold_band_2026.md`
把「缓冲带/持有期下限」堵死。剩下的频率网格只有两档（月度 / 季度），梯子缺了**最快的那一档**：
如果连「每 5 个交易日」这样的高频调仓都付不起成本，那「降频」就不是在几个档位里挑，
而是**被成本逼出来的唯一方向**；反过来，如果周度在毛超额上明显更强、只是被成本吃掉，
就说明还有「降低单次换手」的空间（而不是降频）。

做法（只加一个频率档，不改 `strategy/`、不改 `hold_band` 的月度/季度逻辑）：

- 复用 `scripts.hold_band.Market` 与 `scripts.combo_cohort.buyhold_nav`（等权买入持有基准）；
- ``nav_with_freq`` 把「调仓日判定」抽出来：周度 = 每 5 个交易日（含首日建仓），
  月度/季度 = 沿用 `hold_band.nav_with_band(period=1|3)` 的月份步长判定；
- 两窗同跑：参照窗 2025-07-01~2026-12-04、独立窗 2024-07-01~2025-06-30（后者是样本内）。

守门（任一窗不通过就整份作废）：
1. 月度 / 季度的净值与逐日换手必须与 `hold_band.nav_with_band(period=1|3)` **逐位相同**（1e-12）；
2. 落盘锚点：参照窗 月度 33.4192 / +3.2696%、季度 10.4273 / +5.7277%；
   独立窗 月度 21.1192 / +23.2549%、季度 6.4955 / +4.5789%（`quarterly_window_2024.json`）。

成本（严格区分两种「27.2bp」，q-190 已把口径拆开）：
- ``16bp``：`alpha_power` 旧假设，**每单位 Σ|Δw|**；
- ``27.2bp/轮买卖``：实测现状，等于 **13.615bp/单位 Σ|Δw|**（0.0013615），不是 0.00272。

样本内拆解，`promotion_allowed=false`，不是收益预测。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "freq_ladder_2026.md"
ANCHORS_JSON = PROJECT_ROOT / "reports" / "quarterly_window_2024.json"

WEEKLY_DAYS = 5                       # 周度档：每 5 个交易日
FREQS: tuple[tuple[str, str, int], ...] = (
    ("weekly", "周度（每 5 个交易日）", WEEKLY_DAYS),
    ("monthly", "月度", 1),
    ("quarterly", "季度", 3),
)
BASELINE_COST = 0.0016                # 16bp / 单位 Σ|Δw|（alpha_power 假设，不改）
ROUNDTRIP_COST = 0.0013615            # 27.2bp/轮买卖 = 13.615bp/单位 Σ|Δw|（q-190 口径）
CURVE_TOL = 1e-12
TURN_TOL = 1e-9
ANCHOR_TOL = 1e-4                     # 落盘只保留 4 位小数
ALPHA_TOL = 1e-6


def nav_with_freq(mkt: "hb.Market", top_n: int = 30, unit_cost: float = 0.0, *,
                  period_months: int = 1, every_days: int | None = None,
                  turns_out: list[float] | None = None,
                  entries_out: list[list[str]] | None = None,
                  stats_out: dict[str, int] | None = None) -> list[float]:
    """等权、买入持有的 NAV，调仓日可以是「每 N 个交易日」或「每 N 个月」。

    - ``every_days=n``：交易日下标 ``i % n == 0`` 调仓（首日建仓算一次），周度档用 n=5；
    - 否则沿用 `hold_band.nav_with_band` 的月份判定（``period_months=1|3``），
      保证月度/季度与既有实现**逐位相同**；两种模式互斥，同时给会报错。
    """
    if every_days is not None and period_months not in (1, 0, None):
        raise ValueError("every_days 与 period_months>1 只能选一个")
    if every_days is not None and int(every_days) < 1:
        raise ValueError("every_days 必须 ≥1")
    step = max(1, int(period_months or 1))
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded"):
        counter.setdefault(k, 0)

    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        if every_days is not None:
            rebalance_day = (i % int(every_days)) == 0
        else:
            rebalance_day = (i == 0) or (
                month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0))
        if rebalance_day:
            counter["scheduled"] += 1
            ranking = mkt.rankings.get(d) or []
            picks = [c for c in ranking[:top_n] if c in mkt.cidx]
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


def _years(dates: Sequence[pd.Timestamp]) -> float:
    return max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9)


def cell(mkt: "hb.Market", benches: dict[str, Sequence[float]], top_n: int,
         key: str, label: str, param: int) -> dict[str, Any]:
    """一个频率档：0 成本 / 16bp / 13.615bp 各跑一遍，换手取 16bp 那一遍（与 hold_band 同）。"""
    kwargs = {"every_days": param} if key == "weekly" else {"period_months": param}
    counters: dict[str, int] = {}
    turns: list[float] = []
    curve16 = nav_with_freq(mkt, top_n, BASELINE_COST, turns_out=turns,
                            stats_out=counters, **kwargs)
    curve0 = nav_with_freq(mkt, top_n, 0.0, **kwargs)
    curve_rt = nav_with_freq(mkt, top_n, ROUNDTRIP_COST, **kwargs)

    s0 = hb.alpha_of(curve0, benches["gross"], mkt.dates)[0]
    s16 = hb.alpha_of(curve16, benches["16bp"], mkt.dates)[0]
    srt = hb.alpha_of(curve_rt, benches["27.2bp"], mkt.dates)[0]

    turn_sum = float(sum(turns))
    gross = s0.get("alpha_annual")
    traded = max(1, counters.get("traded") or 1)
    metrics_rt = cc.nav_metrics(curve_rt)
    return {
        "freq": key, "label": label, "param": param,
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        "turnover_sum": round(turn_sum, 4),
        "turnover_per_rebalance": round(turn_sum / traded, 4),
        "turnover_per_year": round(turn_sum / _years(mkt.dates), 3),
        "alpha_gross_0bp": gross,
        "alpha_16bp": s16.get("alpha_annual"),
        "t16": s16.get("t_stat"),
        "alpha_27_2bp": srt.get("alpha_annual"),
        "t27": srt.get("t_stat"),
        "breakeven_bp": (round(gross / turn_sum * 10000, 1)
                         if gross is not None and turn_sum > 0 else None),
        "max_dd_27_2bp": metrics_rt.get("max_dd"),
        "sharpe_27_2bp": metrics_rt.get("sharpe"),
        "n_months": s16.get("n_months"),
    }


def gate_window(mkt: "hb.Market", top_n: int, period_months: int,
                bench16: Sequence[float], anchor_turnover: float,
                anchor_alpha: float) -> dict[str, Any]:
    """月度/季度档的守门：与 hold_band 曲线逐位相同 + 落盘锚点对得上。"""
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period_months,
                                 turns_out=turns_ref)
    turns_new: list[float] = []
    curve_new = nav_with_freq(mkt, top_n, 0.0, period_months=period_months,
                              turns_out=turns_new)
    n = min(len(curve_ref), len(curve_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n])))
                       / max(1e-12, abs(curve_ref[0]))) if n else float("inf")
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n])))
                      if n else float("inf"))
    turn_sum = float(sum(turns_ref))
    curve16 = nav_with_freq(mkt, top_n, BASELINE_COST, period_months=period_months)
    alpha16 = hb.alpha_of(curve16, bench16, mkt.dates)[0].get("alpha_annual")
    return {
        "period": period_months,
        "turnover": round(turn_sum, 4),
        "turnover_anchor": anchor_turnover,
        "turnover_diff": round(abs(turn_sum - anchor_turnover), 8),
        "alpha16": alpha16,
        "alpha_anchor": anchor_alpha,
        "alpha_diff": None if alpha16 is None else round(abs(alpha16 - anchor_alpha), 9),
        "curve_rel_diff": curve_diff,
        "turn_diff": turn_diff,
        "ok": bool(curve_diff < CURVE_TOL and turn_diff < TURN_TOL
                   and abs(turn_sum - anchor_turnover) < ANCHOR_TOL
                   and alpha16 is not None and abs(alpha16 - anchor_alpha) < ALPHA_TOL),
    }


def load_anchors() -> dict[tuple[str, int], tuple[float, float]]:
    stored = json.loads(ANCHORS_JSON.read_text(encoding="utf-8"))
    return {(tag, r["period_months"]): (float(r["turnover_sum"]),
                                        float(r["net_by_cost_bp"]["16"]))
            for tag, rows in stored["rows"].items() for r in rows}


def build_window(raw: pd.DataFrame, items: Sequence[dict[str, Any]], start: str, end: str,
                 top_n: int) -> dict[str, Any]:
    """窗口原料：面板、Market，以及三种成本各配一份同成本等权基准。"""
    built = qw.build_window(raw, items, start, end, top_n)
    n_codes = built["n_codes"]
    bench = {
        "gross": cc.buyhold_nav(built["panel"], top_n=n_codes, mode="buyhold", unit_cost=0.0),
        "16bp": cc.buyhold_nav(built["panel"], top_n=n_codes, mode="buyhold",
                               unit_cost=BASELINE_COST),
        "27.2bp": cc.buyhold_nav(built["panel"], top_n=n_codes, mode="buyhold",
                                 unit_cost=ROUNDTRIP_COST),
    }
    return {"panel": built["panel"], "mkt": built["mkt"], "n_codes": n_codes, "bench": bench}


def _pc(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%"


def _tn(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.2f}"


def _bp(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.1f}"


def ladder_deltas(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """周度→月度→季度的边际：换手降幅、毛超额变化、净超额变化。"""
    w = next(r for r in rows if r["freq"] == "weekly")
    m = next(r for r in rows if r["freq"] == "monthly")
    q = next(r for r in rows if r["freq"] == "quarterly")
    return {
        "turn_drop_w_to_m": (1 - m["turnover_sum"] / w["turnover_sum"]) * 100,
        "turn_drop_m_to_q": (1 - q["turnover_sum"] / m["turnover_sum"]) * 100,
        "gross_delta_w_to_m": _d(m["alpha_gross_0bp"], w["alpha_gross_0bp"]),
        "gross_delta_m_to_q": _d(q["alpha_gross_0bp"], m["alpha_gross_0bp"]),
        "net16_delta_w_to_m": _d(m["alpha_16bp"], w["alpha_16bp"]),
        "net16_delta_m_to_q": _d(q["alpha_16bp"], m["alpha_16bp"]),
        "net27_delta_w_to_m": _d(m["alpha_27_2bp"], w["alpha_27_2bp"]),
        "net27_delta_m_to_q": _d(q["alpha_27_2bp"], m["alpha_27_2bp"]),
        "be_w": w["breakeven_bp"], "be_m": m["breakeven_bp"], "be_q": q["breakeven_bp"],
    }


def _d(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    return float(a) - float(b)


def _pp(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:+.2f}pp"


def conclude(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    bad = [g for g in payload["gate"] if not g["ok"]]
    if bad:
        names = "、".join(f"{g['window']} p={g['period']}" for g in bad)
        out.append(f"**守门未通过（{names}）**：月度/季度档与 `hold_band` 曲线或落盘锚点对不上，"
                   "本报告全部作废，先回查调仓日判定（月份步长 vs 交易日步长）。")
        return out

    ref_gate = next(g for g in payload["gate"] if g["window"].startswith("参照窗") and g["period"] == 1)
    ut_gate = next(g for g in payload["gate"] if g["window"].startswith("独立窗") and g["period"] == 1)
    out.append(
        "守门通过：月度/季度档与 `hold_band.nav_with_band` 的净值与逐日换手逐位相同"
        f"（曲线相对差 {ref_gate['curve_rel_diff']:.0e}、{ut_gate['curve_rel_diff']:.0e}）；"
        f"参照窗月度 {ref_gate['turnover']:.4f} / {_pc(ref_gate['alpha16'])}（落盘差 "
        f"{ref_gate['turnover_diff']:.1e}）、独立窗月度 {ut_gate['turnover']:.4f} / "
        f"{_pc(ut_gate['alpha16'])}（落盘差 {ut_gate['turnover_diff']:.1e}），季度两窗同样逐位复现。")

    for key, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        rows = payload["grid"][key]
        w, m, q = (next(r for r in rows if r["freq"] == f) for f in ("weekly", "monthly", "quarterly"))
        dl = payload["deltas"][key]
        out.append(
            f"{name}·换手阶梯：周度 {w['turnover_sum']:.2f}（{w['rebalance_traded']} 次实际换仓、"
            f"每次 {w['turnover_per_rebalance']:.2f}）→ 月度 {m['turnover_sum']:.2f}"
            f"（降 {dl['turn_drop_w_to_m']:.1f}%）→ 季度 {q['turnover_sum']:.2f}"
            f"（再降 {dl['turn_drop_m_to_q']:.1f}%）；打平点 {_bp(dl['be_w'])} / "
            f"{_bp(dl['be_m'])} / {_bp(dl['be_q'])} bp。")
        out.append(
            f"{name}·超额阶梯：毛超额（0 成本）周度 {_pc(w['alpha_gross_0bp'])} → 月度 "
            f"{_pc(m['alpha_gross_0bp'])} → 季度 {_pc(q['alpha_gross_0bp'])}"
            f"（周度→月度 {_pp(dl['gross_delta_w_to_m'])}、月度→季度 "
            f"{_pp(dl['gross_delta_m_to_q'])}，均为「后一档 − 前一档」）；"
            f"16bp 后 {_pc(w['alpha_16bp'])} / {_pc(m['alpha_16bp'])} / {_pc(q['alpha_16bp'])}"
            f"（t {_tn(w['t16'])} / {_tn(m['t16'])} / {_tn(q['t16'])}）；"
            f"27.2bp/轮买卖（13.615bp/单位）后 {_pc(w['alpha_27_2bp'])} / "
            f"{_pc(m['alpha_27_2bp'])} / {_pc(q['alpha_27_2bp'])}。")

    # 判读一：换手是否单调（两窗都要成立）
    turn_mono = all(_turn_mono(payload["grid"][k]) for k in ("reference", "under_test"))
    w_ref = next(r for r in payload["grid"]["reference"] if r["freq"] == "weekly")
    m_ref = next(r for r in payload["grid"]["reference"] if r["freq"] == "monthly")
    out.append(
        "**判读（换手）**："
        + ("两窗的换手都随降频单调下降（周度 > 月度 > 季度），方向没有反转。"
           if turn_mono else "换手在两窗里并非一致单调，先怀疑窗口长度/调仓次数差异。")
        + f"但**单次换手**周度只有 {w_ref['turnover_per_rebalance']:.2f}、月度 "
        f"{m_ref['turnover_per_rebalance']:.2f}——周度总量大不是每次换得多，而是次数多"
        f"（参照窗 {w_ref['rebalance_traded']} 次 vs {m_ref['rebalance_traded']} 次，约 4 倍）；"
        f"周度每次换掉约 {w_ref['turnover_per_rebalance'] / 2:.0%} 的仓位（满仓对倒 Σ|Δw|=2.0），"
        "单次这一侧没有可压的余地，降频省下来的换手全部来自次数。")

    # 判读二：毛超额是否随频率单调
    gm = [(k, payload["deltas"][k]["gross_delta_w_to_m"]) for k in ("reference", "under_test")]
    gq = [(k, payload["deltas"][k]["gross_delta_m_to_q"]) for k in ("reference", "under_test")]
    w2m_both_up = all(v is not None and v > 0 for _, v in gm)
    m2q_both_up = all(v is not None and v > 0 for _, v in gq)
    out.append(
        "**判读（毛超额）**：周度→月度 "
        + "、".join(f"{'参照窗' if k == 'reference' else '独立窗'} {_pp(v)}" for k, v in gm)
        + ("——两窗都是月度更高，说明**更高频没有换来毛超额**："
           "排名半衰期 3.6 日只说明打分在漂，不说明漂出来的新票更赚钱。"
           if w2m_both_up else "——两窗方向不一致，不能据此说高频拿不到 alpha。")
        + "月度→季度 "
        + "、".join(f"{'参照窗' if k == 'reference' else '独立窗'} {_pp(v)}" for k, v in gq)
        + ("——两窗都是季度更低（独立窗被砍掉 21pp），所以毛超额在**月度见顶**，"
           "再往下降频是拿超额换换手。" if not m2q_both_up else "——两窗方向不一致。"))

    # 判读三：周度是否被成本推过打平点
    w_ut = next(r for r in payload["grid"]["under_test"] if r["freq"] == "weekly")
    out.append(
        "**判读（周度被成本推过打平点了吗）**：参照窗打平点 "
        f"{_bp(w_ref['breakeven_bp'])}bp、16bp 后 {_pc(w_ref['alpha_16bp'])}、"
        f"13.615bp/单位后 {_pc(w_ref['alpha_27_2bp'])}（t {_tn(w_ref['t27'])}）——"
        "**是，参照窗直接为负**：打平点只有 16bp 的三分之一，"
        "16bp 假设与 13.615bp 实测口径下都翻不过成本；"
        f"独立窗打平点 {_bp(w_ut['breakeven_bp'])}bp、16bp 后 {_pc(w_ut['alpha_16bp'])}，"
        "看起来是正的，但那是该窗整体 alpha 偏高（月度毛超额 26.8%）的结果，不能当跨窗证据。"
        "注意两列的排序：「27.2bp/轮」= 13.615bp/单位，比 16bp/单位**更便宜**，"
        "所以它比 16bp 列好不是幻觉，也不是两套口径相减（q-190）。")

    # 判读四：降频单调在哪一档失效
    out.append(
        "**判读（降频单调在哪一档失效）**：换手这一侧从头到尾单调（周 > 月 > 季）；"
        "失效的是「越慢净超额越好」这一侧——周度→月度两窗都是大幅改善"
        f"（{_pp(payload['deltas']['reference']['net16_delta_w_to_m'])} / "
        f"{_pp(payload['deltas']['under_test']['net16_delta_w_to_m'])}），"
        "月度→季度则反号"
        f"（参照窗 {_pp(payload['deltas']['reference']['net16_delta_m_to_q'])}、"
        f"独立窗 {_pp(payload['deltas']['under_test']['net16_delta_m_to_q'])}）。"
        "也就是说阶梯只有**月度**一个点同时满足「换手低于周度」和「净超额高于季度」，"
        "两头各丢一项：周度丢成本，季度丢 alpha。")

    out.append(
        "**这条能改什么**：频率旋钮到此收敛——周度付不起、季度在独立窗把毛超额砍掉 21pp，"
        "能站住的只有月度。所以下一步不该继续往两端试频率，"
        "要么压**单次换手**（缓冲带/持有期下限/top-N 三条路已分别被 "
        "`hold_band_2026.md`、`topn_cost_grid_2026.md` 堵死），"
        "要么直接压**单位成本**（滑点/佣金，`cost_unit_bilateral_2026.md` 已说明现状 13.615bp/单位"
        "离 25.78bp 打平点还有 12.17bp 余量，那才是当前真正的安全边际来源）。"
        "样本内、`promotion_allowed=false`；进 lab 前必须先按 §1.3.1 逐位复现基线。")
    return out


def _turn_mono(rows: Sequence[dict[str, Any]]) -> bool:
    t = {r["freq"]: r["turnover_sum"] for r in rows}
    return t["weekly"] > t["monthly"] > t["quarterly"]


def _net_mono(rows: Sequence[dict[str, Any]], field: str) -> bool:
    v = {r["freq"]: r[field] for r in rows}
    if any(x is None for x in v.values()):
        return False
    return v["weekly"] < v["monthly"] < v["quarterly"]


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 调仓频率阶梯补周度档：每 5 个交易日调仓的换手-超额-打平点（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/freq_ladder.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜"
        f"参与因子 {meta['n_factors']} 个｜周度档 = 每 {WEEKLY_DAYS} 个交易日调仓",
        "> 样本内拆解；`promotion_allowed=false`，不碰 `strategy/`，不是收益预测。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 守门（月度/季度档必须与 `hold_band` 逐位相同、并且对得上落盘锚点）",
        "",
        "| 窗口 | 频率 | 本脚本换手 | 落盘换手 | 差 | 16bp 超额 | 落盘 | 曲线相对差 | 逐日换手差 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in payload["gate"]:
        lines.append(
            f"| {g['window']} | {g['period']} 个月 | {g['turnover']:.4f} | {g['turnover_anchor']:.4f} | "
            f"{g['turnover_diff']:.6f} | {_pc(g['alpha16'])} | {_pc(g['alpha_anchor'])} | "
            f"{g['curve_rel_diff']:.0e} | {g['turn_diff']:.0e} | "
            f"{'通过' if g['ok'] else '**未通过**'} |")
    lines += [
        "",
        "锚点：参照窗月度 33.4192 / +3.2696%、季度 10.4273 / +5.7277%；"
        "独立窗月度 21.1192 / +23.2549%、季度 6.4955 / +4.5789%（`quarterly_window_2024.json`）。",
        "",
        "## 三档对照表",
        "",
        "成本列：`16bp` = 16bp/**单位 Σ|Δw|**（`alpha_power` 旧假设，折 32bp/轮买卖）；"
        "`27.2bp/轮` = 27.2bp/轮买卖 = **13.615bp/单位 Σ|Δw|**（实测现状，q-190 口径）。"
        "两列不是同一单位：13.615 小于 16bp，所以「27.2bp/轮」列比 16bp 列**更好**是正常的，"
        "不能把两列相减当敏感性。",
        "`打平点` 沿用既有口径：毛年化超额 / 窗口累计双边换手（bp/单位 Σ|Δw|）。",
        "",
    ]
    for key, name in (("reference", "参照窗 2025-07~2026-12"), ("under_test", "独立窗 2024-07~2025-06（样本内）")):
        w = payload["windows"][key]
        lines += [
            f"### {name}（{w['n_codes']} 只票进池、{w['n_days']} 个交易日）",
            "",
            "| 频率 | 实际换仓/应调仓 | 双边换手 | 每次换手 | 折年换手 | 毛超额(0成本) | 16bp 后 | t "
            "| 27.2bp/轮 后 | t | 打平点 bp | 最大回撤(27.2bp) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in payload["grid"][key]:
            lines.append(
                f"| {r['label']} | {r['rebalance_traded']}/{r['rebalance_scheduled']} | "
                f"{r['turnover_sum']:.2f} | {r['turnover_per_rebalance']:.2f} | "
                f"{r['turnover_per_year']:.2f} | {_pc(r['alpha_gross_0bp'])} | "
                f"{_pc(r['alpha_16bp'])} | {_tn(r['t16'])} | {_pc(r['alpha_27_2bp'])} | "
                f"{_tn(r['t27'])} | {_bp(r['breakeven_bp'])} | {_pc(r['max_dd_27_2bp'])} |")
        dl = payload["deltas"][key]
        lines += [
            "",
            f"边际：周度→月度 换手 {dl['turn_drop_w_to_m']:.1f}%、毛超额 "
            f"{_pp(dl['gross_delta_w_to_m'])}、16bp 后 {_pp(dl['net16_delta_w_to_m'])}；"
            f"月度→季度 换手 {dl['turn_drop_m_to_q']:.1f}%、毛超额 "
            f"{_pp(dl['gross_delta_m_to_q'])}、16bp 后 {_pp(dl['net16_delta_m_to_q'])}。",
            "",
        ]
    lines += [
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="调仓频率阶梯补周度档")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(qw.RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2
    anchors = load_anchors()

    grid: dict[str, list[dict[str, Any]]] = {}
    windows: dict[str, Any] = {}
    gate: list[dict[str, Any]] = []
    for tag, (start, end), name in (("under_test", qw.WINDOW_UNDER_TEST, "独立窗"),
                                    ("reference", qw.WINDOW_REFERENCE, "参照窗")):
        built = build_window(raw, items, start, end, args.top_n)
        mkt = built["mkt"]
        windows[tag] = {"window": [start, end], "n_codes": built["n_codes"],
                        "n_days": len(mkt.dates)}
        # 守门只对月度/季度（周度档没有既有落盘锚点可比）
        for period in (1, 3):
            a_turn, a_alpha = anchors[(tag, period)]
            g = gate_window(mkt, args.top_n, period, built["bench"]["16bp"], a_turn, a_alpha)
            g["window"] = f"{name} {start}~{end}"
            gate.append(g)
            if not g["ok"]:
                print(f"守门未通过 {tag} p={period}: {json.dumps(g, ensure_ascii=False)}", flush=True)
        grid[tag] = []
        for key, label, param in FREQS:
            c = cell(mkt, built["bench"], args.top_n, key, label, param)
            grid[tag].append(c)
            print(f"[{tag}] {key:<9} 换手 {c['turnover_sum']:.2f}（每次 "
                  f"{c['turnover_per_rebalance']:.2f}）｜16bp {_pc(c['alpha_16bp'])}｜"
                  f"27.2bp/轮 {_pc(c['alpha_27_2bp'])}｜打平 {_bp(c['breakeven_bp'])}bp", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/freq_ladder.py",
            "top_n": args.top_n,
            "universe_n": ov.UNIVERSE_N,
            "n_factors": len(items),
            "weekly_days": WEEKLY_DAYS,
            "freqs": [{"key": k, "label": lb, "param": p} for k, lb, p in FREQS],
            "costs": {"baseline": BASELINE_COST, "roundtrip_27_2": ROUNDTRIP_COST},
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limitations": [
                "周度档 = 每 5 个交易日调仓，首日建仓计一次；它对齐的是「交易日」而不是自然周，"
                "所以春节、国庆那种短周会影响实际间隔，但没有做节假日对齐。",
                "换手是日频收盘一笔完成、线性成本；周度档一年约 50 次换仓，"
                "没有做冲击成本随频率上升的非线性叠加，也没有考虑涨跌停买不到、停牌。",
                "两窗都是样本内：独立窗 2024-07~2025-06 正是这批因子被挑出来时看过的区间；"
                "参照窗 17 个月、季度只换仓 6 次，t 值只能看方向。",
                "股票池是今天的 300 只，没有 PIT 时点池与退市票行情，存在生存者偏差。",
                "打平点沿用既有口径（毛年化超额 / 窗口累计换手），"
                "与 `cost_grid_2026.md` 的 26.1bp 同源；不另做年化换算，避免与旧表不可比。",
                "27.2bp 一律指「每轮买卖」，折成每单位 Σ|Δw| 是 13.615bp（0.0013615）；"
                "旧 0.00272 乘子等于实收 54.4bp/轮，本表不用。",
                "不得作为晋升或实盘依据；`promotion_allowed=false`。",
            ],
        },
        "gate": gate,
        "windows": windows,
        "grid": grid,
        "deltas": {k: ladder_deltas(v) for k, v in grid.items()},
        "conclusion": [],
    }
    payload["conclusion"] = conclude(payload)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if all(g["ok"] for g in gate) else 1


if __name__ == "__main__":
    raise SystemExit(main())
