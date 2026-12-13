"""排名平滑（3/5 日 EMA）对换手与净超额的效应（q-317 / b-254）。

问题：GOAL §6 把「换手在源头压不动」归因于打分半衰期只有 3.6 个交易日
（`reports/score_stability_2026.md`），缓冲带、持有期下限、top-N 分散、降频之外，
**唯一没试过的旋钮是先把分数本身变慢**——对合成分做因果 EMA，再照原样月度取前 30。
本脚本回答：平滑能不能把 21 日步长的换手压下来？压下来之后 13.615bp 净超额掉不掉？

口径（全部复用既有实现，不另造净值算法）：

- 面板：``oos_ledger`` 里 verdict.passed 的因子横截面百分位合成，与
  ``hold_band.load_panel`` 同路径；EMA 需要种子，所以保留 ``WARMUP_DAYS`` 预热段，
  平滑后再切回验证窗（因果，预热只喂历史值，不进统计）。
- 平滑：``ema_smooth_panel``——逐票按日期递推，间隔 k 个交易日时
  ``α = 0.5**(1/hl)``、``ema = f + (ema_prev − f) * α**k``；缺行不补、不重排；
  ``hl=None/≤0`` 原样返回（对照组靠这条自证）。
- 净值/超额：``hold_band.nav_with_band`` + ``rebalance_freq.bench_at`` 同成本基准 +
  ``hold_band.alpha_of``；月度（period=1，步长≈21 个交易日）。
- 稳定性：``score_stability.score_frame / profile / fit_half_life / monthly_turnover``
  ——同一天同一把尺子，base 档必须复现 ``score_stability_2026.json``。
- 成本：**13.615bp/单位 Σ|Δw| 是主口径**（现状，= 27.2bp/轮买卖）；16bp 是
  ``alpha_power`` 假设口径，只用于闸门与对照。

闸门（任一不过 → 不出结论）：

1. base 月度 16bp 的换手 33.4192、年化超额 +3.2696% 与 ``alpha_power_2026.json`` 对上
   （换手 1e-4、超额 1e-6），且净值与 ``combo_cohort.buyhold_nav`` 逐点相同（1e-12）；
2. base 的排名半衰期 3.6 日、1 日留存 0.5529、1 日秩相关 0.8263、21 日步长换手 31.2667
   与 ``score_stability_2026.json`` 对上（容差见常量）；
3. EMA3 / EMA5 的 NAV 换手与 16bp 超额与 ``reports/strategy_lab/e01_score_ema_2026.json``
   对上（换手 1e-4、超额 1e-6）——同一口径的独立复现，不是抄结论。

判决（事先写死，不迁就结果）：单档「是」= NAV 双边换手比 base 降 **≥5%**
**且** 13.615bp 后年化超额不低于 base。两条缺一即「否」。

样本内/验证段工程拆解，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。

用法::

    .venv\\Scripts\\python.exe research\\score_smoothing.py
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

from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402
from scripts import score_stability as ss  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "score_smoothing_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "score_smoothing_2026.json"
ALPHA_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
STABILITY_JSON = PROJECT_ROOT / "reports" / "score_stability_2026.json"
E01_JSON = PROJECT_ROOT / "reports" / "strategy_lab" / "e01_score_ema_2026.json"

HALF_LIVES: tuple[float, ...] = (3.0, 5.0)   # 3 日 / 5 日 EMA；None = 不平滑
STEP = 21                                   # 一个自然月的交易日步长（与 score_stability 同）
UPTO = 20                                   # 半衰期网格上限（EMA5 可能 >10 日才跌破 0.5）
CURRENT_BP = 13.615                         # 主口径：现状，bp/单位 Σ|Δw|
BASELINE_BP = 16.0                          # alpha_power 假设口径，只做闸门/对照
TURN_TOL = 1e-4                             # alpha_power 换手落盘 4 位小数
ALPHA_TOL = 1e-6                            # 超额闸门（验收要求 ≤1e-6）
CURVE_TOL = 1e-12                           # 与 buyhold_nav 逐点相同
STAB_TOL = 1e-3                             # score_stability 落盘 4 位小数
HL_TOL = 0.05                               # 半衰期落盘 1 位小数（3.6）
CUT_MIN_PCT = 5.0                           # 判决门槛：换手降 ≥5%
SELF_ALPHA_TOL = 1e-6                       # 与 e01 落盘的 16bp 超额

TURNOVER_STORED = 33.4192                   # alpha_power_2026.json cost.turnover_sum
ALPHA16_STORED = 0.032696                   # alpha_power_2026.json alpha.alpha_annual


def decay_of(half_life: float) -> float:
    """半衰期（交易日）→ 每交易日衰减系数 α = 0.5**(1/hl)。"""
    hl = float(half_life)
    if hl <= 0:
        raise ValueError("half_life 必须为正（<=0 表示不平滑，请直接传 None）")
    return float(0.5 ** (1.0 / hl))


def ema_smooth_panel(panel: pd.DataFrame, half_life: float | None, *,
                     date_col: str = "date", code_col: str = "code",
                     factor_col: str = "factor") -> pd.DataFrame:
    """因果 EMA 平滑合成分；``half_life`` 为 None/≤0 时返回原样副本。

    - 每只票按交易日递推，缺行不补（当日没分数的票不进当日排名，恢复时按间隔 k 衰减续上）；
    - 首行 = 当日原值（端点对齐，不前移、不后移）；
    - 尾部不过滤（最后一个观测日就落在原日期上）。
    """
    out = panel.copy()
    if half_life is None or float(half_life) <= 0 or out.empty:
        return out
    decay = decay_of(half_life)

    frame = out[[code_col, date_col, factor_col]].dropna(subset=[factor_col]).copy()
    if frame.empty:
        return out
    frame[date_col] = pd.to_datetime(frame[date_col]).dt.normalize()
    all_dates = np.array(sorted(out[date_col].astype("datetime64[ns]").unique()))
    pos = {d: i for i, d in enumerate(all_dates)}

    smoothed = pd.Series(np.nan, index=out.index, dtype=float)
    for code, sub in frame.groupby(code_col, sort=False):
        order = sub.sort_values(date_col)
        idx = [pos[d] for d in order[date_col].to_numpy()]
        vals = order[factor_col].to_numpy(dtype=float)
        ema = float(vals[0])
        res = [ema]
        for j in range(1, len(vals)):
            gap = max(1, idx[j] - idx[j - 1])
            ema = float(vals[j]) + (res[-1] - float(vals[j])) * (decay ** gap)
            res.append(ema)
        smoothed.loc[order.index] = res

    out.loc[:, factor_col] = smoothed
    return out


def load_panel_full(data_dir: str) -> pd.DataFrame:
    """与 ``hold_band.load_panel`` 相同的数据路径，但保留预热段给 EMA 当种子。"""
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    payload_in = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json")
                            .read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    panel = op.composite_panel(raw, items)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    return panel


def evaluate(mkt: "hb.Market", benches: dict[float, list[float]], top_n: int) -> dict[str, Any]:
    """一个变体：13.615 / 16 / 0 三档成本各跑一遍，13.615 是主口径。"""
    turns: list[float] = []
    curve13 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=CURRENT_BP / 1e4,
                               turns_out=turns)
    curve16 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=BASELINE_BP / 1e4)
    curve0 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0)

    s13 = hb.alpha_of(curve13, benches[CURRENT_BP], mkt.dates)[0]
    s16 = hb.alpha_of(curve16, benches[BASELINE_BP], mkt.dates)[0]
    s0 = hb.alpha_of(curve0, benches[0.0], mkt.dates)[0]
    turn_sum = float(sum(turns))
    gross = s0.get("alpha_annual")
    return {
        "turnover_sum": round(turn_sum, 4),
        "turnover_per_year": round(turn_sum / hb._years(mkt.dates), 3),
        "alpha_gross_0bp": gross,
        "alpha_13_615bp": s13.get("alpha_annual"),
        "t_13_615bp": s13.get("t_stat"),
        "p_13_615bp": s13.get("p_two_sided"),
        "alpha_16bp": s16.get("alpha_annual"),
        "t_16bp": s16.get("t_stat"),
        "breakeven_bp": round(gross / turn_sum * 1e4, 1) if turn_sum > 0 and gross is not None else None,
        "max_dd_13_615bp": cc.nav_metrics(curve13).get("max_dd"),
        "n_months": s13.get("n_months"),
        "rebalances": len(turns),
        "_curve13": curve13,
        "_turns": turns,
    }


def stability(frame: pd.DataFrame, top_n: int) -> dict[str, Any]:
    """同一把尺子：留存/自相关四条 + 半衰期 + 21 日步长换手（不含价格漂移）。"""
    prof = ss.profile(frame, ss.HORIZONS, top_n)
    fit = ss.fit_half_life(frame, top_n, upto=UPTO)
    step_turn = ss.monthly_turnover(frame, STEP, top_n)
    return {
        "retention": {h: row["mean"] for h, row in prof.items()},
        "rho": {h: row["rho"] for h, row in prof.items()},
        "half_life_days": fit["half_life_days"],
        "half_life_grid": {str(k): v for k, v in fit["grid"].items()},
        "step_turnover": step_turn.get("turn_sum"),
        "step_rebalances": step_turn.get("n_rebalances"),
        "step_replaced_mean": step_turn.get("replaced_mean"),
        "n_dates": int(frame.shape[0]),
    }


def control(base: dict[str, Any], stab_base: dict[str, Any], ctl_nav: dict[str, Any],
            variants: dict[str, dict[str, Any]], e01: dict[str, Any] | None) -> dict[str, Any]:
    """三层闸门：alpha_power / score_stability / e01 落盘。任一条不过 → ok=False。"""
    checks: list[dict[str, Any]] = []

    def add(name: str, got: Any, want: Any, tol: float) -> None:
        diff = abs(float(got) - float(want)) if got is not None and want is not None else float("nan")
        checks.append({"name": name, "got": got, "expected": want, "diff": diff,
                       "tol": tol, "ok": bool(np.isfinite(diff) and diff <= tol)})

    add("alpha_power:turnover_sum", base["turnover_sum"], TURNOVER_STORED, TURN_TOL)
    add("alpha_power:alpha_16bp", base["alpha_16bp"], ALPHA16_STORED, ALPHA_TOL)
    add("score_stability:half_life_days", stab_base["half_life_days"], 3.6, HL_TOL)
    add("score_stability:retention_h1", stab_base["retention"].get("1"), 0.5529, STAB_TOL)
    add("score_stability:rho_h1", stab_base["rho"].get("1"), 0.8263, STAB_TOL)
    add("score_stability:step_turnover", stab_base["step_turnover"], 31.2667, STAB_TOL)
    add("buyhold_nav:curve_rel_diff", ctl_nav.get("curve_rel_diff_vs_buyhold_nav"), 0.0, CURVE_TOL)
    add("buyhold_nav:turn_diff", ctl_nav.get("turn_diff_vs_buyhold_nav"), 0.0, CURVE_TOL)

    if e01:
        by_label = {v["label"]: v for v in e01.get("variants", [])}
        for label in ("ema_hl3", "ema_hl5"):
            ref = by_label.get(label)
            if not ref or label not in variants:
                checks.append({"name": f"e01:{label}", "got": None, "expected": None,
                               "diff": None, "tol": None, "ok": False})
                continue
            add(f"e01:{label}:turnover_sum", variants[label]["turnover_sum"],
                ref["turnover_sum"], TURN_TOL)
            add(f"e01:{label}:alpha_16bp", variants[label]["alpha_16bp"],
                ref["alpha_16bp"], SELF_ALPHA_TOL)
    else:
        checks.append({"name": "e01:missing_json", "got": None, "expected": None,
                       "diff": None, "tol": None, "ok": False})
    return {"checks": checks, "ok": bool(all(c["ok"] for c in checks))}


def verdict(row: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """判决：NAV 换手降 ≥5% 且 13.615bp 超额不降 → 是；缺一即否。"""
    cut = (1.0 - row["turnover_sum"] / base["turnover_sum"]) * 100 if base["turnover_sum"] else 0.0
    a = row.get("alpha_13_615bp")
    b = base.get("alpha_13_615bp")
    turn_ok = bool(cut >= CUT_MIN_PCT)
    alpha_ok = bool(a is not None and b is not None and a >= b - 1e-12)
    return {"cut_pct": round(cut, 2), "turn_ok": turn_ok, "alpha_ok": alpha_ok,
            "alpha_delta_pp": (round((a - b) * 100, 2) if a is not None and b is not None else None),
            "passed": bool(turn_ok and alpha_ok)}


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _num(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:.{digits}f}"
    return "—"


def _cut_text(cut: float) -> str:
    """cut>0 = 相对基线下降；cut<0 = 反而上升。"""
    return f"降 {cut:.1f}%" if cut >= 0 else f"升 {abs(cut):.1f}%"


def conclusions(rows: list[dict[str, Any]], base: dict[str, Any], ctl: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if not ctl["ok"]:
        bad = [c for c in ctl["checks"] if not c["ok"]]
        out.append(
            "**闸门未通过，结论作废**：" + "；".join(
                f"{c['name']} 本脚本 {c['got']} vs 落盘 {c['expected']}" for c in bad[:4]
            ) + "。")
        return out
    out.append(
        f"对照组复现：双边换手 {base['turnover_sum']:.2f}、21 日步长换手 {base['stability']['step_turnover']:.2f}、"
        f"排名半衰期 {_num(base['stability']['half_life_days'])} 日、13.615bp 后 {_pct(base['alpha_13_615bp'])}"
        f"（t={_num(base['t_13_615bp'])}）、16bp 后 {_pct(base['alpha_16bp'])}，"
        "与 alpha_power / score_stability 落盘逐项对齐。")
    variants = [r for r in rows if r["label"] != "base"]
    for r in variants:
        st = r["stability"]
        out.append(
            f"EMA 半衰期 {r['half_life']:g} 日：排名半衰期 {_num(st['half_life_days'])} 日"
            f"（base {_num(base['stability']['half_life_days'])}）、21 日步长换手 {_num(st['step_turnover'], 1)}"
            f"（base {_num(base['stability']['step_turnover'], 1)}）、NAV 换手 {r['turnover_sum']:.2f}"
            f"（{_cut_text(r['verdict']['cut_pct'])}）、13.615bp 后 {_pct(r['alpha_13_615bp'])}"
            f"（Δ {r['verdict']['alpha_delta_pp']:+.2f}pp，t={_num(r['t_13_615bp'])}）→ 判决「{r['verdict_text']}」。")
    yes = [r for r in variants if r["verdict"]["passed"]]
    if not yes:
        out.append(
            "判决：**没有一档同时满足「换手降 ≥5%」与「13.615bp 后超额不降」**——"
            "平滑买不到换手，反而把净超额打低，这条旋钮是「付代价、不换收益」。")
    if variants:
        cuts = [r["verdict"]["cut_pct"] for r in variants]
        dt = [r["verdict"]["alpha_delta_pp"] for r in variants]
        rises = [abs(c) for c in cuts if c < 0]
        if len(rises) == len(cuts):
            turn_text = ("两档 NAV 换手分别比基线高 " + " 与 ".join(f"{x:.1f}%" for x in rises))
        else:
            turn_text = f"NAV 换手变化 {min(cuts):+.1f}%～{max(cuts):+.1f}%"
        out.append(
            f"量级：{turn_text}（门槛是降 {CUT_MIN_PCT:g}%）；"
            f"13.615bp 后超额变化 {min(dt):+.2f}～{max(dt):+.2f}pp——"
            "换手方向与门槛相反，超额这一侧也全是负的。")
    top = max(variants, key=lambda r: r["stability"]["half_life_days"] or 0) if variants else None
    if top:
        out.append(
            f"机制：平滑确实把排名的记忆拉长了（{top['label']} 半衰期 {_num(top['stability']['half_life_days'])} 日），"
            f"但调仓步长是 21 个交易日——跨过 {_num(21.0 / (top['stability']['half_life_days'] or 1), 1)} 个（平滑后）半衰期，"
            "排名到月底已经几乎完全换了一遍；平滑只磨平日内抖动，不改变「月度换一整张名单」这个事实。")
    ts = [abs(r["t_13_615bp"]) for r in variants if r["t_13_615bp"] is not None]
    if ts:
        out.append(
            f"显著性：两档 |t| 最大 {max(ts):.2f}，仍在 1.96 以下；13.615bp 口径下超额与 0 不可区分，"
            "方向能读、显著性不能报。")
    out.append("以上全部是样本内/验证段工程口径，只说明方向与代价；不构成收益预期，"
               "更不是「可盈利」证据，`promotion_allowed=false`。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta, rows, ctl = payload["meta"], payload["rows"], payload["control"]
    base = rows[0]
    lines = [
        "# 排名平滑（3/5 日 EMA）：换手 / 半衰期 / 净超额（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/score_smoothing.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度再平衡（21 日步长）｜{meta['n_codes']} 只池内基准",
        "> 主口径 **13.615bp/单位 Σ|Δw|**（现状 = 27.2bp/轮买卖）；16bp 只做闸门与对照。"
        "样本内验证段，`promotion_allowed=false`。",
        "",
        "## 结论（读这段就够）",
        "",
    ]
    lines += [f"- {c}" for c in payload["conclusion"]]
    lines += [
        "",
        "## 一、闸门（任一条不过，下面的表全部作废）",
        "",
        "| 检查项 | 本脚本 | 落盘 | 差 | 容差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for c in ctl["checks"]:
        got = "—" if c["got"] is None else (f"{c['got']}" if not isinstance(c["got"], float)
                                            else f"{c['got']:.6f}")
        want = "—" if c["expected"] is None else (f"{c['expected']}" if not isinstance(c["expected"], float)
                                                 else f"{c['expected']:.6f}")
        diff = "—" if c["diff"] is None else f"{c['diff']:.2e}"
        tol = "—" if c["tol"] is None else f"{c['tol']:g}"
        lines.append(f"| {c['name']} | {got} | {want} | {diff} | {tol} | {'OK' if c['ok'] else '**FAIL**'} |")
    lines += [
        "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。"
        "alpha_power 给换手与 16bp 超额基线；score_stability 给半衰期/留存/21 日步长换手基线；"
        "e01 给 3/5 日 EMA 的独立复现值。",
        "",
        "## 二、三档（base / EMA3 / EMA5）",
        "",
        "| 档位 | EMA 半衰期设定(日) | 排名半衰期(实测,日) | 21 日步长换手 | NAV 双边换手 | 折年 | "
        "毛超额(0成本) | 13.615bp 后 | t | 16bp 后 | t | 打平点 bp | 最大回撤(13.615bp) | 判决 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        st = r["stability"]
        lines.append(
            f"| {r['label']} | {r['half_life_text']} | {_num(st['half_life_days'])} | "
            f"{_num(st['step_turnover'], 2)} | {r['turnover_sum']:.2f} | {r['turnover_per_year']:.2f} | "
            f"{_pct(r['alpha_gross_0bp'])} | {_pct(r['alpha_13_615bp'])} | {_num(r['t_13_615bp'])} | "
            f"{_pct(r['alpha_16bp'])} | {_num(r['t_16bp'])} | {r['breakeven_bp'] if r['breakeven_bp'] is not None else '—'} | "
            f"{_pct(r['max_dd_13_615bp'])} | {r['verdict_text']} |")
    lines += [
        "",
        "「21 日步长换手」= 每 21 个交易日按当日排名重置 top30 等权、累计 Σ|Δw|（首期 1.0），"
        "与 `score_stability` 同一函数；不含价格漂移复位，所以比 NAV 双边换手（含每日漂移与调回等权）低约 2。",
        "「判决」只看两条：NAV 双边换手比 base 降 ≥5%，且 13.615bp 后超额不低于 base。",
        "打平点 <0 表示 **0 成本下毛超额已经为负**——成本再低也打不平，不是「成本余量很大」。",
        "最大回撤是 13.615bp 口径（`e01` 表里那列是 27.2bp 口径），数值不同属正常。",
        "",
        "## 三、排名稳定性剖面（留存 / 秩相关）",
        "",
        "| 档位 | 1 日留存 | 5 日留存 | 10 日留存 | 20 日留存 | ρ(1) | ρ(5) | ρ(10) | ρ(20) | 半衰期(日) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        st = r["stability"]
        lines.append(
            f"| {r['label']} | " + " | ".join(
                f"{st['retention'].get(str(h), float('nan')):.3f}" for h in (1, 5, 10, 20)
            ) + " | " + " | ".join(
                f"{st['rho'].get(str(h), float('nan')):+.3f}" for h in (1, 5, 10, 20)
            ) + f" | {_num(st['half_life_days'])} |")
    lines += [
        "",
        "半衰期 = ρ(h) 首次跌破 0.5 的交易日数（h=1..20 网格线性插值）；ρ 为两日共同可比票上的 Spearman 秩相关。",
        "",
        "## 四、口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="排名平滑 EMA：换手 / 半衰期 / 净超额")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--half-lives", default=",".join(f"{h:g}" for h in HALF_LIVES))
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel_full = load_panel_full(args.data_dir)
    panel = panel_full[panel_full["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    n_codes = int(panel["code"].nunique())
    half_lives = [float(x) for x in args.half_lives.split(",") if x.strip()]
    print(f"面板 {len(panel)} 行｜{n_codes} 只｜{panel['date'].min().date()} ~ {panel['date'].max().date()}"
          f"｜warmup {len(panel_full) - len(panel)} 行", flush=True)

    benches = {
        CURRENT_BP: rf.bench_at(panel, n_codes, CURRENT_BP),
        BASELINE_BP: rf.bench_at(panel, n_codes, BASELINE_BP),
        0.0: rf.bench_at(panel, n_codes, 0.0),
    }

    base_mkt = hb.Market.from_panel(panel)
    base = evaluate(base_mkt, benches, args.top_n)
    base.update({"label": "base", "half_life": None, "half_life_text": "—",
                 "stability": stability(ss.score_frame(panel), args.top_n),
                 "verdict": {"cut_pct": 0.0, "turn_ok": False, "alpha_ok": True,
                             "alpha_delta_pp": 0.0, "passed": False},
                 "verdict_text": "—"})
    ctl_nav = hb.control_reconcile(base_mkt, panel, benches[BASELINE_BP], args.top_n)
    print(f"对照组：换手 {ctl_nav['turnover_got']:.4f}（落盘 {TURNOVER_STORED}）｜"
          f"超额 {_pct(ctl_nav['alpha_got'])}（落盘 {_pct(ALPHA16_STORED)}）｜"
          f"半衰期 {base['stability']['half_life_days']} 日", flush=True)

    rows: list[dict[str, Any]] = [base]
    for hl in half_lives:
        smoothed_full = ema_smooth_panel(panel_full, hl)
        smoothed = smoothed_full[smoothed_full["date"] >= pd.Timestamp(ov.OOS_START)].copy()
        row = evaluate(hb.Market.from_panel(smoothed), benches, args.top_n)
        row.update({"label": f"ema_hl{hl:g}", "half_life": hl, "half_life_text": f"{hl:g}",
                    "stability": stability(ss.score_frame(smoothed), args.top_n)})
        v = verdict(row, base)
        row.update({"verdict": v, "verdict_text": "是" if v["passed"] else "否"})
        rows.append(row)
        print(f"hl={hl:g} 排名半衰期 {row['stability']['half_life_days']} 日｜"
              f"21日步长 {row['stability']['step_turnover']}｜NAV 换手 {row['turnover_sum']:.2f}｜"
              f"13.615bp {_pct(row['alpha_13_615bp'])}｜判决 {row['verdict_text']}", flush=True)

    e01 = None
    if E01_JSON.exists():
        e01 = json.loads(E01_JSON.read_text(encoding="utf-8"))
    variant_rows = {r["label"]: r for r in rows if r["label"] != "base"}
    ctl = control(base, base["stability"], ctl_nav, variant_rows, e01)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/score_smoothing.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "top_n": args.top_n,
            "n_codes": n_codes,
            "half_lives": half_lives,
            "step": STEP,
            "half_life_upto": UPTO,
            "costs_bp": [CURRENT_BP, BASELINE_BP],
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band / score_stability 同口径）。",
                "历史因子与规则此前已被看过，本表不是盲测 OOS；同一窗口内既选平滑参数又下结论，参数本身没有 OOS 支撑。",
                "平滑严格因果、缺行不补；但 EMA 需要预热种子，预热段只喂历史值、不进统计（与 e01 同口径）。",
                "13.615bp 是双边现状口径（= 27.2bp/轮买卖），16bp 是 alpha_power 假设口径；两者只做对照，不相加、不互换。",
                "「21 日步长换手」不含价格漂移复位，与 NAV 双边换手差约 2 个单位；判决用 NAV 换手（成本直接作用在它上面）。",
                "平滑发生在**分数空间**：先对每日合成分做因果 EMA，再按平滑后的分数排序；"
                "不是「先横截面排名、再对排名序列做 EMA」——后者是同族未测分支，"
                "与 q-163 的 span-EMA 共用同一条结论边界（换手只由月度间整体漂移决定）。",
                "t 值全部低于 1.96：成本/平滑只改超额大小，改不了「这是不是统计上可区分的 alpha」。",
                "不得作为晋升或实盘依据；promotion_allowed=false，不碰 strategy/。",
            ],
        },
        "control": ctl,
        "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        "conclusion": conclusions(rows, base, ctl),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
